import asyncio
import os
import httpx
import numpy as np
import pandas as pd
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel
from typing import Optional

from core.cache import CACHE, round_price
from core.data_feed import (
    fetch_binance_candles_async,
    fetch_derivatives_metrics_async,
    fetch_fear_and_greed_async,
)
from core.indicators import (
    analyze_ema_trend,
    analyze_vp_interaction,
    calculate_ema,
    calculate_rolling_vp,
    detect_fvg_gaps,
    detect_rsi_divergence,
)
from core.engine import evaluate_trading_state
from core.backtest import generate_historical_signals, summarize_backtest

app = FastAPI(title="THE MACHINE Trading Engine")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@app.get("/api/chart_data")
@app.get("/api/volume-profile")
async def get_volume_profile(symbol: str = Query("BTCUSDT"), interval: str = Query("60")):
    clean_symbol = symbol.replace("BINANCE:", "").replace("OKX:", "").replace("/", "").upper()
    if not clean_symbol.endswith("USDT"):
        clean_symbol += "USDT"

    vp_endpoint_cache_key = f"endpoint_vp_{clean_symbol}_{interval}"
    cached_endpoint_res = CACHE.get(vp_endpoint_cache_key)
    if cached_endpoint_res is not None:
        return cached_endpoint_res

    window_map = {"15": 300, "60": 720, "240": 300, "D": 180, "W": 100}
    limit = window_map.get(str(interval), 720)

    df_candles, df_15m, df_4h, df_daily, df_w, fng_data, cg_data = await asyncio.gather(
        fetch_binance_candles_async(clean_symbol, interval, limit=limit),
        fetch_binance_candles_async(clean_symbol, "15", 300),
        fetch_binance_candles_async(clean_symbol, "240", 400),
        fetch_binance_candles_async(clean_symbol, "D", 300),
        fetch_binance_candles_async(clean_symbol, "W", 100),
        fetch_fear_and_greed_async(),
        fetch_derivatives_metrics_async(clean_symbol),
    )
    df_1h = df_candles if interval == "60" else await fetch_binance_candles_async(clean_symbol, "60", 720)

    vp_data = calculate_rolling_vp(df_candles)

    candles_out = []
    ema_lines = {"ema20": [], "ema50": [], "ema200": []}
    if not df_candles.empty:
        candles_out = df_candles.rename(columns={"timestamp": "time"}).to_dict(orient="records")
        ts_arr = df_candles["timestamp"].astype(int).values
        close_s = df_candles["close"]
        e20 = calculate_ema(close_s, 20).values
        e50 = calculate_ema(close_s, 50).values
        e200 = calculate_ema(close_s, min(200, max(1, len(close_s) - 1))).values
        ema_lines["ema20"] = [{"time": int(t), "value": round_price(v)} for t, v in zip(ts_arr, e20) if not np.isnan(v)]
        ema_lines["ema50"] = [{"time": int(t), "value": round_price(v)} for t, v in zip(ts_arr, e50) if not np.isnan(v)]
        ema_lines["ema200"] = [{"time": int(t), "value": round_price(v)} for t, v in zip(ts_arr, e200) if not np.isnan(v)]

    multi_vp = {
        "15": calculate_rolling_vp(df_15m),
        "60": calculate_rolling_vp(df_1h),
        "240": calculate_rolling_vp(df_4h),
        "D": calculate_rolling_vp(df_daily),
        "W": calculate_rolling_vp(df_w),
    }

    rsi_div = {
        "D": detect_rsi_divergence(df_daily, lookback=45),
        "240": detect_rsi_divergence(df_4h, lookback=35),
        "60": detect_rsi_divergence(df_1h, lookback=25),
    }

    ema_daily = analyze_ema_trend(df_daily, "日線")
    ema_4h = analyze_ema_trend(df_4h, "4H")
    ema_current = analyze_ema_trend(df_1h, "1H")
    ema_data = {
        "daily": ema_daily,
        "h4": ema_4h,
        "current": ema_current,
        "summary": f"日線:{ema_daily['status']} | 4H:{ema_4h['status']} | 1H:{ema_current['status']}",
    }

    trading_state = evaluate_trading_state(df_1h, df_4h, df_daily, cg_data=cg_data, long_th=72, short_th=28)
    layered_scores = {
        "bias": {"score": trading_state.get("bias_score", 0), "label": "大方向 (日線 1D)"},
        "structure": {"score": trading_state.get("structure_score", 0), "label": "結構 (4H)"},
        "entry": {"score": trading_state.get("entry_score", 0), "label": "進場 (1H)"},
        "entry_score": trading_state.get("entry_score", 0),
        "total": trading_state.get("total_score", 50),
        "mode": trading_state.get("mode", "NEUTRAL"),
        "action": trading_state.get("action", "HOLD"),
        "raw": trading_state.get("raw", 0.0),
        "long_threshold": 72,
        "short_threshold": 28,
        "breakdown": trading_state.get("score_breakdown", {}),
    }

    vp_interact = analyze_vp_interaction(df_candles, vp_data, bars=5)
    vp_interact_4h = analyze_vp_interaction(df_candles, multi_vp.get("240", {}), bars=5, level_name="4H")
    final_interact = vp_interact_4h if abs(vp_interact_4h.get("score", 0)) >= abs(vp_interact.get("score", 0)) else vp_interact

    try:
        sig_cache_key = f"hist_signals_{clean_symbol}_60_72_28"
        cached_sigs = CACHE.get(sig_cache_key)
        if cached_sigs is not None:
            raw_signals = cached_sigs
        else:
            raw_signals = await asyncio.to_thread(
                generate_historical_signals,
                df_1h, 72, 28, "60", df_4h, df_daily, cg_data,
            )
            CACHE.set(sig_cache_key, raw_signals, custom_ttl=120)

        historical_signals = []
        if not df_candles.empty and "timestamp" in df_candles.columns:
            chart_times = list(df_candles["timestamp"].astype(int))
            min_chart_t = chart_times[0] if chart_times else 0
            for sig in raw_signals:
                sig_copy = dict(sig)
                st = int(sig_copy["time"])
                if chart_times and st >= min_chart_t:
                    match_t = [t for t in chart_times if t <= st]
                    if match_t:
                        sig_copy["time"] = match_t[-1]
                    for field in ("tp1_time", "exit_time"):
                        if sig_copy.get(field) is not None and not pd.isna(sig_copy[field]):
                            ft = int(sig_copy[field])
                            mf = [t for t in chart_times if t <= ft]
                            if mf:
                                sig_copy[field] = mf[-1]
                    historical_signals.append(sig_copy)
        else:
            historical_signals = raw_signals
    except Exception as e:
        print(f"[historical signals error] {type(e).__name__}: {e}")
        historical_signals = []

    res_dict = {
        "symbol": symbol,
        "interval": interval,
        "window_candles": len(df_candles),
        "fear_and_greed": fng_data,
        "vp": vp_data,
        "fvg_list": detect_fvg_gaps(df_candles, max_gaps=6),
        "candles": candles_out,
        "ema_lines": ema_lines,
        "multi_vp": multi_vp,
        "rsi_divergence": rsi_div,
        "vp_interaction": final_interact,
        "vp_interaction_current": vp_interact,
        "vp_interaction_4h": vp_interact_4h,
        "ema": ema_data,
        "trading_state": trading_state,
        "layered_scores": layered_scores,
        "historical_signals": historical_signals,
        "coinglass": cg_data,
    }
    CACHE.set(vp_endpoint_cache_key, res_dict, custom_ttl=25.0)
    return res_dict


@app.get("/api/backtest")
async def run_backtest_api(
    symbol: str = Query("BTCUSDT"),
    days: int = Query(90),
    long_th: int = Query(72),
    short_th: int = Query(28),
):
    clean_sym = symbol.replace("BINANCE:", "").replace("OKX:", "").replace("/", "").upper()
    if not clean_sym.endswith("USDT"):
        clean_sym += "USDT"

    days = max(1, min(int(days), 1095))
    long_th = int(long_th)
    short_th = int(short_th)

    # 額外多拉 220 根高週期緩衝，確保回測第 1 天即具備完整的 200 期 EMA 暖機
    df_1h, df_4h, df_daily = await asyncio.gather(
        fetch_binance_candles_async(clean_sym, "60", limit=days * 24),
        fetch_binance_candles_async(clean_sym, "240", limit=max(days * 6 + 220, 400)),
        fetch_binance_candles_async(clean_sym, "D", limit=max(days + 220, 300)),
    )
    if df_1h.empty or len(df_1h) < 60:
        return {"error": f"無法獲取 {clean_sym} 的 K 線數據"}

    evaluated_signals = await asyncio.to_thread(
        generate_historical_signals,
        df_1h, long_th, short_th, "60", df_4h, df_daily, None,
    )
    summary = summarize_backtest(evaluated_signals)

    return {
        "symbol": clean_sym,
        "days": days,
        "long_th": long_th,
        "short_th": short_th,
        **summary,
        "signals": evaluated_signals,
        "note": "回測使用 80% 技術結構權重模式（不含即時衍生品 OI/FR/CVD）。",
        "score_mode": "80% weight (EMA+VP+RSI+Lunar, no live derivatives)",
    }


class AlertPayload(BaseModel):
    discord_webhook: Optional[str] = ""
    telegram_bot_token: Optional[str] = ""
    telegram_chat_id: Optional[str] = ""
    title: str = "THE MACHINE 交易警報"
    message: str = ""
    is_bull: Optional[bool] = None


@app.post("/api/alerts/send")
async def send_alert_webhook(payload: AlertPayload):
    """真實發送警報至 Discord Webhook 與/或 Telegram Bot API"""
    results = []
    discord_url = (payload.discord_webhook or "").strip()
    tg_token = (payload.telegram_bot_token or "").strip()
    tg_chat = (payload.telegram_chat_id or "").strip()

    if not discord_url and not (tg_token and tg_chat):
        return {"ok": False, "error": "請至少填寫 Discord Webhook URL，或同時填寫 Telegram Bot Token 與 Chat ID。"}

    async with httpx.AsyncClient(timeout=8.0) as client:
        if discord_url:
            if not discord_url.startswith(("https://discord.com/api/webhooks/", "https://discordapp.com/api/webhooks/")):
                results.append({"channel": "Discord", "ok": False, "detail": "Webhook URL 格式不正確"})
            else:
                color = 0x0ECB81 if payload.is_bull is True else (0xF6465D if payload.is_bull is False else 0x3B82F6)
                embed = {"embeds": [{"title": payload.title, "description": payload.message, "color": color}]}
                try:
                    r = await client.post(discord_url, json=embed)
                    ok = r.status_code in (200, 204)
                    results.append({"channel": "Discord", "ok": ok, "detail": "推播成功" if ok else f"HTTP {r.status_code}"})
                except Exception as e:
                    results.append({"channel": "Discord", "ok": False, "detail": str(e)})

        if tg_token and tg_chat:
            tg_url = f"https://api.telegram.org/bot{tg_token}/sendMessage"
            text = f"*{payload.title}*\n{payload.message}"
            try:
                r = await client.post(tg_url, json={"chat_id": tg_chat, "text": text, "parse_mode": "Markdown"})
                ok = r.status_code == 200
                results.append({"channel": "Telegram", "ok": ok, "detail": "推播成功" if ok else f"HTTP {r.status_code}"})
            except Exception as e:
                results.append({"channel": "Telegram", "ok": False, "detail": str(e)})

    any_ok = any(x["ok"] for x in results)
    return {"ok": any_ok, "results": results}


@app.get("/", response_class=HTMLResponse)
def read_root():
    index_path = os.path.join(BASE_DIR, "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/favicon.ico")
def get_favicon():
    return Response(status_code=204)


@app.get("/lightweight-charts.standalone.production.js")
def get_chart_library():
    file_path = os.path.join(BASE_DIR, "lightweight-charts.standalone.production.js")
    if not os.path.exists(file_path):
        return HTMLResponse(content="找不到 lightweight-charts.standalone.production.js", status_code=404)
    return FileResponse(file_path, media_type="application/javascript")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)

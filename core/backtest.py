import numpy as np
import pandas as pd

from core.cache import round_price
from core.indicators import (
    calculate_adx_series,
    calculate_atr,
    calculate_ema,
    calculate_rolling_vp,
    calculate_rsi,
)
from core.engine import evaluate_trading_state


def generate_historical_signals(
    df: pd.DataFrame,
    long_th: int = 72,
    short_th: int = 28,
    interval: str = "60",
    df_4h: pd.DataFrame = None,
    df_daily: pd.DataFrame = None,
    cg_data: dict = None,
) -> list:
    """全系統唯一訊號生成與回測模擬引擎（無前視偏差）"""
    if df.empty or len(df) < 55:
        return []

    df = df.copy()
    if "rsi" not in df.columns:
        df["rsi"] = calculate_rsi(df["close"], 14)
    if "ema20" not in df.columns:
        df["ema20"] = calculate_ema(df["close"], 20)
    if "ema50" not in df.columns:
        df["ema50"] = calculate_ema(df["close"], 50)
    if "ema200" not in df.columns:
        df["ema200"] = calculate_ema(df["close"], 200)
    if "atr" not in df.columns:
        df["atr"] = calculate_atr(df, 14)
    if "adx" not in df.columns:
        df["adx"] = calculate_adx_series(df, 14)

    if df_4h is not None and not df_4h.empty:
        df_4h = df_4h.copy()
        if "rsi" not in df_4h.columns:
            df_4h["rsi"] = calculate_rsi(df_4h["close"], 14)
        if "ema20" not in df_4h.columns:
            df_4h["ema20"] = calculate_ema(df_4h["close"], 20)
        if "ema50" not in df_4h.columns:
            df_4h["ema50"] = calculate_ema(df_4h["close"], 50)
        if "ema200" not in df_4h.columns:
            df_4h["ema200"] = calculate_ema(df_4h["close"], 200)

    if df_daily is not None and not df_daily.empty:
        df_daily = df_daily.copy()
        if "rsi" not in df_daily.columns:
            df_daily["rsi"] = calculate_rsi(df_daily["close"], 14)
        if "ema20" not in df_daily.columns:
            df_daily["ema20"] = calculate_ema(df_daily["close"], 20)
        if "ema50" not in df_daily.columns:
            df_daily["ema50"] = calculate_ema(df_daily["close"], 50)
        if "ema200" not in df_daily.columns:
            df_daily["ema200"] = calculate_ema(df_daily["close"], 200)

    signals = []
    last_signal_idx = -999
    active_exit_idx = -1  # 單倉位鎖定：上一筆未平倉前嚴禁重疊開倉或反向雙開
    last_signal_type = None
    last_signal_price = 0.0
    last_tp2_exit_idx = -999

    times_4h = df_4h["timestamp"].values if (df_4h is not None and not df_4h.empty and "timestamp" in df_4h.columns) else np.array([])
    times_daily = df_daily["timestamp"].values if (df_daily is not None and not df_daily.empty and "timestamp" in df_daily.columns) else np.array([])
    FEE_FRICTION_R = 0.10

    def _slice_htf(ts_val: int):
        if len(times_4h) > 0:
            i4 = int(np.searchsorted(times_4h, ts_val, side="left"))
            s4 = df_4h.iloc[max(0, i4 - 80):i4] if i4 > 0 else None
        else:
            s4 = None
        if len(times_daily) > 0:
            id_ = int(np.searchsorted(times_daily, ts_val, side="left"))
            sd = df_daily.iloc[max(0, id_ - 80):id_] if id_ > 0 else None
        else:
            sd = None
        return s4, sd

    for i in range(50, len(df)):
        t = int(df["timestamp"].iloc[i]) if "timestamp" in df.columns else int(df.index[i])
        c = float(df["close"].iloc[i])

        adx_now = float(df["adx"].iloc[i]) if not pd.isna(df["adx"].iloc[i]) else 20.0
        min_gap = 10 if adx_now >= 35 else (18 if adx_now >= 25 else 30)
        if interval not in ("15", "60"):
            min_gap = max(min_gap, 8)

        # 單倉位紀律：上一筆持倉尚未平倉前，不允許重疊開倉
        if i <= active_exit_idx:
            continue

        if i - last_signal_idx < min_gap:
            continue

        df_slice = df.iloc[max(0, i - 80):i + 1]
        df_4h_slice, df_daily_slice = _slice_htf(t)
        cg_hist = cg_data if (i == len(df) - 1) else None

        state = evaluate_trading_state(df_slice, df_4h_slice, df_daily_slice, cg_data=cg_hist, long_th=long_th, short_th=short_th)
        score = state["total_score"]
        action = state["action"]
        if action == "HOLD":
            continue

        atr_series = calculate_atr(df_slice, 14)
        curr_atr = float(atr_series.iloc[-1]) if not atr_series.empty and not pd.isna(atr_series.iloc[-1]) else (c * 0.012)

        if last_signal_price > 0:
            if action == "BUY_LONG" and last_signal_type == "long" and c < last_signal_price + curr_atr * 0.8:
                continue
            if action == "SELL_SHORT" and last_signal_type == "short" and c > last_signal_price - curr_atr * 0.8:
                continue

        entry_price = float(df["open"].iloc[i + 1]) if (i + 1 < len(df)) else c
        is_long = action == "BUY_LONG"

        if is_long and last_signal_type == "long" and (i - last_tp2_exit_idx) < 15:
            continue
        if (not is_long) and last_signal_type == "short" and (i - last_tp2_exit_idx) < 15:
            continue

        # VP 結構錨定 vs ATR 動態風報比
        vp_loc = calculate_rolling_vp(df_slice, window=120)
        vah, poc, val = vp_loc.get("vah", 0), vp_loc.get("poc", 0), vp_loc.get("val", 0)
        va_width = vah - val
        use_vp_struct = False

        if vah > 0 and val > 0 and poc > 0 and va_width > 0:
            poc_rel = (poc - val) / va_width
            in_va = val < entry_price < vah
            if is_long and poc_rel <= 0.40 and entry_price <= (poc + curr_atr * 1.5) and in_va:
                vp_sl = round_price(val - curr_atr * 0.25)
                vp_sl_dist = entry_price - vp_sl
                vp_rr = (vah - entry_price) / vp_sl_dist if vp_sl_dist > 0 else 0
                if vp_rr >= 0.8:
                    sl_price, tp1_price, tp2_price = vp_sl, round_price((poc + vah) / 2), round_price(vah)
                    sl_dist, tp2_mult, use_vp_struct = vp_sl_dist, vp_rr, True
            elif (not is_long) and poc_rel >= 0.60 and entry_price >= (poc - curr_atr * 1.5) and in_va:
                vp_sl = round_price(vah + curr_atr * 0.25)
                vp_sl_dist = vp_sl - entry_price
                vp_rr = (entry_price - val) / vp_sl_dist if vp_sl_dist > 0 else 0
                if vp_rr >= 0.8:
                    sl_price, tp1_price, tp2_price = vp_sl, round_price((poc + val) / 2), round_price(val)
                    sl_dist, tp2_mult, use_vp_struct = vp_sl_dist, vp_rr, True

        if not use_vp_struct:
            # 統一以 1.8 * ATR 作為止損寬度 (下限 0.8%、上限 4.0%)，讓 BTC/ETH/SOL 享有完全一致的波動呼吸空間
            sl_dist = max(entry_price * 0.008, min(entry_price * 0.040, 1.8 * curr_atr))
            h4_sc, day_sc = state.get("structure_score", 0), state.get("bias_score", 0)
            triple = (h4_sc > 5 and day_sc > 5) if is_long else (h4_sc < -5 and day_sc < -5)
            tp2_mult = 3.20 if triple else 2.60
            if is_long:
                sl_price = round_price(entry_price - sl_dist)
                tp1_price = round_price(entry_price + sl_dist * 1.50)
                tp2_price = round_price(entry_price + sl_dist * tp2_mult)
            else:
                sl_price = round_price(entry_price + sl_dist)
                tp1_price = round_price(entry_price - sl_dist * 1.50)
                tp2_price = round_price(entry_price - sl_dist * tp2_mult)

        tp1_r = abs(tp1_price - entry_price) / sl_dist if sl_dist > 0 else 1.50
        tp2_r = abs(tp2_price - entry_price) / sl_dist if sl_dist > 0 else tp2_mult

        sig_obj = {
            "df_index": i,
            "index": i,
            "time": t,
            "type": "long" if is_long else "short",
            "price": round_price(entry_price),
            "sl": sl_price,
            "tp": tp2_price,
            "tp1": tp1_price,
            "tp2": tp2_price,
            "sl_pct": round((abs(entry_price - sl_price) / entry_price) * 100, 2),
            "tp1_pct": round((abs(tp1_price - entry_price) / entry_price) * 100, 2),
            "tp2_pct": round((abs(tp2_price - entry_price) / entry_price) * 100, 2),
            "score": score,
            "text": f"{'L' if is_long else 'S'}{score}",
            "mode": state["mode"],
            "reason": "+".join(state["details"]),
            "vp_mode": "VP結構錨定" if use_vp_struct else "ATR倍數",
            "vp_rr": round(tp2_r, 2),
        }

        hit_tp1 = False
        exit_found = False
        exit_bar_idx = len(df) - 1
        be_trail = round_price(entry_price + sl_dist * 0.10) if is_long else round_price(entry_price - sl_dist * 0.10)

        for k in range(i + 1, len(df)):
            h_k, l_k = float(df["high"].iloc[k]), float(df["low"].iloc[k])
            t_k = int(df["timestamp"].iloc[k]) if "timestamp" in df.columns else int(df.index[k])

            hit_sl = (l_k <= sl_price) if is_long else (h_k >= sl_price)
            hit_t1 = (h_k >= tp1_price) if is_long else (l_k <= tp1_price)
            hit_t2 = (h_k >= tp2_price) if is_long else (l_k <= tp2_price)
            hit_be = (l_k <= be_trail) if is_long else (h_k >= be_trail)

            if not hit_tp1:
                if hit_sl:
                    sig_obj.update({"exit_type": "SL", "exit_time": t_k, "exit_price": sl_price, "status": "LOSS", "pnl_r": round(-1.0 - FEE_FRICTION_R, 2)})
                    exit_found, exit_bar_idx = True, k
                    break
                elif hit_t1:
                    hit_tp1 = True
                    sig_obj["tp1_time"] = t_k
                    if hit_t2:
                        sig_obj.update({"exit_type": "TP2", "exit_time": t_k, "exit_price": tp2_price, "status": "WIN", "pnl_r": round(0.5 * tp1_r + 0.5 * tp2_r - FEE_FRICTION_R, 2)})
                        exit_found, exit_bar_idx = True, k
                        last_tp2_exit_idx = k
                        break
            else:
                # 保守結算原則：同根 K 線若同時觸及 BE 與 TP2，優先判 BE 避免樂觀偏差
                if hit_be:
                    sig_obj.update({"exit_type": "BE", "exit_time": t_k, "exit_price": be_trail, "status": "WIN_PARTIAL", "pnl_r": round(0.5 * tp1_r + 0.5 * 0.10 - FEE_FRICTION_R, 2)})
                    exit_found, exit_bar_idx = True, k
                    break
                elif hit_t2:
                    sig_obj.update({"exit_type": "TP2", "exit_time": t_k, "exit_price": tp2_price, "status": "WIN", "pnl_r": round(0.5 * tp1_r + 0.5 * tp2_r - FEE_FRICTION_R, 2)})
                    exit_found, exit_bar_idx = True, k
                    last_tp2_exit_idx = k
                    break

            bars_held = k - i
            # 至少持倉滿 8 小時且每 4 根檢核一次，反向分數達極端 (35/65) 才觸發 AI_EXIT，避免剛進場被震出
            if bars_held >= 8 and (bars_held % 4 == 0):
                df_k_slice = df.iloc[max(0, k - 80):k + 1]
                s4_k, sd_k = _slice_htf(t_k)
                state_k = evaluate_trading_state(df_k_slice, s4_k, sd_k, cg_data=None, long_th=long_th, short_th=short_th)
                ai_exit_trigger = (state_k["total_score"] < 35) if is_long else (state_k["total_score"] > 65)
                if ai_exit_trigger:
                    exit_p = float(df["close"].iloc[k])
                    rem_r = ((exit_p - entry_price) if is_long else (entry_price - exit_p)) / sl_dist if sl_dist > 0 else 0.0
                    ai_pnl = round((0.5 * tp1_r + 0.5 * rem_r if hit_tp1 else rem_r) - FEE_FRICTION_R, 2)
                    sig_obj.update({"exit_type": "AI_EXIT", "exit_time": t_k, "exit_price": round_price(exit_p), "pnl_r": ai_pnl, "status": "WIN" if ai_pnl > 0 else "LOSS"})
                    exit_found, exit_bar_idx = True, k
                    break

            # 盤整消耗逾時：滿 24 小時且「當下仍困在未突破區 (< 0.40R)」主動平倉，避免死魚單最終演變成 -1.1R 滿額止損
            if not hit_tp1 and bars_held >= 24:
                exit_p_now = float(df["close"].iloc[k])
                curr_r_now = ((exit_p_now - entry_price) if is_long else (entry_price - exit_p_now)) / sl_dist if sl_dist > 0 else 0.0
                if -0.75 < curr_r_now < 0.40:
                    vol_held_avg = float(df["volume"].iloc[i + 1:k + 1].mean())
                    vol_entry = float(df["volume"].iloc[i])
                    if is_long:
                        is_decay = (float(df["high"].iloc[i + 1:k + 1].max()) < entry_price + sl_dist * 0.5) and (vol_held_avg < vol_entry * 0.85)
                        fails = sum(1 for idx_s in range(i + 1, k + 1) if float(df["high"].iloc[idx_s]) >= entry_price + sl_dist * 0.3 and float(df["close"].iloc[idx_s]) <= entry_price + sl_dist * 0.15)
                    else:
                        is_decay = (float(df["low"].iloc[i + 1:k + 1].min()) > entry_price - sl_dist * 0.5) and (vol_held_avg < vol_entry * 0.85)
                        fails = sum(1 for idx_s in range(i + 1, k + 1) if float(df["low"].iloc[idx_s]) <= entry_price - sl_dist * 0.3 and float(df["close"].iloc[idx_s]) >= entry_price - sl_dist * 0.15)

                    if is_decay or fails >= 2:
                        decay_pnl = round(curr_r_now - FEE_FRICTION_R, 2)
                        sig_obj.update({"exit_type": "DECAY", "exit_time": t_k, "exit_price": round_price(exit_p_now), "status": "EXPIRED", "pnl_r": decay_pnl})
                        exit_found, exit_bar_idx = True, k
                        break

        if not exit_found:
            sig_obj["status"] = "WIN_PARTIAL" if hit_tp1 else "HOLD"
            sig_obj["pnl_r"] = round(0.5 * tp1_r - FEE_FRICTION_R, 2) if hit_tp1 else 0.0

        signals.append(sig_obj)
        last_signal_idx = i
        active_exit_idx = exit_bar_idx
        last_signal_type = "long" if is_long else "short"
        last_signal_price = entry_price

    return signals


def summarize_backtest(evaluated_signals: list) -> dict:
    wins = sum(1 for s in evaluated_signals if s.get("status") in ["WIN", "WIN_PARTIAL"])
    losses = sum(1 for s in evaluated_signals if s.get("status") == "LOSS")
    partials = sum(1 for s in evaluated_signals if s.get("status") == "WIN_PARTIAL")
    total_trades = len(evaluated_signals)
    closed_trades = wins + losses
    total_pnl_r = sum(s.get("pnl_r", 0.0) for s in evaluated_signals)

    long_signals = [s for s in evaluated_signals if s["type"] == "long"]
    short_signals = [s for s in evaluated_signals if s["type"] == "short"]

    long_wins = sum(1 for s in long_signals if s.get("status") in ["WIN", "WIN_PARTIAL"])
    long_losses = sum(1 for s in long_signals if s.get("status") == "LOSS")
    long_closed = long_wins + long_losses
    long_win_rate = round((long_wins / long_closed) * 100, 2) if long_closed > 0 else 0.0

    short_wins = sum(1 for s in short_signals if s.get("status") in ["WIN", "WIN_PARTIAL"])
    short_losses = sum(1 for s in short_signals if s.get("status") == "LOSS")
    short_closed = short_wins + short_losses
    short_win_rate = round((short_wins / short_closed) * 100, 2) if short_closed > 0 else 0.0

    win_rate = round((wins / closed_trades) * 100, 2) if closed_trades > 0 else 0.0
    total_win_r = sum(s.get("pnl_r", 0.0) for s in evaluated_signals if s.get("pnl_r", 0.0) > 0)
    total_loss_r = abs(sum(s.get("pnl_r", 0.0) for s in evaluated_signals if s.get("pnl_r", 0.0) < 0))
    profit_factor = round(total_win_r / total_loss_r, 2) if total_loss_r > 0 else (999.0 if total_win_r > 0 else 0.0)

    equity_curve = []
    cum_r = peak_r = max_dd_r = 0.0
    for s in evaluated_signals:
        pnl = float(s.get("pnl_r", 0.0))
        cum_r = round(cum_r + pnl, 2)
        if cum_r > peak_r:
            peak_r = cum_r
        max_dd_r = max(max_dd_r, round(peak_r - cum_r, 2))
        equity_curve.append({"time": int(s.get("exit_time") or s.get("time") or 0), "value": cum_r, "trade_pnl": pnl})

    bt_scores = [s["score"] for s in evaluated_signals] if evaluated_signals else []
    score_avg = round(sum(bt_scores) / len(bt_scores), 1) if bt_scores else 50.0

    return {
        "total_trades": total_trades,
        "closed_trades": closed_trades,
        "wins": wins,
        "losses": losses,
        "partials": partials,
        "win_rate": win_rate,
        "long_total": len(long_signals),
        "long_wins": long_wins,
        "long_win_rate": long_win_rate,
        "short_total": len(short_signals),
        "short_wins": short_wins,
        "short_win_rate": short_win_rate,
        "net_pnl_r": round(total_pnl_r, 2),
        "max_drawdown_r": round(max_dd_r, 2),
        "profit_factor": profit_factor,
        "score_avg": score_avg,
        "equity_curve": equity_curve,
    }

import asyncio
import os
import pandas as pd
import requests

try:
    import httpx
    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False

from core.cache import CACHE

TF_MAP = {"15": "15m", "60": "1h", "240": "4h", "D": "1d", "W": "1w"}
COINGLASS_API_KEY = os.environ.get("COINGLASS_API_KEY", "")


async def fetch_binance_candles_async(symbol: str = "BTCUSDT", interval: str = "60", limit: int = 1000) -> pd.DataFrame:
    clean_sym = symbol.replace("BINANCE:", "").replace("OKX:", "").replace("/", "").upper()
    cache_key = f"binance_candles_{clean_sym}_{interval}_{limit}"
    cached = CACHE.get(cache_key)
    if cached is not None and isinstance(cached, pd.DataFrame) and not cached.empty:
        return cached

    interval_map = {
        "15": "15m", "15m": "15m",
        "60": "1h", "1h": "1h",
        "240": "4h", "4h": "4h",
        "D": "1d", "d": "1d",
        "W": "1w", "w": "1w",
    }
    bn_interval = interval_map.get(str(interval), "1h")

    if limit <= 1000:
        url = f"https://api.binance.com/api/v3/klines?symbol={clean_sym}&interval={bn_interval}&limit={limit}"
        data = None
        if HAS_HTTPX:
            try:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    res = await client.get(url)
                    if res.status_code == 200:
                        data = res.json()
            except Exception as e:
                print(f"[httpx fetch_binance_candles] 抓取失敗: {e}")

        if data is None:
            try:
                loop = asyncio.get_running_loop()
                res = await loop.run_in_executor(None, lambda: requests.get(url, timeout=5))
                if res.status_code == 200:
                    data = res.json()
            except Exception as e:
                print(f"[requests fetch_binance_candles] 抓取失敗: {e}")
                return pd.DataFrame()

        if not data:
            return pd.DataFrame()

        candles = [{
            "timestamp": int(c[0]) / 1000.0,
            "open": float(c[1]),
            "high": float(c[2]),
            "low": float(c[3]),
            "close": float(c[4]),
            "volume": float(c[5]),
        } for c in data]
        df = pd.DataFrame(candles)
    else:
        all_raw = []
        end_time = None
        remaining = limit
        while len(all_raw) < limit:
            fetch_len = min(1000, remaining)
            url = f"https://api.binance.com/api/v3/klines?symbol={clean_sym}&interval={bn_interval}&limit={fetch_len}"
            if end_time:
                url += f"&endTime={end_time}"
            data = None
            try:
                if HAS_HTTPX:
                    async with httpx.AsyncClient(timeout=6.0) as client:
                        res = await client.get(url)
                        if res.status_code == 200:
                            data = res.json()
                if data is None:
                    loop = asyncio.get_running_loop()
                    res = await loop.run_in_executor(None, lambda: requests.get(url, timeout=6))
                    if res.status_code == 200:
                        data = res.json()
            except Exception as e:
                print(f"[multi-page fetch_binance] 抓取失敗: {e}")
                break

            if not data:
                break
            all_raw = data + all_raw
            end_time = int(data[0][0]) - 1
            remaining -= len(data)
            if len(data) < fetch_len:
                break

        candles = [{
            "timestamp": int(c[0]) / 1000.0,
            "open": float(c[1]),
            "high": float(c[2]),
            "low": float(c[3]),
            "close": float(c[4]),
            "volume": float(c[5]),
        } for c in all_raw]
        df = pd.DataFrame(candles)
        if not df.empty:
            df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    ttl = 30.0
    if str(interval) in ["240", "4h"]:
        ttl = 180.0
    elif str(interval) in ["D", "d"]:
        ttl = 600.0

    CACHE.set(cache_key, df, custom_ttl=ttl)
    return df


async def fetch_fear_and_greed_async() -> dict:
    cache_key = "fear_and_greed_index"
    cached = CACHE.get(cache_key)
    if cached is not None:
        return cached

    url = "https://api.alternative.me/fng/"
    res_data = {"value": 25, "classification": "Fear", "update_text": "25 (Fear)"}
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

    try:
        if HAS_HTTPX:
            async with httpx.AsyncClient(timeout=3.0) as client:
                res = await client.get(url, headers=headers)
                if res.status_code == 200:
                    data = res.json()
                    if "data" in data and len(data["data"]) > 0:
                        val = int(data["data"][0]["value"])
                        cls = data["data"][0]["value_classification"]
                        res_data = {"value": val, "classification": cls, "update_text": f"{val} ({cls})"}
        else:
            loop = asyncio.get_running_loop()
            res = await loop.run_in_executor(None, lambda: requests.get(url, headers=headers, timeout=3))
            if res.status_code == 200:
                data = res.json()
                if "data" in data and len(data["data"]) > 0:
                    val = int(data["data"][0]["value"])
                    cls = data["data"][0]["value_classification"]
                    res_data = {"value": val, "classification": cls, "update_text": f"{val} ({cls})"}
    except Exception:
        pass

    CACHE.set(cache_key, res_data, custom_ttl=300.0)
    return res_data


async def fetch_derivatives_metrics_async(symbol: str = "BTCUSDT", df_candles: pd.DataFrame = None) -> dict:
    """
    整合 Binance 公開永續合約與現貨數據：
    - 資金費率 Funding Rate（U本位 65% + 幣本位 35%）
    - 12H 持倉量變化 Open Interest (OI) 與 12H 價格變化四象限矩陣
    - 12H 現貨 CVD（Cumulative Volume Delta）訂單流
    """
    clean_sym = symbol.replace("BINANCE:", "").replace("OKX:", "").replace("USDT", "").replace("USD", "").upper()
    if not clean_sym:
        clean_sym = "BTC"

    cache_key = f"cg_metrics_{clean_sym}"
    cached = CACHE.get(cache_key)
    if cached is not None:
        return cached

    funding_rate = 0.0001
    oi_latest = 0.0
    oi_change_pct = 0.0
    price_change_pct = 0.0
    cvd_status = "買賣動能均衡"
    cvd_score = 0
    fr_delta = 0.0

    if df_candles is not None and not df_candles.empty and len(df_candles) >= 2:
        ref_idx = max(0, len(df_candles) - 12)
        p_prev = float(df_candles["close"].iloc[ref_idx])
        p_curr = float(df_candles["close"].iloc[-1])
        if p_prev > 0:
            price_change_pct = ((p_curr - p_prev) / p_prev) * 100.0

    if HAS_HTTPX:
        async with httpx.AsyncClient(timeout=4.0) as client:
            u_fr_url = f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={clean_sym}USDT&limit=12"
            coin_fr_url = f"https://dapi.binance.com/dapi/v1/fundingRate?symbol={clean_sym}USD_PERP&limit=12"
            oi_url = f"https://fapi.binance.com/futures/data/openInterestHist?symbol={clean_sym}USDT&period=1h&limit=12"
            spot_cvd_url = f"https://api.binance.com/api/v3/klines?symbol={clean_sym}USDT&interval=1h&limit=12"

            try:
                r_u_fr, r_coin_fr, r_oi, r_spot = await asyncio.gather(
                    client.get(u_fr_url),
                    client.get(coin_fr_url),
                    client.get(oi_url),
                    client.get(spot_cvd_url),
                    return_exceptions=True,
                )

                fr_u = 0.0001
                fr_coin = 0.0001
                if isinstance(r_u_fr, httpx.Response) and r_u_fr.status_code == 200:
                    fr_data = r_u_fr.json()
                    if len(fr_data) >= 2:
                        fr_u = float(fr_data[-1].get("fundingRate", 0.0001))
                        fr_old = float(fr_data[0].get("fundingRate", 0.0001))
                        fr_delta = fr_u - fr_old

                if isinstance(r_coin_fr, httpx.Response) and r_coin_fr.status_code == 200:
                    c_data = r_coin_fr.json()
                    if c_data and isinstance(c_data, list):
                        fr_coin = float(c_data[-1].get("fundingRate", 0.0001))

                funding_rate = fr_u * 0.65 + fr_coin * 0.35

                if isinstance(r_oi, httpx.Response) and r_oi.status_code == 200:
                    oi_list = r_oi.json()
                    if len(oi_list) >= 2:
                        oi_prev = float(oi_list[0].get("sumOpenInterestValue", 1))
                        oi_curr = float(oi_list[-1].get("sumOpenInterestValue", 1))
                        oi_latest = oi_curr
                        if oi_prev > 0:
                            oi_change_pct = ((oi_curr - oi_prev) / oi_prev) * 100.0

                if isinstance(r_spot, httpx.Response) and r_spot.status_code == 200:
                    spot_klines = r_spot.json()
                    if spot_klines and len(spot_klines) >= 2:
                        p_open_12h = float(spot_klines[0][1])
                        p_close_now = float(spot_klines[-1][4])
                        if p_open_12h > 0:
                            price_change_pct = ((p_close_now - p_open_12h) / p_open_12h) * 100.0

                    net_spot_cvd = 0.0
                    for k in spot_klines:
                        tot_vol = float(k[5])
                        buy_vol = float(k[9])
                        sell_vol = tot_vol - buy_vol
                        net_spot_cvd += (buy_vol - sell_vol)

                    if net_spot_cvd > 0 and price_change_pct < 0:
                        cvd_status = f"吸收背離 (12H淨買入 +{net_spot_cvd:.1f} {clean_sym} 但價格下破，賣盤掛單吸收買盤)"
                        cvd_score = -15
                    elif net_spot_cvd > 0 and price_change_pct >= 0:
                        cvd_status = f"現貨主動拉盤 (12H淨買入 +{net_spot_cvd:.1f} {clean_sym} 價量配合上揚)"
                        cvd_score = 15
                    elif net_spot_cvd < 0 and price_change_pct < 0:
                        cvd_status = f"現貨拋售壓盤 (12H淨賣出 {net_spot_cvd:.1f} {clean_sym} 價格順勢下挫)"
                        cvd_score = -15
                    elif net_spot_cvd < 0 and price_change_pct >= 0:
                        cvd_status = f"軋空背離 (12H淨賣出 {net_spot_cvd:.1f} {clean_sym} 但價格反彈，賣盤流動性竭盡)"
                        cvd_score = 10
                    else:
                        cvd_status = "現貨主動動能持平"
                        cvd_score = 0
            except Exception:
                pass

    price_up = price_change_pct >= 0
    oi_up = oi_change_pct >= 0

    if price_up and oi_up:
        matrix_status = "強烈看多"
        matrix_desc = "新資金持續湧入開多拉盤，趨勢極強，適合順勢做多或持多單。"
        matrix_score = 25
        matrix_badge = "強烈看多 (新多頭入場)"
        matrix_color = "#0ECB81"
    elif price_up and not oi_up:
        matrix_status = "謹慎看多"
        matrix_desc = "空頭被迫平倉（軋空推動），非新多頭入場，反彈動能隨時可能耗盡。"
        matrix_score = 10
        matrix_badge = "謹慎看多 (軋空推動)"
        matrix_color = "#38BDF8"
    elif not price_up and oi_up:
        matrix_status = "強烈看空"
        matrix_desc = "新資金持續湧入加碼開空，空頭力量強勁，適合順勢做空或空單續抱。"
        matrix_score = -25
        matrix_badge = "強烈看空 (新空頭入場)"
        matrix_color = "#F6465D"
    else:
        matrix_status = "謹慎看空 / 尋求底部"
        matrix_desc = "多頭主動平倉止損，當 OI 跌至相對低位時隨時可能見底反彈。"
        matrix_score = -10
        matrix_badge = "尋求底部 (多頭洗盤)"
        matrix_color = "#F59E0B"

    funding_rate_pct = funding_rate * 100.0
    fr_delta_pct = fr_delta * 100.0
    if funding_rate_pct < 0:
        fr_score = 25
        fr_desc = f"資金費率轉負 ({funding_rate_pct:.4f}%)，空頭支付利息，具備軋空潛力 (+25)"
    elif fr_delta < -0.00001:
        heat_penalty = min(15.0, (funding_rate_pct / 0.03) * 15.0) if funding_rate_pct > 0 else 0.0
        fr_score = max(5, int(round(20.0 - heat_penalty)))
        fr_desc = f"資金費率降溫 (降幅 {abs(fr_delta_pct):.4f}%)，多頭過熱釋放 (+{fr_score})"
    elif fr_delta > 0.00002:
        fr_score = max(-25, int(round(-10 - (funding_rate_pct / 0.02) * 15.0)))
        fr_desc = f"資金費率升溫 (增幅 +{fr_delta_pct:.4f}%)，槓桿積聚警惕回調 ({fr_score})"
    else:
        fr_score = 5
        fr_desc = f"資金費率持平微溫 ({funding_rate_pct:.4f}%) (+5)"

    if oi_change_pct >= 2.0:
        oi_score = 20 if price_up else -20
        oi_desc = f"12H OI 拉升 +{oi_change_pct:.2f}% ({'新多增倉' if price_up else '新空增倉'})"
    elif oi_change_pct <= -2.0:
        oi_score = 10 if price_up else -10
        oi_desc = f"12H OI 減少 {oi_change_pct:.2f}% ({'空頭平倉' if price_up else '多頭止損'})"
    elif oi_change_pct > 0:
        oi_score = 5
        oi_desc = f"12H OI 微幅增長 (+{oi_change_pct:.2f}%)"
    elif oi_change_pct < 0:
        oi_score = -5
        oi_desc = f"12H OI 微幅下降 ({oi_change_pct:.2f}%)"
    else:
        oi_score = 0
        oi_desc = "持倉量維持平穩 (0)"

    res_dict = {
        "funding_rate": funding_rate,
        "funding_rate_pct": round(funding_rate_pct, 4),
        "fr_score": fr_score,
        "fr_desc": fr_desc,
        "oi_latest": oi_latest,
        "oi_change_pct": round(oi_change_pct, 2),
        "price_change_pct": round(price_change_pct, 2),
        "oi_score": oi_score,
        "oi_desc": oi_desc,
        "cvd_status": cvd_status,
        "cvd_score": cvd_score,
        "matrix_status": matrix_status,
        "matrix_desc": matrix_desc,
        "matrix_score": matrix_score,
        "matrix_badge": matrix_badge,
        "matrix_color": matrix_color,
    }
    CACHE.set(cache_key, res_dict, custom_ttl=45.0)
    return res_dict

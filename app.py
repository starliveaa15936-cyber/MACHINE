from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, FileResponse, Response
import numpy as np
import pandas as pd
import requests
import asyncio
import time
import os
import math
from datetime import datetime, timezone

try:
    import httpx
    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False

app = FastAPI(title="THE MACHINE Trading Engine")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 時間週期對照表：前端傳來的 interval 參數 -> Binance K 線週期
TF_MAP = {"15": "15m", "60": "1h", "240": "4h", "D": "1d", "W": "1w"}

# ===== 動態價格精度工具 (支援 BTC 高價幣至 PEPE/DOGE 低價幣) =====
def round_price(val: float) -> float:
    val = float(val)
    a = abs(val)
    if a == 0:
        return 0.0
    if a >= 1000:
        return round(val, 2)
    if a >= 10:
        return round(val, 3)
    if a >= 1:
        return round(val, 4)
    if a >= 0.01:
        return round(val, 5)
    if a >= 0.0001:
        return round(val, 6)
    return round(val, 8)

# ===== 高效記憶體 TTL 快取 (含上限防記憶體洩漏) =====
class SimpleTTLCache:
    def __init__(self, ttl_seconds: int = 15, max_size: int = 256):
        self.ttl = ttl_seconds
        self.max_size = max_size
        self.cache = {}

    def get(self, key: str):
        if key in self.cache:
            val, expire = self.cache[key]
            if time.time() < expire:
                return val
            else:
                del self.cache[key]
        return None

    def set(self, key: str, val, custom_ttl: float = None):
        now = time.time()
        if len(self.cache) >= self.max_size:
            expired = [k for k, (_, exp) in self.cache.items() if now >= exp]
            for k in expired:
                del self.cache[k]
            if len(self.cache) >= self.max_size:
                oldest_key = min(self.cache, key=lambda k: self.cache[k][1])
                del self.cache[oldest_key]
        ttl = custom_ttl if custom_ttl is not None else self.ttl
        self.cache[key] = (val, now + ttl)

CACHE = SimpleTTLCache(ttl_seconds=20)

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
        "W": "1w", "w": "1w"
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
            "volume": float(c[5])
        } for c in data]
        df = pd.DataFrame(candles)
    else:
        # 超過 1000 根自動分頁抓取多頁數據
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
            "volume": float(c[5])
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

# 🔥 極速 OKX 數據源 (即時輪詢優先使用 OKX，全量歷史/回測自動使用 Binance)
async def fetch_okx_candles_async(symbol: str = "BTCUSDT", interval: str = "60", limit: int = 1000) -> pd.DataFrame:
    clean_sym = symbol.replace("BINANCE:", "").replace("OKX:", "").replace("/", "").replace("USDT", "").upper()
    if not clean_sym:
        clean_sym = "BTC"

    # 若為大數據回測 (limit > 120)，直接使用 Binance 獲取 1000 根完整歷史
    if limit > 120:
        return await fetch_binance_candles_async(f"{clean_sym}USDT", interval, limit)

    cache_key = f"okx_candles_{clean_sym}_{interval}_{limit}"
    cached = CACHE.get(cache_key)
    if cached is not None and isinstance(cached, pd.DataFrame) and not cached.empty:
        return cached

    inst_id = f"{clean_sym}-USDT-SWAP"
    bar_map = {
        "15": "15m", "15m": "15m",
        "60": "1H",  "1h": "1H",
        "240": "4H", "4h": "4H",
        "D": "1Dutc", "d": "1Dutc",
        "W": "1Wutc", "w": "1Wutc"
    }
    bar = bar_map.get(str(interval), "1H")
    url = f"https://www.okx.com/api/v5/market/candles?instId={inst_id}&bar={bar}&limit={limit}"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    try:
        if HAS_HTTPX:
            async with httpx.AsyncClient(timeout=5.0) as client:
                res = await client.get(url, headers=headers)
                if res.status_code == 200:
                    res_data = res.json()
                    if res_data.get("code") == "0" and res_data.get("data"):
                        raw_candles = res_data["data"]
                        raw_candles.reverse()
                        rows = [{
                            "timestamp": int(c[0]) / 1000.0,
                            "open": float(c[1]),
                            "high": float(c[2]),
                            "low": float(c[3]),
                            "close": float(c[4]),
                            "volume": float(c[5])
                        } for c in raw_candles]
                        df = pd.DataFrame(rows)
                        if not df.empty:
                            CACHE.set(cache_key, df)
                            return df
    except Exception as e:
        print(f"[OKX API Fetch] 失敗，切換至 Binance 備援: {e}")

    return await fetch_binance_candles_async(f"{clean_sym}USDT", interval, limit)

# 動態抓取實時恐慌與貪婪指數 (Fear & Greed Index)
async def fetch_fear_and_greed_async():
    cache_key = "fear_and_greed_index"
    cached = CACHE.get(cache_key)
    if cached is not None:
        return cached

    url = "https://api.alternative.me/fng/"
    res_data = {"value": 25, "classification": "Fear", "update_text": "25 (恐慌)"}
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
        # API 短暫無回應時使用備用指數並寫入 5 分鐘快取，避免頻繁請求連線失敗
        pass

    CACHE.set(cache_key, res_data, custom_ttl=300.0)
    return res_data

# ===== 🌙 月相計算模組 (Lunar Phase Module) =====
# 純天文數學演算，不需要任何外部 API，離線可用
# 演算法參考：Jean Meeus "Astronomical Algorithms" Ch.49 簡化版本
# 精度：±1天以內（對交易分析已足夠）

def calculate_lunar_phase(ts: float = None, df: pd.DataFrame = None) -> dict:
    """
    計算指定 Unix 時間戳（秒）的月相資訊與動態效用驗證。
    
    月相方向邏輯：
        - 滿月前後 (🌕)：預期市場情緒偏樂觀看多 (+分數)
        - 新月前後 (🌑)：預期市場情緒偏謹慎看空 (-分數)
    
    動態效力驗證與衰減機制 (Failure Decay)：
        - 若處於滿月 (看多)，但相比半個月前 (約 14.7 天前的對應新月) 價格卻下跌 -> 代表月相指標失效！分數大幅遞減衰減。
        - 若處於新月 (看空)，但相比半個月前 (約 14.7 天前的對應滿月) 價格卻上漲 -> 代表月相指標失效！分數大幅遞減衰減。
    """
    if ts is None:
        ts = time.time()

    # 將 Unix 時間戳轉為儒略日 (Julian Day Number)
    JD = ts / 86400.0 + 2440587.5

    # 距離已知新月 J2000.0 基準點 (2000年1月6日 18:14 UTC) 的天數
    KNOWN_NEW_MOON_JD = 2451550.09765
    SYNODIC_MONTH = 29.530588853  # 朔望月天數

    # 計算從基準新月起已過的週期數與相位
    elapsed = JD - KNOWN_NEW_MOON_JD
    cycles = elapsed / SYNODIC_MONTH
    phase_frac = cycles - math.floor(cycles)  # 0.0 ~ 1.0（0=新月, 0.5=滿月）
    phase_angle = phase_frac * 360.0          # 0 ~ 360 度

    # 月面照亮率（Illumination）
    illumination = round((1 - math.cos(math.radians(phase_angle))) / 2 * 100, 1)

    # 判斷月相名稱
    if phase_frac < 0.0625 or phase_frac >= 0.9375:
        phase_name = "新月"
        phase_emoji = "🌑"
    elif phase_frac < 0.1875:
        phase_name = "眉月（娥眉月）"
        phase_emoji = "🌒"
    elif phase_frac < 0.3125:
        phase_name = "上弦月"
        phase_emoji = "🌓"
    elif phase_frac < 0.4375:
        phase_name = "盈凸月"
        phase_emoji = "🌔"
    elif phase_frac < 0.5625:
        phase_name = "滿月"
        phase_emoji = "🌕"
    elif phase_frac < 0.6875:
        phase_name = "虧凸月"
        phase_emoji = "🌖"
    elif phase_frac < 0.8125:
        phase_name = "下弦月"
        phase_emoji = "🌗"
    else:
        phase_name = "殘月"
        phase_emoji = "🌘"

    # 計算距離下一個關鍵月相的天數
    key_phases = [
        (0.0,  "新月",  "🌑"),
        (0.25, "上弦月", "🌓"),
        (0.5,  "滿月",  "🌕"),
        (0.75, "下弦月", "🌗"),
        (1.0,  "新月",  "🌑"),
    ]
    days_to_next = SYNODIC_MONTH
    next_phase_name = "新月"
    next_phase_emoji = "🌑"
    for kp_frac, kp_name, kp_emoji in key_phases:
        days_diff = (kp_frac - phase_frac) * SYNODIC_MONTH
        if days_diff > 0.1:
            if days_diff < days_to_next:
                days_to_next = days_diff
                next_phase_name = kp_name
                next_phase_emoji = kp_emoji
    days_to_next = round(days_to_next, 1)

    # ===== 月相評分模型 (滿月看多+7, 新月看空-7) =====
    # cos(180°)=-1 -> 滿月給 +1 基礎值；cos(0°)=+1 -> 新月給 -1 基礎值
    raw_lunar = -math.cos(math.radians(phase_angle))  # +1(滿月) ~ -1(新月)
    base_score = round(raw_lunar * 5.0)                # -5 ~ +5 基礎分

    is_near_full_moon = 0.42 < phase_frac < 0.58
    is_near_new_moon  = phase_frac < 0.08 or phase_frac > 0.92
    bonus = 2 if is_near_full_moon else (-2 if is_near_new_moon else 0)
    raw_score = max(-7, min(7, base_score + bonus))

    # ===== 動態趨勢校驗與指標失效衰減 (Trend Validation & Failure Decay) =====
    lunar_score = raw_score
    is_invalidated = False
    price_change_pct = 0.0

    if df is not None and not df.empty and len(df) >= 24:
        curr_price = float(df['close'].iloc[-1])
        # 計算半個朔望月 (約 14.76 天 = 354 小時) 前的對照價格
        target_ts = ts - (SYNODIC_MONTH / 2.0) * 86400.0
        
        ref_price = 0.0
        if 'timestamp' in df.columns:
            df_times = df['timestamp'].astype(float)
            idx = (df_times - target_ts).abs().idxmin()
            ref_price = float(df.loc[idx, 'close'])
        elif 'time' in df.columns:
            df_times = df['time'].astype(float)
            idx = (df_times - target_ts).abs().idxmin()
            ref_price = float(df.loc[idx, 'close'])
        else:
            ref_offset = min(len(df) - 1, 354)
            ref_price = float(df['close'].iloc[-ref_offset])

        if ref_price > 0:
            price_change_pct = ((curr_price - ref_price) / ref_price) * 100.0

            # 滿月看多 (+分)，但相較新月實質下跌 (price_change_pct < -0.2%) -> 指標失效，分數大幅遞減衰減
            if raw_score > 0 and price_change_pct < -0.2:
                is_invalidated = True
                decay_factor = max(0.0, 1.0 - (abs(price_change_pct) / 3.0))
                lunar_score = int(round(raw_score * decay_factor))

            # 新月看空 (-分)，但相較滿月實質上漲 (price_change_pct > 0.2%) -> 指標失效，分數大幅遞減衰減
            elif raw_score < 0 and price_change_pct > 0.2:
                is_invalidated = True
                decay_factor = max(0.0, 1.0 - (abs(price_change_pct) / 3.0))
                lunar_score = int(round(raw_score * decay_factor))

    # 生成詳細說明文字
    if is_invalidated:
        detail = f"{phase_emoji} {phase_name}（照亮{illumination}%）⚠️ 較半月前({price_change_pct:+.1f}%) 逆向指標失效，分數遞減至 {lunar_score:+d}分"
    elif lunar_score >= 4:
        detail = f"{phase_emoji} {phase_name}（照亮{illumination}%）→ 滿月看多情緒 (+{lunar_score}分)"
    elif lunar_score <= -4:
        detail = f"{phase_emoji} {phase_name}（照亮{illumination}%）→ 新月看空情緒 ({lunar_score}分)"
    else:
        detail = f"{phase_emoji} {phase_name}（照亮{illumination}%）→ 月相情緒中性 ({lunar_score:+d}分)"

    return {
        "phase_angle":    round(phase_angle, 1),
        "phase_frac":     round(phase_frac, 4),
        "illumination":   illumination,
        "phase_name":     phase_name,
        "phase_emoji":    phase_emoji,
        "days_to_next":   days_to_next,
        "next_phase":     f"{next_phase_emoji} {next_phase_name}",
        "lunar_score":    lunar_score,
        "is_invalidated": is_invalidated,
        "price_change":   round(price_change_pct, 2),
        "detail":         detail,
    }

# ATR (Average True Range) 真實波動區間指標計算
def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:

    if 'atr' in df.columns and not df['atr'].empty:
        return df['atr']
    if df.empty or len(df) < period:
        return pd.Series(dtype=float)
    high = df['high']
    low = df['low']
    close = df['close']
    prev_close = close.shift(1)
    
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    return atr

# 🔥 核心：C 模式 Rolling Window Volume Profile 算式 (Vectorized Numpy Speedup)
def calculate_rolling_vp(df: pd.DataFrame, value_area_pct: float = 0.70, window: int = 120):
    """計算 Rolling Volume Profile。window 控制近期 K 線數量，避免被過舊資料拉偏 POC。"""
    if df.empty or len(df) < 5:
        return {"vah": 0, "poc": 0, "val": 0}
    # Fix2: 只取最近 window 根，提升 VP 近期結構精準度
    df = df.iloc[-window:] if len(df) > window else df

    price_min = df['low'].min()
    price_max = df['high'].max()
    if price_max == price_min:
        p = round_price(price_max)
        return {"vah": p, "poc": p, "val": p}

    # 改動 2：VP bins 動態化 —— 依價格區間動態計算解析度，避免 BTC 高價幣粒度太粗、低價幣粒度太細
    price_range = float(price_max) - float(price_min)
    tick = max(float(price_min) * 0.0003, 1e-8)  # 最小單位 = 0.03% 價格，避免除以零
    n_bins = max(30, min(100, int(price_range / tick)))
    bins = np.linspace(price_min, price_max, n_bins + 1)
    lows = df['low'].values
    highs = df['high'].values
    vols = df['volume'].values

    bin_lows = bins[:-1]
    bin_highs = bins[1:]

    overlap = (bin_lows <= highs[:, None]) & (bin_highs >= lows[:, None])
    overlap_counts = overlap.sum(axis=1)

    valid = overlap_counts > 0
    if not valid.any():
        p = round_price(price_max)
        return {"vah": p, "poc": p, "val": p}

    vol_per_bin = np.zeros_like(overlap, dtype=float)
    vol_per_bin[valid] = overlap[valid] * (vols[valid, None] / overlap_counts[valid, None])
    vol_profile = vol_per_bin.sum(axis=0)

    poc_idx = np.argmax(vol_profile)
    poc_price = (bins[poc_idx] + bins[poc_idx + 1]) / 2

    total_vol = vol_profile.sum()
    if total_vol <= 0:
        p = round_price(price_max)
        return {"vah": p, "poc": p, "val": p}

    target_vol = total_vol * value_area_pct
    current_vol = vol_profile[poc_idx]
    left_idx = poc_idx
    right_idx = poc_idx

    while current_vol < target_vol and (left_idx > 0 or right_idx < len(vol_profile) - 1):
        left_vol = vol_profile[left_idx - 1] if left_idx > 0 else 0
        right_vol = vol_profile[right_idx + 1] if right_idx < len(vol_profile) - 1 else 0

        if left_vol >= right_vol and left_idx > 0:
            left_idx -= 1
            current_vol += left_vol
        elif right_idx < len(vol_profile) - 1:
            right_idx += 1
            current_vol += right_vol
        else:
            break

    val_price = (bins[left_idx] + bins[left_idx + 1]) / 2
    vah_price = (bins[right_idx] + bins[right_idx + 1]) / 2

    return {
        "vah": round_price(vah_price),
        "poc": round_price(poc_price),
        "val": round_price(val_price)
    }

def calculate_adx_series(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """標準 ADX (Average Directional Index) 趨勢強度序列計算"""
    if df.empty or len(df) < period + 5:
        return pd.Series(20.0, index=df.index)
    
    high = df['high']
    low  = df['low']
    close = df['close']
    
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr  = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    
    plus_dm  = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    
    tr_smooth    = tr.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    plus_smooth  = pd.Series(plus_dm, index=df.index).ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    minus_smooth = pd.Series(minus_dm, index=df.index).ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    
    plus_di  = 100 * (plus_smooth / tr_smooth.replace(0, np.nan))
    minus_di = 100 * (minus_smooth / tr_smooth.replace(0, np.nan))
    
    di_sum = plus_di + minus_di
    dx = 100 * ((plus_di - minus_di).abs() / di_sum.replace(0, np.nan))
    adx = dx.ewm(alpha=1/period, min_periods=period, adjust=False).mean().fillna(20.0)
    return adx

def calculate_adx(df: pd.DataFrame, length: int = 14) -> float:
    """回傳最新一根 K 線的 ADX 數值"""
    if df.empty or len(df) < length + 5:
        return 20.0
    if 'adx' in df.columns and not pd.isna(df['adx'].iloc[-1]):
        return float(df['adx'].iloc[-1])
    adx_s = calculate_adx_series(df, period=length)
    val = adx_s.iloc[-1]
    return float(val) if not pd.isna(val) else 20.0

def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """簡易 RSI 計算 (Wilder Exponential Smoothing)"""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi

def detect_fvg_gaps(df: pd.DataFrame, max_gaps: int = 6):
    """
    SMC 價格失衡缺口 (Fair Value Gap - FVG) 檢測演算法：
    - Bullish FVG: Candle[i-2].high < Candle[i].low (Gap: [high[i-2], low[i]])
    - Bearish FVG: Candle[i-2].low > Candle[i].high (Gap: [high[i], low[i-2]])
    - 自動過濾已被全額填補 (Filled) 的舊缺口，僅傳回活性 (Active) 的近期 FVG 區間
    """
    if df.empty or len(df) < 5:
        return []

    fvg_list = []
    n = len(df)
    
    for i in range(2, n):
        t_curr = int(df['timestamp'].iloc[i]) if 'timestamp' in df.columns else (int(df['time'].iloc[i]) if 'time' in df.columns else int(df.index[i]))
        h_curr = float(df['high'].iloc[i])
        l_curr = float(df['low'].iloc[i])
        
        h_prev2 = float(df['high'].iloc[i-2])
        l_prev2 = float(df['low'].iloc[i-2])

        # 檢測 Bullish FVG
        if l_curr > h_prev2:
            gap_bottom = h_prev2
            gap_top = l_curr
            filled = False
            for k in range(i+1, n):
                if float(df['low'].iloc[k]) <= gap_bottom:
                    filled = True
                    break
            if not filled:
                fvg_list.append({
                    "type": "bullish",
                    "time": t_curr,
                    "bottom": round_price(gap_bottom),
                    "top": round_price(gap_top)
                })

        # 檢測 Bearish FVG
        elif h_curr < l_prev2:
            gap_bottom = h_curr
            gap_top = l_prev2
            filled = False
            for k in range(i+1, n):
                if float(df['high'].iloc[k]) >= gap_top:
                    filled = True
                    break
            if not filled:
                fvg_list.append({
                    "type": "bearish",
                    "time": t_curr,
                    "bottom": round_price(gap_bottom),
                    "top": round_price(gap_top)
                })

    return fvg_list[-max_gaps:]

def detect_rsi_divergence(df: pd.DataFrame, lookback: int = 35):
    """
    高質量 2-Bar 雙側嚴格 RSI Swing Pivot 波段背離偵測演算法：
    - 必須滿足左二右二 5 根 K 線波段樞紐點 (Pivot Low / Pivot High)。
    - 兩波段樞紐點之間必須相隔至少 4 根 K 線。
    - 嚴格條件：底背離須 RSI <= 45 且價格創新低，頂背離須 RSI >= 55 且價格創新高。
    """
    if df.empty or len(df) < 20:
        return {"type": "none", "score": 0, "detail": "數據不足"}

    closes = df['close'].values
    lows = df['low'].values
    highs = df['high'].values
    rsi = df['rsi'].values if 'rsi' in df.columns else calculate_rsi(df['close'], 14).values

    if np.all(np.isnan(rsi)):
        return {"type": "none", "score": 0, "detail": "RSI 計算中"}

    n = len(df)
    start_idx = max(2, n - lookback)
    swing_lows = []
    swing_highs = []

    for i in range(start_idx, n - 2):
        if np.isnan(rsi[i]):
            continue
        # 雙側 2-Bar 嚴格 Swing Pivot Low (i-2 >= i-1 >= i <= i+1 <= i+2)
        if lows[i] <= lows[i-1] and lows[i] <= lows[i-2] and lows[i] <= lows[i+1] and lows[i] <= lows[i+2]:
            swing_lows.append((i, lows[i], rsi[i]))
        # 雙側 2-Bar 嚴格 Swing Pivot High
        if highs[i] >= highs[i-1] and highs[i] >= highs[i-2] and highs[i] >= highs[i+1] and highs[i] >= highs[i+2]:
            swing_highs.append((i, highs[i], rsi[i]))

    # 1. 檢查 Swing Pivot 波段底背離
    if len(swing_lows) >= 2:
        last_low = swing_lows[-1]
        prev_low = swing_lows[-2]
        # 兩波谷間距至少 4 根 K 線，且最後波谷在近 18 根 K 線內，且 RSI 低於 45
        if (last_low[0] - prev_low[0]) >= 4 and (n - 1 - last_low[0]) <= 18 and last_low[2] <= 45:
            if last_low[1] < prev_low[1] * 0.9980 and last_low[2] > prev_low[2] + 2.0:
                return {
                    "type": "bullish",
                    "score": 22,
                    "detail": f"Swing 雙側底背離 (價低:{round(last_low[1],2)} < {round(prev_low[1],2)} | RSI:{round(last_low[2],1)} > {round(prev_low[2],1)})"
                }

    # 2. 檢查 Swing Pivot 波段頂背離
    if len(swing_highs) >= 2:
        last_high = swing_highs[-1]
        prev_high = swing_highs[-2]
        if (last_high[0] - prev_high[0]) >= 4 and (n - 1 - last_high[0]) <= 18 and last_high[2] >= 55:
            if last_high[1] > prev_high[1] * 1.0020 and last_high[2] < prev_high[2] - 2.0:
                return {
                    "type": "bearish",
                    "score": -22,
                    "detail": f"Swing 雙側頂背離 (價高:{round(last_high[1],2)} > {round(prev_high[1],2)} | RSI:{round(last_high[2],1)} < {round(prev_high[2],1)})"
                }

    return {"type": "none", "score": 0, "detail": "無波段背離訊號"}

def analyze_vp_interaction(df: pd.DataFrame, vp: dict, bars: int = 5, level_name: str = ""):
    if df.empty or len(df) < bars or vp.get("poc", 0) == 0:
        return {"signal": "none", "score": 0, "detail": "無足夠數據"}

    recent = df.tail(bars).copy()
    last = recent.iloc[-1]
    prev_last = recent.iloc[-2] if len(recent) >= 2 else last

    o = float(last['open'])
    h = float(last['high'])
    l = float(last['low'])
    c = float(last['close'])
    prev_c = float(prev_last['close'])

    vah = float(vp["vah"])
    poc = float(vp["poc"])
    val = float(vp["val"])

    # 動態 ATR 通道帶寬 (緊湊且適應波動)
    atr_series = calculate_atr(df, 14)
    curr_atr = float(atr_series.iloc[-1]) if not atr_series.empty and not pd.isna(atr_series.iloc[-1]) else (c * 0.01)
    tol = max(curr_atr * 0.35, c * 0.0015)

    body_top = max(o, c)
    body_bot = min(o, c)
    range_hl = max(h - l, 1e-9)
    upper_wick = h - body_top
    upper_wick_ratio = upper_wick / range_hl
    lower_wick = body_bot - l
    lower_wick_ratio = lower_wick / range_hl

    # 1. 假跌破誘空收復 (Bear Trap Invalidation) / 假突破誘多拉回 (Bull Trap)
    is_bear_trap_poc = (prev_c < poc - tol * 0.2) and (c >= poc + tol * 0.15)
    is_bull_trap_poc = (prev_c > poc + tol * 0.2) and (c <= poc - tol * 0.15)

    score = 0
    details = []
    prefix = f"{level_name} " if level_name else ""

    if is_bear_trap_poc:
        score += 22
        details.append(f"{prefix}POC假跌破誘空收復(+22)")
    elif is_bull_trap_poc:
        score -= 22
        details.append(f"{prefix}POC假突破誘多拉回(-22)")
    else:
        is_confirmed_breakdown_poc = (c < poc - tol * 0.3) and (prev_c < poc - tol * 0.15)
        is_confirmed_breakout_vah = (c > vah + tol * 0.3) and (prev_c > vah + tol * 0.15)

        def is_vah_rejection():
            spiked_vah = (h >= vah - tol * 0.25)
            pushed_down = (c <= vah)
            is_large_upper_wick = (upper_wick_ratio >= 0.30)
            close_in_bottom = ((c - l) / range_hl) <= 0.45
            return spiked_vah and pushed_down and is_large_upper_wick and close_in_bottom

        def is_val_support_hold():
            # 必須真實觸及或刺穿 VAL (Low <= VAL + tol*0.25) 且收盤價站穩 VAL 之上
            spiked_val = (l <= val + tol * 0.25)
            pushed_up = (c >= val)
            is_support_wick = (lower_wick_ratio >= 0.20) or (c > o and (c - o) >= (h - l) * 0.45)
            return spiked_val and pushed_up and is_support_wick

        def is_poc_rejection():
            spiked_poc = (h >= poc - tol * 0.25)
            pushed_down = (c <= poc)
            return spiked_poc and pushed_down and (upper_wick_ratio >= 0.30) and (((c - l) / range_hl) <= 0.45)

        def is_poc_support_hold():
            spiked_poc = (l <= poc + tol * 0.25)
            pushed_up = (c >= poc)
            is_support_wick = (lower_wick_ratio >= 0.18) or (c > o and (c - o) >= (h - l) * 0.40)
            return spiked_poc and pushed_up and is_support_wick

        has_support = False
        if is_val_support_hold():
            score += 22
            details.append(f"{prefix}VAL回踩實體陽K強勢彈升(+22)")
            has_support = True
        elif is_poc_support_hold():
            score += 22
            details.append(f"{prefix}POC回踩強烈支撐彈升(+22)")
            has_support = True

        if is_poc_rejection():
            score -= 22
            details.append(f"{prefix}POC上影線拒絕(-22)")
        elif is_vah_rejection():
            score -= 22
            details.append(f"{prefix}VAH上影線拒絕壓回(-22)")

        if not has_support:
            # 🎯 互斥階層關卡判讀：跌破 VAL 涵蓋 POC，禁止重複雙重扣分
            is_breakdown_val = (c < val - tol * 0.25) and (prev_c < val - tol * 0.10)
            is_breakout_vah  = (c > vah + tol * 0.25) and (prev_c > vah + tol * 0.10)

            if is_breakdown_val:
                score -= 18
                details.append(f"{prefix}雙K跌破VAL(-18)")
            elif is_breakout_vah:
                score += 18
                details.append(f"{prefix}雙K突破VAH(+18)")
            elif is_confirmed_breakdown_poc:
                score -= 12
                details.append(f"{prefix}雙K跌破POC(-12)")

    score = max(-25, min(25, score))
    signal = "bullish" if score > 0 else ("bearish" if score < 0 else "none")
    detail = " | ".join(details) if details else "無顯著VP互動"
    return {"signal": signal, "score": score, "detail": detail}

def calculate_ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()

def _rolling_vp_levels(df_slice: pd.DataFrame):
    if df_slice.empty or len(df_slice) < 8:
        return None
    try:
        return calculate_rolling_vp(df_slice)
    except Exception:
        return None

def analyze_ema_trend(df: pd.DataFrame, tf_name: str = ""):
    if df.empty or len(df) < 55:
        return {
            "status": "數據不足",
            "score": 0,
            "ema20": 0,
            "ema50": 0,
            "relation": "unknown",
            "detail": f"{tf_name} 數據不足"
        }

    close = df['close']
    if 'ema20' in df.columns and 'ema50' in df.columns:
        ema20 = df['ema20']
        ema50 = df['ema50']
    else:
        ema20 = calculate_ema(close, 20)
        ema50 = calculate_ema(close, 50)

    ema200 = calculate_ema(close, min(200, len(close)-1))

    curr_ema20 = float(ema20.iloc[-1])
    curr_ema50 = float(ema50.iloc[-1])
    curr_ema200 = float(ema200.iloc[-1])

    prev_ema20 = float(ema20.iloc[-2])
    prev_ema50 = float(ema50.iloc[-2])
    prev5_ema20 = float(ema20.iloc[-6]) if len(ema20) >= 6 else curr_ema20

    last_close = float(close.iloc[-1])
    slope_pct = ((curr_ema20 - prev5_ema20) / prev5_ema20) * 100

    is_bull_align = curr_ema20 > curr_ema50
    is_bear_align = curr_ema20 < curr_ema50

    golden_cross = (prev_ema20 <= prev_ema50) and (curr_ema20 > curr_ema50)
    death_cross = (prev_ema20 >= prev_ema50) and (curr_ema20 < curr_ema50)

    price_above_ema200 = last_close > curr_ema200

    score = 0
    status = ""
    relation = ""

    if golden_cross and price_above_ema200:
        status = "牛市金叉強攻"
        relation = "golden_cross"
        score = 20
    elif golden_cross and not price_above_ema200:
        status = "熊市反彈金叉 (防守假多)"
        relation = "bear_bounce_cross"
        score = -5
    elif death_cross and not price_above_ema200:
        status = "大熊市死叉崩跌"
        relation = "death_cross"
        score = -20
    elif death_cross and price_above_ema200:
        status = "牛市回檔死叉"
        relation = "bull_pullback_cross"
        score = 5
    elif is_bull_align and price_above_ema200 and slope_pct > 0.08:
        status = "強勢多頭 (價在200線上方+斜率向上)"
        relation = "bull_align"
        score = 18
    elif is_bull_align and not price_above_ema200:
        status = "熊市低位震盪 (200線下方-假多)"
        relation = "bear_range"
        score = 0
    elif is_bear_align and not price_above_ema200 and slope_pct < -0.08:
        status = "強勢空頭 (價在200線下方+斜率向下)"
        relation = "bear_align"
        score = -18
    elif is_bear_align and price_above_ema200:
        status = "牛市高位回落 (200線上高位洗盤)"
        relation = "bull_range"
        score = 0
    else:
        status = "均線平走 (盤整震盪)"
        relation = "neutral"
        score = 0

    return {
        "status": status,
        "score": score,
        "ema20": round_price(curr_ema20),
        "ema50": round_price(curr_ema50),
        "ema200": round_price(curr_ema200),
        "relation": relation,
        "detail": f"{tf_name} EMA20:{round_price(curr_ema20)} / EMA50:{round_price(curr_ema50)}"
    }

# 🧠 統一核心決策引擎 (Symmetric Decision Engine with Market Regime Switching)
def evaluate_trading_state(df_candles: pd.DataFrame, df_4h: pd.DataFrame = None, df_daily: pd.DataFrame = None, cg_data: dict = None, long_th: int = 72, short_th: int = 28) -> dict:
    """
    多空完全對稱 AI 決策引擎：
    前置市場狀態分流 (Regime Switching)：
    - 趨勢態 (ADX >= 22 或 EMA 離差率 > 1.2%)：EMA 順勢 (35%) + VP 突破 (35%) + Coinglass (20%) + 月相 (10%)，完全屏蔽逆勢背離扣分！
    - 震盪態 (ADX < 22)：VP 邊界拒絕 (35%) + RSI 背離 (35%) + Coinglass (20%) + 月相 (10%)，完全屏蔽 EMA 逆勢扣分！
    """
    if df_candles.empty or len(df_candles) < 20:
        return {
            "total_score": 50,
            "mode": "NEUTRAL",
            "bias_score": 0,
            "structure_score": 0,
            "entry_score": 0,
            "details": ["數據不足"],
            "action": "HOLD"
        }

    adx_val = calculate_adx(df_candles, length=14)

    vp_data = calculate_rolling_vp(df_candles)
    rsi_div_current = detect_rsi_divergence(df_candles, lookback=18)
    
    rsi_div_4h = detect_rsi_divergence(df_4h, lookback=25) if df_4h is not None and not df_4h.empty else {"type": "none", "score": 0}
    rsi_div_daily = detect_rsi_divergence(df_daily, lookback=35) if df_daily is not None and not df_daily.empty else {"type": "none", "score": 0}

    ema_current = analyze_ema_trend(df_candles, "當前")
    ema_4h = analyze_ema_trend(df_4h, "4H") if df_4h is not None and not df_4h.empty else {"status": "中性", "score": 0}
    ema_daily = analyze_ema_trend(df_daily, "日線") if df_daily is not None and not df_daily.empty else {"status": "中性", "score": 0}

    vp_interact = analyze_vp_interaction(df_candles, vp_data, bars=5)

    has_bull_div = (rsi_div_current.get("type") == "bullish") or (rsi_div_4h.get("type") == "bullish")
    has_bear_div = (rsi_div_current.get("type") == "bearish") or (rsi_div_4h.get("type") == "bearish")
    
    c_last = float(df_candles['close'].iloc[-1])
    o_last = float(df_candles['open'].iloc[-1])
    v_last = float(df_candles['volume'].iloc[-1]) if 'volume' in df_candles.columns else 0.0
    
    is_engulfing_bull = False
    is_engulfing_bear = False
    if len(df_candles) >= 2:
        c_prev1 = float(df_candles['close'].iloc[-2])
        o_prev1 = float(df_candles['open'].iloc[-2])
        v_prev1 = float(df_candles['volume'].iloc[-2]) if 'volume' in df_candles.columns else 1.0
        
        is_bull_bar = c_last > o_last
        is_engulfing_bull = is_bull_bar and (c_last >= o_prev1) and (o_last <= c_prev1 + abs(o_prev1 - c_prev1) * 0.25) and (v_last >= v_prev1 * 1.5)
        
        is_bear_bar = c_last < o_last
        is_engulfing_bear = is_bear_bar and (c_last <= o_prev1) and (o_last >= c_prev1 - abs(c_prev1 - o_prev1) * 0.25) and (v_last >= v_prev1 * 1.5)

    ema20_cur = ema_current.get("ema20", c_last)
    ema50_cur = ema_current.get("ema50", c_last)
    ema_spread_pct = abs(c_last - ema50_cur) / max(1.0, ema50_cur)

    near_val = abs(c_last - vp_data.get("val", 0)) < (c_last * 0.015) if vp_data.get("val", 0) > 0 else False
    near_poc = abs(c_last - vp_data.get("poc", 0)) < (c_last * 0.015) if vp_data.get("poc", 0) > 0 else False
    
    is_gold_bull_reversal = is_engulfing_bull and (c_last >= ema20_cur or near_val or near_poc)
    is_gold_bear_reversal = is_engulfing_bear and (c_last <= ema20_cur or near_val or near_poc)

    _vol_baseline = df_candles['volume'].iloc[-20:-3].mean() if len(df_candles) >= 20 and 'volume' in df_candles.columns else 0.0
    _vol_recent   = df_candles['volume'].iloc[-3:].mean() if len(df_candles) >= 3 and 'volume' in df_candles.columns else 0.0
    _is_vol_confirmed = (_vol_recent > _vol_baseline * 1.3) if (_vol_baseline > 0) else True

    is_bull_reversal = (has_bull_div and vp_interact.get("score", 0) >= 12 and _is_vol_confirmed) or is_gold_bull_reversal
    is_bear_reversal = (has_bear_div and vp_interact.get("score", 0) <= -12 and _is_vol_confirmed) or is_gold_bear_reversal

    # 🎯 核心一：前置市場狀態分流 (Regime Switching)
    is_trend_regime = (adx_val >= 22.0) or (ema_spread_pct > 0.012)

    if is_trend_regime:
        # 🔥 趨勢態 (Trend Mode)：EMA 順勢 (25%) + Coinglass 矩陣 (25%) + VP 突破 (20%) + RSI Bonus (20%) + 月相 (10%)
        # 1D 日線大方向占 50% 主導權重，4H 占 30%，1H 僅占 20%
        ema_raw = ema_daily.get("score", 0) * 0.50 + ema_4h.get("score", 0) * 0.30 + ema_current.get("score", 0) * 0.20
        if is_bull_reversal and ema_raw < 0:
            ema_raw *= 0.5
        elif is_bear_reversal and ema_raw > 0:
            ema_raw *= 0.5
        ema_pts = (ema_raw / 20.0) * 12.5

        vp_raw = vp_interact.get("score", 0) * 1.0
        vp_pts = (vp_raw / 20.0) * 10.0
        if is_gold_bull_reversal: vp_pts += 8.0
        elif is_gold_bear_reversal: vp_pts -= 8.0

        # 趨勢中背離僅在與趨勢同向時加分，逆向背離不扣分
        rsi_pts = 0.0
        if (ema_raw > 0 and rsi_div_current.get("type") == "bullish") or (ema_raw < 0 and rsi_div_current.get("type") == "bearish"):
            rsi_pts = 10.0 * (1.0 if ema_raw > 0 else -1.0)
    else:
        # 🌊 箱體震盪態 (Range Mode)：Coinglass 矩陣 (25%) + RSI 背離 (20%) + VP 邊界拒絕 (20%) + EMA 輔助 (25%) + 月相 (10%)
        # 1D 日線大方向占 50% 主導權重
        vp_raw = vp_interact.get("score", 0) * 1.0
        vp_pts = (vp_raw / 20.0) * 10.0
        if is_gold_bull_reversal: vp_pts += 8.0
        elif is_gold_bear_reversal: vp_pts -= 8.0

        rsi_raw = rsi_div_daily.get("score", 0) * 0.50 + rsi_div_4h.get("score", 0) * 0.30 + rsi_div_current.get("score", 0) * 0.20
        rsi_pts = (rsi_raw / 20.0) * 10.0

        ema_raw = ema_daily.get("score", 0) * 0.50 + ema_4h.get("score", 0) * 0.30 + ema_current.get("score", 0) * 0.20
        ema_pts = (ema_raw / 20.0) * 12.5

    # 4. Coinglass 衍生品矩陣 (佔 25% 權重，最大貢獻 ±12.5 分)
    if cg_data:
        matrix_s = cg_data.get("matrix_score", 0)
        fr_s = cg_data.get("fr_score", 0)
        oi_s = cg_data.get("oi_score", 0)
        cvd_s = cg_data.get("cvd_score", 0)
        raw_cg = matrix_s * 0.40 + fr_s * 0.25 + oi_s * 0.20 + cvd_s * 0.15
        cg_pts = (raw_cg / 25.0) * 12.5
    else:
        cg_pts = 0.0
        ema_pts *= 1.33
        vp_pts *= 1.33
        rsi_pts *= 1.33

    # 5. 月相情緒微調 (使用當前 K 線時間戳避免回測前視偏差)
    bar_ts = None
    if 'timestamp' in df_candles.columns and not pd.isna(df_candles['timestamp'].iloc[-1]):
        bar_ts = float(df_candles['timestamp'].iloc[-1])
    elif 'time' in df_candles.columns and not pd.isna(df_candles['time'].iloc[-1]):
        bar_ts = float(df_candles['time'].iloc[-1])
    lunar_data = calculate_lunar_phase(ts=bar_ts, df=df_candles)
    lunar_score = lunar_data.get("lunar_score", 0)
    lunar_pts = (lunar_score / 7.0) * 5.0
    lunar_data["lunar_pts"] = round(lunar_pts, 1)

    # 🎯 核心二：多空對稱軟性衰減系統 (Symmetric Soft Dampening - 向中性 50 收斂，絕不單向偏向空頭)
    raw_offset = ema_pts + rsi_pts + vp_pts + cg_pts + lunar_pts
    damp_mult = 1.0
    if adx_val < 14.0:
        damp_mult *= 0.70  # 極度死寂盤整：多空信心對稱衰減 30%
    if not _is_vol_confirmed:
        damp_mult *= 0.80  # 成交量萎縮：多空信心對稱衰減 20%

    net_offset = raw_offset * damp_mult
    total_score = int(round(50.0 + net_offset))
    total_score = max(0, min(100, total_score))

    mode = "TREND"
    action = "HOLD"
    if is_bull_reversal:
        mode = "REVERSAL_LONG (VAL回踩/底背離轉折)"
    elif is_bear_reversal:
        mode = "REVERSAL_SHORT (VAH拒絕/頂背離轉折)"

    # 🔥 嚴格收緊多空對稱門檻 (Trend 與 Reversal 均可由呼叫端調整，預設 68 / 32)
    long_threshold = long_th
    short_threshold = short_th

    if total_score >= long_threshold:
        action = "BUY_LONG"
    elif total_score <= short_threshold:
        action = "SELL_SHORT"

    # 🎯 REVERSAL_LONG 品質分層過濾：實測 3 年 5 幣種顯示，由 VAL/POC 回踩觸發的底部反轉多單，
    # 68~72 分區間系統性虧損 (188筆 合計 -30R)，74 分以上才是真正的獲利甜蜜點 (21筆 合計 +7R)，
    # 故這類訊號額外收緊到 74 分才放行，其餘 REVERSAL_LONG 觸發方式 (VAH突破/誘空收復) 不受影響
    is_support_hold_reversal = is_bull_reversal and ("回踩" in vp_interact.get("detail", ""))
    if action == "BUY_LONG" and is_support_hold_reversal and total_score < 74:
        action = "HOLD"
        mode = "REVERSAL_QUALITY_GUARD (VAL/POC回踩訊號強度不足)"

    # 額外條件：當前 EMA 空頭排列時反轉多單需要更高確認度 (>=75分)，否則假底部機率高
    _cur_ema_bear = ema_current.get("score", 0) < -5
    if action == "BUY_LONG" and is_bull_reversal and _cur_ema_bear and total_score < 75:
        action = "HOLD"
        mode = "REVERSAL_QUALITY_GUARD (EMA空頭排列中反轉多單需>=75分)"

    # 🎯 REVERSAL_SHORT 品質守衛：避免在多頭趨勢中反手做空被軋爆
    # 反轉空單必須同時滿足：(1) VP 明確拒絕訊號 (上影線/VAH) (2) 日線未強勢多頭排列
    is_rejection_reversal = is_bear_reversal and ("拒絕" in vp_interact.get("detail", "") or "上影" in vp_interact.get("detail", ""))
    daily_not_strongly_bull = ema_daily.get("score", 0) < 15
    if action == "SELL_SHORT" and is_bear_reversal and not (is_rejection_reversal and daily_not_strongly_bull):
        action = "HOLD"
        mode = "REVERSAL_QUALITY_GUARD (反轉空單大週期方向不一致)"

    # 🛡️ 1. 多空對稱 HTF 大週期過濾器 (Symmetric HTF Filter: 雙大週期共振攔截)
    is_4h_bear = (ema_4h.get("score", 0) < 0) and (ema_daily.get("score", 0) < 0)
    is_4h_bull = (ema_4h.get("score", 0) > 0) and (ema_daily.get("score", 0) > 0)

    if is_4h_bear and action == "BUY_LONG" and not is_bull_reversal:
        action = "HOLD"
        mode = "HTF_FILTERED (4H空頭攔截無轉折做多)"
        total_score = min(61, total_score)

    # Fix3: Trend Short 需要 4H + Daily 雙空頭排列才允許，避免在牛市中反手做空被軋
    is_either_4h_bull = (ema_4h.get("score", 0) > 0) or (ema_daily.get("score", 0) > 0)
    if is_either_4h_bull and action == "SELL_SHORT" and not is_bear_reversal:
        action = "HOLD"
        mode = "HTF_FILTERED (4H/日線多頭攔截Trend做空)"
        total_score = max(39, total_score)

    # 🛡️ 2. 多空對稱 EMA20 均線對齊防護 (EMA Alignment Guard)
    c_val = float(df_candles['close'].iloc[-1])
    ema20_val = ema_current.get("ema20", c_val)

    if action == "BUY_LONG" and not is_bull_reversal and c_val < ema20_val:
        action = "HOLD"
        mode = "EMA_ALIGN_GUARD (價格低於EMA20壓制防護)"
        total_score = min(61, total_score)

    # Fix6: REVERSAL_LONG 額外拒絕條件 —— 4H+日線雙空頭時，辭势反轉做多勝率臥低，一律封營
    if action == "BUY_LONG" and is_bull_reversal:
        _rev_4h_bear = ema_4h.get("score", 0) < 0
        _rev_day_bear = ema_daily.get("score", 0) < 0
        if (_rev_4h_bear or _rev_day_bear) and total_score < 80:
            action = "HOLD"
            mode = "HTF_MACRO_GUARD (大週期4H/日線空頭壓制，多單需>=80分)"
            total_score = min(61, total_score)

    if action == "SELL_SHORT" and not is_bear_reversal and c_val > ema20_val:
        action = "HOLD"
        mode = "EMA_ALIGN_GUARD (價格高於EMA20支撐防護)"
        total_score = max(39, total_score)

    # 🛡️ 3. 多空對稱 RSI 超買/超賣反向開倉禁令 (Symmetric RSI Guard)
    if 'rsi' not in df_candles.columns or df_candles['rsi'].empty:
        rsi_series = calculate_rsi(df_candles['close'], 14)
        rsi_val = float(rsi_series.iloc[-1]) if not rsi_series.empty and not pd.isna(rsi_series.iloc[-1]) else 50.0
    else:
        rsi_val = float(df_candles['rsi'].iloc[-1]) if not pd.isna(df_candles['rsi'].iloc[-1]) else 50.0

    adx_val = float(calculate_adx(df_candles, 14))

    # 🛑 避免空在底部：當價格已重新站回/高於 Volume Profile VAL 支撐位時，嚴禁發出追空訊號
    val_price = float(vp_data.get("val", 0.0))
    if action == "SELL_SHORT" and val_price > 0 and c_val >= val_price:
        action = "HOLD"
        mode = "VAL_RECLAIM_GUARD (價格站回VAL支撐之上嚴禁做空)"
        total_score = max(39, total_score)

    # 🛑 避免空在反彈起點：當 RSI <= 30.0 (極端超賣) 時嚴禁發出追空訊號
    if action == "SELL_SHORT" and rsi_val <= 30.0:
        action = "HOLD"
        mode = "RSI_OVERSOLD_GUARD (RSI超賣區域嚴禁追空)"
        total_score = max(39, total_score)
    elif action == "BUY_LONG" and rsi_val >= 70.0:
        action = "HOLD"
        mode = "RSI_OVERBOUGHT_GUARD (RSI超買區域嚴禁追高)"
        total_score = min(61, total_score)

    # 🛑 避免空在過度下殺偏離地板：當價格偏離 EMA20 超過 2.2 倍 ATR 時嚴禁追空
    atr_val = calculate_atr(df_candles, 14).iloc[-1] if len(df_candles) >= 14 else (c_val * 0.015)
    if action == "SELL_SHORT" and (ema20_val - c_val) > (2.2 * atr_val):
        action = "HOLD"
        mode = "OVEREXTENDED_DROP_GUARD (暴跌過度偏離均線嚴禁追空)"
        total_score = max(39, total_score)
    # 🛑 避免空在爆量陽包陰/強烈反彈起點 (最近 4 棒內有陽包陰或爆量反彈 嚴禁追空)
    if action == "SELL_SHORT":
        has_recent_bull_surge = False
        lookback = min(4, len(df_candles))
        for idx in range(1, lookback + 1):
            c_c = float(df_candles['close'].iloc[-idx])
            o_c = float(df_candles['open'].iloc[-idx])
            v_c = float(df_candles['volume'].iloc[-idx]) if 'volume' in df_candles.columns else 0.0
            if idx + 1 <= len(df_candles):
                c_p = float(df_candles['close'].iloc[-(idx+1)])
                o_p = float(df_candles['open'].iloc[-(idx+1)])
                v_p = float(df_candles['volume'].iloc[-(idx+1)]) if 'volume' in df_candles.columns else 1.0
                is_b = c_c > o_c
                is_eng = is_b and (c_c >= o_p) and (o_c <= c_p + abs(o_p - c_p) * 0.25)
                is_v_s = is_b and (v_c >= v_p * 1.8) and (v_c > 0)
                if is_eng or is_v_s:
                    has_recent_bull_surge = True
                    break
        if has_recent_bull_surge:
            action = "HOLD"
            mode = "BULLISH_ENGULFING_GUARD (近期爆量強彈陽包陰嚴禁追空)"
            total_score = max(39, total_score)

    elif action == "BUY_LONG":
        has_recent_bear_surge = False
        lookback = min(4, len(df_candles))
        for idx in range(1, lookback + 1):
            c_c = float(df_candles['close'].iloc[-idx])
            o_c = float(df_candles['open'].iloc[-idx])
            v_c = float(df_candles['volume'].iloc[-idx]) if 'volume' in df_candles.columns else 0.0
            if idx + 1 <= len(df_candles):
                c_p = float(df_candles['close'].iloc[-(idx+1)])
                o_p = float(df_candles['open'].iloc[-(idx+1)])
                v_p = float(df_candles['volume'].iloc[-(idx+1)]) if 'volume' in df_candles.columns else 1.0
                is_be = c_c < o_c
                is_eng_b = is_be and (c_c <= o_p) and (o_c >= c_p - abs(c_p - o_p) * 0.25)
                is_v_s_b = is_be and (v_c >= v_p * 1.8) and (v_c > 0)
                if is_eng_b or is_v_s_b:
                    has_recent_bear_surge = True
                    break
        if has_recent_bear_surge:
            action = "HOLD"
            mode = "BEARISH_ENGULFING_GUARD (近期爆量拉回陰包陽嚴禁追高)"
    # 🛑 4. RSI 背離方向衝突禁令 (僅在震盪態生效，趨勢態依 Regime Switching 屏蔽逆勢背離攔截)
    if not is_trend_regime:
        has_cur_bear_div = rsi_div_current.get("type") == "bearish"
        has_4h_bear_div  = rsi_div_4h.get("type") == "bearish"
        has_cur_bull_div = rsi_div_current.get("type") == "bullish"
        has_4h_bull_div  = rsi_div_4h.get("type") == "bullish"

        if action == "BUY_LONG" and (has_cur_bear_div or has_4h_bear_div):
            action = "HOLD"
            mode = "RSI_BEAR_DIV_GUARD (震盪態頂背離風險攔截做多)"
            total_score = min(61, total_score)
        elif action == "SELL_SHORT" and (has_cur_bull_div or has_4h_bull_div):
            action = "HOLD"
            mode = "RSI_BULL_DIV_GUARD (震盪態底背離風險攔截做空)"
            total_score = max(39, total_score)

    details = []
    if rsi_div_current.get("type") != "none":
        # 只有方向對齊才顯示在進場原因中，避免做多時印出頂背離的衝突字樣
        div_t = rsi_div_current.get("type")
        if (action == "BUY_LONG" and div_t == "bullish") or (action == "SELL_SHORT" and div_t == "bearish"):
            details.append(f"RSI:{rsi_div_current.get('detail')}")
    if vp_interact.get("score") != 0:
        details.append(f"VP:{vp_interact.get('detail')}")
    if ema_current.get("status"):
        details.append(f"EMA:{ema_current.get('status')}")

    bias_score = int(ema_daily.get("score", 0) * 1.2 + rsi_div_daily.get("score", 0) * 1.0)
    structure_score = int(ema_4h.get("score", 0) * 0.9 + rsi_div_4h.get("score", 0) * 1.3)
    entry_score = int(rsi_div_current.get("score", 0) * 1.1 + vp_interact.get("score", 0) * 0.85)

    return {
        "total_score": total_score,
        "mode": mode,
        "action": action,
        "raw": round(net_offset, 1),
        "bias_score": bias_score,
        "structure_score": structure_score,
        "entry_score": entry_score,
        "details": details,
        "lunar": lunar_data,   # 🌙 月相資料，供前端卡片顯示
        "score_breakdown": {
            "ema_pts": round(ema_pts, 1),
            "vp_pts": round(vp_pts, 1),
            "rsi_pts": round(rsi_pts, 1),
            "cg_pts": round(cg_pts, 1),
            "lunar_pts": round(lunar_pts, 1),
            "damp_mult": round(damp_mult, 2),
            "regime": "TREND" if is_trend_regime else "RANGE",
            "adx": round(adx_val, 1),
        },
    }

def generate_historical_signals(df: pd.DataFrame, long_th: int = 68, short_th: int = 32, interval: str = "60", df_4h: pd.DataFrame = None, df_daily: pd.DataFrame = None, cg_data: dict = None):
    """
    全系統唯一真實訊號生成與模擬引擎 (Single Source of Truth Signal Engine)
    - 供圖表 (Chart) 與 90 天回測報告 (/api/backtest) 共同呼叫，確保點位 100% 點對點完全吻合。
    """
    if df.empty or len(df) < 55:
        return []

    # 🚀 預先計算 Indicator 避免迴圈內重複 Series 運算
    df = df.copy()
    if 'rsi' not in df.columns:
        df['rsi'] = calculate_rsi(df['close'], 14)
    if 'ema20' not in df.columns:
        df['ema20'] = calculate_ema(df['close'], 20)
    if 'ema50' not in df.columns:
        df['ema50'] = calculate_ema(df['close'], 50)
    if 'atr' not in df.columns:
        df['atr'] = calculate_atr(df, 14)
    if 'adx' not in df.columns:
        df['adx'] = calculate_adx_series(df, 14)

    if df_4h is not None and not df_4h.empty:
        df_4h = df_4h.copy()
        if 'rsi' not in df_4h.columns:
            df_4h['rsi'] = calculate_rsi(df_4h['close'], 14)
        if 'ema20' not in df_4h.columns:
            df_4h['ema20'] = calculate_ema(df_4h['close'], 20)
        if 'ema50' not in df_4h.columns:
            df_4h['ema50'] = calculate_ema(df_4h['close'], 50)

    if df_daily is not None and not df_daily.empty:
        df_daily = df_daily.copy()
        if 'rsi' not in df_daily.columns:
            df_daily['rsi'] = calculate_rsi(df_daily['close'], 14)
        if 'ema20' not in df_daily.columns:
            df_daily['ema20'] = calculate_ema(df_daily['close'], 20)
        if 'ema50' not in df_daily.columns:
            df_daily['ema50'] = calculate_ema(df_daily['close'], 50)

    signals = []
    last_signal_idx = -999
    last_signal_type = None
    last_signal_price = 0.0
    last_tp2_exit_idx = -999

    times_4h = df_4h['timestamp'].values if (df_4h is not None and not df_4h.empty and 'timestamp' in df_4h.columns) else np.array([])
    times_daily = df_daily['timestamp'].values if (df_daily is not None and not df_daily.empty and 'timestamp' in df_daily.columns) else np.array([])

    FEE_FRICTION_R = 0.10  # 單趟來回 Taker 手續費 (0.05%x2) + 滑價折算

    for i in range(50, len(df)):
        t = int(df['timestamp'].iloc[i]) if 'timestamp' in df.columns else int(df.index[i])
        c = float(df['close'].iloc[i])

        # 依「當前 K 線 i」的歷史 ADX 動態決定冷卻間隔 (無前視偏差)
        _adx_now = float(df['adx'].iloc[i]) if not pd.isna(df['adx'].iloc[i]) else 20.0
        if _adx_now >= 35:
            min_gap = 10   # 強趨勢：允許更頻繁加碼補倉
        elif _adx_now >= 25:
            min_gap = 18   # 正常趨勢：標準間隔
        else:
            min_gap = 30   # 弱趨勢/盤整：嚴格冷卻，過濾雜訊
        if interval not in ("15", "60"):
            min_gap = max(min_gap, 8)

        if i - last_signal_idx < min_gap:
            continue

        df_slice = df.iloc[max(0, i-80):i+1]

        # 🛡️ 用 side='left' 排除「開盤時間剛好等於當前 1H K 線」的高週期 K 線，
        # 避免用到它尚未收盤、回測資料裡卻已是完整未來數值的 OHLC (前視偏差)
        if len(times_4h) > 0:
            idx_4h = int(np.searchsorted(times_4h, t, side='left'))
            df_4h_slice = df_4h.iloc[max(0, idx_4h-80):idx_4h] if idx_4h > 0 else None
        else:
            df_4h_slice = None

        if len(times_daily) > 0:
            idx_d = int(np.searchsorted(times_daily, t, side='left'))
            df_daily_slice = df_daily.iloc[max(0, idx_d-80):idx_d] if idx_d > 0 else None
        else:
            df_daily_slice = None

        cg_historical = cg_data if (i == len(df) - 1) else None
        state = evaluate_trading_state(df_slice, df_4h_slice, df_daily_slice, cg_data=cg_historical, long_th=long_th, short_th=short_th)
        score = state["total_score"]
        action = state["action"]

        if action == "HOLD":
            continue

        can_trigger = True
        curr_open = float(df['open'].iloc[i])
        atr_series = calculate_atr(df_slice, 14)
        curr_atr = float(atr_series.iloc[-1]) if not atr_series.empty and not pd.isna(atr_series.iloc[-1]) else (c * 0.012)

        # 🎯 3. 順勢加碼/續打與 TP2 結算後冷卻過濾
        if last_signal_price > 0:
            if action == "BUY_LONG" and last_signal_type == "long" and c < last_signal_price + curr_atr * 0.8:
                can_trigger = False
            if action == "SELL_SHORT" and last_signal_type == "short" and c > last_signal_price - curr_atr * 0.8:
                can_trigger = False

        if can_trigger:
            entry_price = float(df['open'].iloc[i+1]) if (i + 1 < len(df)) else c

            # 🎯 4. 貼結構動態 ATR 止損 + 正盈虧比設計 (R/R >= 1.1:1)
            if action == "BUY_LONG":
                # 🛑 防追多過濾：若上一筆多單剛好觸及 TP2 滿額止盈，15 小時內嚴禁在頂部盤整區重複開多
                if last_signal_type == "long" and (i - last_tp2_exit_idx) < 15:
                    continue

                # =============================================================
                # 🎯 VP 結構鍛定出場法 (VP Structure-Anchored Exit)
                # 當 POC 在 VA 底部 (<=35%) 且 R/R >= 1.5，用 VAH 為真實壓力位止盈，提升期望値
                # =============================================================
                _vp_loc = calculate_rolling_vp(df_slice, window=120)
                _vah = _vp_loc.get('vah', 0)
                _poc = _vp_loc.get('poc', 0)
                _val = _vp_loc.get('val', 0)
                _va_width = _vah - _val

                _use_vp_structure = False
                if _vah > 0 and _val > 0 and _poc > 0 and _va_width > 0:
                    _poc_rel = (_poc - _val) / _va_width
                    _vp_tp2  = _vah
                    _vp_tp1  = round_price((_poc + _vah) / 2)
                    _vp_sl   = round_price(_val - curr_atr * 0.25)

                    # 核心條件:
                    # 1. POC 在 VA 底部 40% (代表買方核心在低位，往上空間大)
                    # 2. 進場價接近 POC (entry <= POC + 1.5*ATR，避免進場已在 VAH 附近)
                    # 3. 進場在 VA 內部
                    _near_poc = entry_price <= (_poc + curr_atr * 1.5)
                    _in_va    = _val < entry_price < _vah
                    if _poc_rel <= 0.40 and _near_poc and _in_va:
                        _vp_sl_dist = entry_price - _vp_sl
                        _vp_rr = (_vp_tp2 - entry_price) / _vp_sl_dist if _vp_sl_dist > 0 else 0
                        if _vp_rr >= 0.8:  # 最低 R/R 防護
                            sl_price  = _vp_sl
                            tp1_price = _vp_tp1
                            tp2_price = round_price(_vp_tp2)
                            sl_dist   = entry_price - sl_price
                            tp2_mult  = _vp_rr
                            _use_vp_structure = True

                if not _use_vp_structure:
                    # 🎯 顛覆盈虧比構造：大幅拉開 TP1 (1.50R) 與 TP2 (2.60~3.20R)，實現強勁正期望值 (EV > 0)
                    sl_dist = max(entry_price * 0.012, min(entry_price * 0.025, 1.25 * curr_atr))
                    sl_price = round_price(entry_price - sl_dist)
                    tp1_price = round_price(entry_price + sl_dist * 1.50)
                    _4h_bull_score = state.get("structure_score", 0)
                    _day_bull_score = state.get("bias_score", 0)
                    _triple_bull = (_4h_bull_score > 5) and (_day_bull_score > 5)
                    tp2_mult = 3.20 if _triple_bull else 2.60
                    tp2_price = round_price(entry_price + sl_dist * tp2_mult)

                tp1_r = (tp1_price - entry_price) / sl_dist if sl_dist > 0 else 1.50
                tp2_r = (tp2_price - entry_price) / sl_dist if sl_dist > 0 else tp2_mult

                sl_pct  = round(((entry_price - sl_price) / entry_price) * 100, 2)
                tp1_pct = round(((tp1_price - entry_price) / entry_price) * 100, 2)
                tp2_pct = round(((tp2_price - entry_price) / entry_price) * 100, 2)

                sig_obj = {
                    "df_index": i,
                    "index": i,
                    "time": t,
                    "type": "long",
                    "price": round_price(entry_price),
                    "sl": sl_price,
                    "tp": tp2_price,
                    "tp1": tp1_price,
                    "tp2": tp2_price,
                    "sl_pct": sl_pct,
                    "tp1_pct": tp1_pct,
                    "tp2_pct": tp2_pct,
                    "score": score,
                    "text": f"L{score}",
                    "mode": state["mode"],
                    "reason": "+".join(state["details"]),
                    "vp_mode": "VP結構錨定" if _use_vp_structure else "ATR倍數",
                    "vp_rr": round(tp2_r, 2),
                }

                # 即時模擬平倉與 TP2 結算判定
                hit_tp1 = False
                exit_found = False
                # TP1 後止損上移至進場價 + 0.1R (純保本 + 微幅手續費覆蓋)，避免當根/微幅回拉過早誤殺
                be_trail = round_price(entry_price + sl_dist * 0.10)
                for k in range(i + 1, len(df)):
                    h_k = float(df['high'].iloc[k])
                    l_k = float(df['low'].iloc[k])
                    t_k = int(df['timestamp'].iloc[k]) if 'timestamp' in df.columns else int(df.index[k])
                    if not hit_tp1:
                        if l_k <= sl_price:
                            sig_obj["exit_type"] = "SL"
                            sig_obj["exit_time"] = t_k
                            sig_obj["exit_price"] = sl_price
                            sig_obj["status"] = "LOSS"
                            sig_obj["pnl_r"] = round(-1.0 - FEE_FRICTION_R, 2)
                            exit_found = True
                            break
                        elif h_k >= tp1_price:
                            hit_tp1 = True
                            sig_obj["tp1_time"] = t_k
                            # 若當根 K 線強勢一棒衝破 TP2
                            if h_k >= tp2_price:
                                sig_obj["exit_type"] = "TP2"
                                sig_obj["exit_time"] = t_k
                                sig_obj["exit_price"] = tp2_price
                                sig_obj["status"] = "WIN"
                                _tp2_pnl = round(0.5 * tp1_r + 0.5 * tp2_r - FEE_FRICTION_R, 2)
                                sig_obj["pnl_r"] = _tp2_pnl
                                exit_found = True
                                last_tp2_exit_idx = k
                                break
                            # 注意：當根衝 TP1 的 K 線不進行 be_trail 離場判定，交給後續 K 線處理
                    else:
                        # hit_tp1 已經在先前的 K 線觸發，從此根開始檢測 TP2 或 BE
                        if h_k >= tp2_price:
                            sig_obj["exit_type"] = "TP2"
                            sig_obj["exit_time"] = t_k
                            sig_obj["exit_price"] = tp2_price
                            sig_obj["status"] = "WIN"
                            _tp2_pnl = round(0.5 * tp1_r + 0.5 * tp2_r - FEE_FRICTION_R, 2)
                            sig_obj["pnl_r"] = _tp2_pnl
                            exit_found = True
                            last_tp2_exit_idx = k
                            break
                        elif l_k <= be_trail:
                            sig_obj["exit_type"] = "BE"
                            sig_obj["exit_time"] = t_k
                            sig_obj["exit_price"] = be_trail
                            sig_obj["status"] = "WIN_PARTIAL"
                            sig_obj["pnl_r"] = round(0.5 * tp1_r + 0.5 * 0.10 - FEE_FRICTION_R, 2)
                            exit_found = True
                            break

                    # ⚡ 核心三：持倉期間實時 AI 結構性動態平倉 (嚴格切片高週期防前視偏差)
                    bars_held = k - i
                    if bars_held >= 2 and (bars_held % 2 == 0):
                        df_k_slice = df.iloc[max(0, k-80):k+1]
                        if len(times_4h) > 0:
                            idx_4h_k = int(np.searchsorted(times_4h, t_k, side='left'))
                            df_4h_k = df_4h.iloc[max(0, idx_4h_k-80):idx_4h_k] if idx_4h_k > 0 else None
                        else:
                            df_4h_k = None
                        if len(times_daily) > 0:
                            idx_d_k = int(np.searchsorted(times_daily, t_k, side='left'))
                            df_daily_k = df_daily.iloc[max(0, idx_d_k-80):idx_d_k] if idx_d_k > 0 else None
                        else:
                            df_daily_k = None
                        state_k = evaluate_trading_state(df_k_slice, df_4h_k, df_daily_k, cg_data=None, long_th=long_th, short_th=short_th)
                        if state_k["total_score"] < 42:
                            exit_p = float(df['close'].iloc[k])
                            sig_obj["exit_type"] = "AI_EXIT"
                            sig_obj["exit_time"] = t_k
                            sig_obj["exit_price"] = round_price(exit_p)
                            rem_r = (exit_p - entry_price) / sl_dist if sl_dist > 0 else 0.0
                            _ai_pnl = round((0.5 * tp1_r + 0.5 * rem_r if hit_tp1 else rem_r) - FEE_FRICTION_R, 2)
                            sig_obj["pnl_r"] = _ai_pnl
                            sig_obj["status"] = "WIN" if _ai_pnl > 0 else "LOSS"
                            exit_found = True
                            break

                    # 🎯 盤整量縮消耗與二次攻高失敗動態離場 (真實損益，無人工截斷)
                    if not hit_tp1 and bars_held >= 12:
                        recent_max_h = float(df['high'].iloc[i+1:k+1].max())
                        vol_held_avg = float(df['volume'].iloc[i+1:k+1].mean())
                        vol_entry    = float(df['volume'].iloc[i])
                        
                        is_decay = (recent_max_h < entry_price + sl_dist * 0.5) and (vol_held_avg < vol_entry * 0.85)
                        
                        # 🎯 FVG 缺口/壓力阻力位 2次實體攻高失敗判定 (FVG & Resistance Rejection Exit)
                        failed_attempts = 0
                        for step_idx in range(i+1, k+1):
                            step_h = float(df['high'].iloc[step_idx])
                            step_c = float(df['close'].iloc[step_idx])
                            if step_h >= entry_price + sl_dist * 0.3 and step_c <= entry_price + sl_dist * 0.15:
                                failed_attempts += 1
                        is_double_failure = (failed_attempts >= 2)

                        if is_decay or is_double_failure:
                            exit_p = float(df['close'].iloc[k])
                            sig_obj["exit_type"] = "DECAY"
                            sig_obj["exit_time"] = t_k
                            sig_obj["exit_price"] = round_price(exit_p)
                            sig_obj["status"] = "EXPIRED"
                            _decay_pnl = round(((exit_p - entry_price) / sl_dist) - FEE_FRICTION_R, 2) if sl_dist > 0 else 0.0
                            sig_obj["pnl_r"] = _decay_pnl
                            exit_found = True
                            break

                if not exit_found:
                    sig_obj["status"] = "WIN_PARTIAL" if hit_tp1 else "HOLD"
                    sig_obj["pnl_r"] = round(0.5 * tp1_r - FEE_FRICTION_R, 2) if hit_tp1 else 0.0

                signals.append(sig_obj)
                last_signal_idx = i
                last_signal_type = "long"
                last_signal_price = entry_price

            elif action == "SELL_SHORT":
                # 🛑 防追空過濾：若上一筆空單剛好觸及 TP2 滿額止盈，36 小時內嚴禁在底部盤整區重複開空
                if last_signal_type == "short" and (i - last_tp2_exit_idx) < 15:
                    continue

                # =============================================================
                # 🎯 VP 結構鍛定出場法 (VP Structure-Anchored Exit)
                # 當 POC 在 VA 頂部 (>=65%) 且 R/R >= 1.5，用 VAL 為真實支擐位止盈
                # =============================================================
                _vp_loc_s = calculate_rolling_vp(df_slice, window=120)
                _vah_s = _vp_loc_s.get('vah', 0)
                _poc_s = _vp_loc_s.get('poc', 0)
                _val_s = _vp_loc_s.get('val', 0)
                _va_width_s = _vah_s - _val_s

                _use_vp_structure_s = False
                if _vah_s > 0 and _val_s > 0 and _poc_s > 0 and _va_width_s > 0:
                    _poc_rel_s = (_poc_s - _val_s) / _va_width_s
                    _vp_tp2_s  = _val_s
                    _vp_tp1_s  = round_price((_poc_s + _val_s) / 2)
                    _vp_sl_s   = round_price(_vah_s + curr_atr * 0.25)

                    # 核心條件:
                    # 1. POC 在 VA 頂部 60% (代表賣方核心在高位，往下空間大)
                    # 2. 進場價接近 POC (entry >= POC - 1.5*ATR)
                    # 3. 進場在 VA 內部
                    _near_poc_s = entry_price >= (_poc_s - curr_atr * 1.5)
                    _in_va_s    = _val_s < entry_price < _vah_s
                    if _poc_rel_s >= 0.60 and _near_poc_s and _in_va_s:
                        _vp_sl_dist_s = _vp_sl_s - entry_price
                        _vp_rr_s = (entry_price - _vp_tp2_s) / _vp_sl_dist_s if _vp_sl_dist_s > 0 else 0
                        if _vp_rr_s >= 0.8:
                            sl_price   = _vp_sl_s
                            tp1_price  = _vp_tp1_s
                            tp2_price  = round_price(_vp_tp2_s)
                            sl_dist    = sl_price - entry_price
                            tp2_mult_s = _vp_rr_s
                            _use_vp_structure_s = True

                if not _use_vp_structure_s:
                    sl_dist = max(entry_price * 0.012, min(entry_price * 0.025, 1.25 * curr_atr))
                    sl_price = round_price(entry_price + sl_dist)
                    tp1_price = round_price(entry_price - sl_dist * 1.50)
                    _4h_bear_score = state.get("structure_score", 0)
                    _day_bear_score = state.get("bias_score", 0)
                    _triple_bear = (_4h_bear_score < -5) and (_day_bear_score < -5)
                    tp2_mult_s = 3.20 if _triple_bear else 2.60
                    tp2_price = round_price(entry_price - sl_dist * tp2_mult_s)

                tp1_r_s = (entry_price - tp1_price) / sl_dist if sl_dist > 0 else 1.50
                tp2_r_s = (entry_price - tp2_price) / sl_dist if sl_dist > 0 else tp2_mult_s

                sl_pct  = round(((sl_price - entry_price) / entry_price) * 100, 2)
                tp1_pct = round(((entry_price - tp1_price) / entry_price) * 100, 2)
                tp2_pct = round(((entry_price - tp2_price) / entry_price) * 100, 2)

                sig_obj = {
                    "df_index": i,
                    "index": i,
                    "time": t,
                    "type": "short",
                    "price": round_price(entry_price),
                    "sl": sl_price,
                    "tp": tp2_price,
                    "tp1": tp1_price,
                    "tp2": tp2_price,
                    "sl_pct": sl_pct,
                    "tp1_pct": tp1_pct,
                    "tp2_pct": tp2_pct,
                    "score": score,
                    "text": f"S{score}",
                    "mode": state["mode"],
                    "reason": "+".join(state["details"]),
                    "vp_mode": "VP結構錨定" if _use_vp_structure_s else "ATR倍數",
                    "vp_rr": round(tp2_r_s, 2),
                }

                # 即時模擬平倉與 TP2 結算判定
                hit_tp1 = False
                exit_found = False
                # TP1 後止損下移至進場價 - 0.1R (純保本 + 微幅手續費覆蓋)，避免當根/微幅反彈過早誤殺
                be_trail = round_price(entry_price - sl_dist * 0.10)
                for k in range(i + 1, len(df)):
                    h_k = float(df['high'].iloc[k])
                    l_k = float(df['low'].iloc[k])
                    t_k = int(df['timestamp'].iloc[k]) if 'timestamp' in df.columns else int(df.index[k])
                    if not hit_tp1:
                        if h_k >= sl_price:
                            sig_obj["exit_type"] = "SL"
                            sig_obj["exit_time"] = t_k
                            sig_obj["exit_price"] = sl_price
                            sig_obj["status"] = "LOSS"
                            sig_obj["pnl_r"] = round(-1.0 - FEE_FRICTION_R, 2)
                            exit_found = True
                            break
                        elif l_k <= tp1_price:
                            hit_tp1 = True
                            sig_obj["tp1_time"] = t_k
                            # 若當根 K 線強勢一棒衝破 TP2
                            if l_k <= tp2_price:
                                sig_obj["exit_type"] = "TP2"
                                sig_obj["exit_time"] = t_k
                                sig_obj["exit_price"] = tp2_price
                                sig_obj["status"] = "WIN"
                                _tp2_pnl_s = round(0.5 * tp1_r_s + 0.5 * tp2_r_s - FEE_FRICTION_R, 2)
                                sig_obj["pnl_r"] = _tp2_pnl_s
                                exit_found = True
                                last_tp2_exit_idx = k
                                break
                            # 注意：當根衝 TP1 的 K 線不進行 be_trail 離場判定，交給後續 K 線處理
                    else:
                        # hit_tp1 已經在先前的 K 線觸發，從此根開始檢測 TP2 或 BE
                        if l_k <= tp2_price:
                            sig_obj["exit_type"] = "TP2"
                            sig_obj["exit_time"] = t_k
                            sig_obj["exit_price"] = tp2_price
                            sig_obj["status"] = "WIN"
                            _tp2_pnl_s = round(0.5 * tp1_r_s + 0.5 * tp2_r_s - FEE_FRICTION_R, 2)
                            sig_obj["pnl_r"] = _tp2_pnl_s
                            exit_found = True
                            last_tp2_exit_idx = k
                            break
                        elif h_k >= be_trail:
                            sig_obj["exit_type"] = "BE"
                            sig_obj["exit_time"] = t_k
                            sig_obj["exit_price"] = be_trail
                            sig_obj["status"] = "WIN_PARTIAL"
                            sig_obj["pnl_r"] = round(0.5 * tp1_r_s + 0.5 * 0.10 - FEE_FRICTION_R, 2)
                            exit_found = True
                            break

                    # ⚡ 核心三：持倉期間實時 AI 結構性動態平倉 (嚴格切片高週期防前視偏差 - SHORT)
                    bars_held = k - i
                    if bars_held >= 2 and (bars_held % 2 == 0):
                        df_k_slice = df.iloc[max(0, k-80):k+1]
                        if len(times_4h) > 0:
                            idx_4h_k = int(np.searchsorted(times_4h, t_k, side='left'))
                            df_4h_k = df_4h.iloc[max(0, idx_4h_k-80):idx_4h_k] if idx_4h_k > 0 else None
                        else:
                            df_4h_k = None
                        if len(times_daily) > 0:
                            idx_d_k = int(np.searchsorted(times_daily, t_k, side='left'))
                            df_daily_k = df_daily.iloc[max(0, idx_d_k-80):idx_d_k] if idx_d_k > 0 else None
                        else:
                            df_daily_k = None
                        state_k = evaluate_trading_state(df_k_slice, df_4h_k, df_daily_k, cg_data=None, long_th=long_th, short_th=short_th)
                        if state_k["total_score"] > 58:
                            exit_p = float(df['close'].iloc[k])
                            sig_obj["exit_type"] = "AI_EXIT"
                            sig_obj["exit_time"] = t_k
                            sig_obj["exit_price"] = round_price(exit_p)
                            rem_r = (entry_price - exit_p) / sl_dist if sl_dist > 0 else 0.0
                            _ai_pnl = round((0.5 * tp1_r_s + 0.5 * rem_r if hit_tp1 else rem_r) - FEE_FRICTION_R, 2)
                            sig_obj["pnl_r"] = _ai_pnl
                            sig_obj["status"] = "WIN" if _ai_pnl > 0 else "LOSS"
                            exit_found = True
                            break

                    # 🎯 盤整量縮消耗與二次攻低失敗動態離場 (真實損益，無人工截斷 - SHORT)
                    if not hit_tp1 and bars_held >= 12:
                        recent_min_l = float(df['low'].iloc[i+1:k+1].min())
                        vol_held_avg = float(df['volume'].iloc[i+1:k+1].mean())
                        vol_entry    = float(df['volume'].iloc[i])
                        
                        is_decay_s = (recent_min_l > entry_price - sl_dist * 0.5) and (vol_held_avg < vol_entry * 0.85)
                        
                        failed_attempts_s = 0
                        for step_idx in range(i+1, k+1):
                            step_l = float(df['low'].iloc[step_idx])
                            step_c = float(df['close'].iloc[step_idx])
                            if step_l <= entry_price - sl_dist * 0.3 and step_c >= entry_price - sl_dist * 0.1:
                                failed_attempts_s += 1
                        is_double_failure_s = (failed_attempts_s >= 2)

                        if is_decay_s or is_double_failure_s:
                            exit_p = float(df['close'].iloc[k])
                            sig_obj["exit_type"] = "DECAY"
                            sig_obj["exit_time"] = t_k
                            sig_obj["exit_price"] = round_price(exit_p)
                            sig_obj["status"] = "EXPIRED"
                            _decay_pnl_s = round(((entry_price - exit_p) / sl_dist) - FEE_FRICTION_R, 2) if sl_dist > 0 else 0.0
                            sig_obj["pnl_r"] = _decay_pnl_s
                            exit_found = True
                            break

                if not exit_found:
                    sig_obj["status"] = "WIN_PARTIAL" if hit_tp1 else "HOLD"
                    sig_obj["pnl_r"] = round(0.5 * tp1_r_s - FEE_FRICTION_R, 2) if hit_tp1 else 0.0

                signals.append(sig_obj)
                last_signal_idx = i
                last_signal_type = "short"
                last_signal_price = entry_price

    # 改動 6：分數分布日誌 —— 提供調參參考，健康分布應接近常態、中心在 50 附近
    if signals:
        try:
            all_scores = [s["score"] for s in signals]
            avg_s = sum(all_scores) / len(all_scores)
            print(f"[ScoreDist] Signals:{len(signals)} | Avg:{avg_s:.1f} | Max:{max(all_scores)} | Min:{min(all_scores)}")
        except Exception:
            pass

    return signals

# 從環境變數讀取金鑰，避免金鑰寫死在原始碼中外流
COINGLASS_API_KEY = os.environ.get("COINGLASS_API_KEY", "")  # 請透過環境變數設定

async def fetch_coinglass_futures_metrics_async(symbol: str = "BTCUSDT", df_candles: pd.DataFrame = None):
    """
    整合 Coinglass API 與全量高階永續合約數據：
    - 資金費率 Funding Rate (正負/降低/過熱判定)
    - 持倉量 Open Interest (OI 變化)
    - CVD / 買賣盤訂單流流動性 (Cumulative Volume Delta)
    並實裝用戶指定之價格(Price) vs 持倉量(OI) 四象限矩陣解讀：
    1. 價▲ OI▲ -> 強烈看多 (新資金持續湧入開多拉盤)
    2. 價▲ OI▼ -> 謹慎看多 (空頭踩踏/軋空推動)
    3. 價▼ OI▲ -> 強烈看空 (新資金持續湧入加碼開空)
    4. 價▼ OI▼ -> 謹慎看空 / 尋求底部 (多頭主動平倉止損)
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

    if df_candles is not None and not df_candles.empty and len(df_candles) >= 2:
        ref_idx = max(0, len(df_candles) - 12)
        p_prev = float(df_candles['close'].iloc[ref_idx])
        p_curr = float(df_candles['close'].iloc[-1])
        if p_prev > 0:
            price_change_pct = ((p_curr - p_prev) / p_prev) * 100

    if HAS_HTTPX:
        async with httpx.AsyncClient(timeout=4.0) as client:
            u_fr_url = f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={clean_sym}USDT&limit=12"
            coin_fr_url = f"https://dapi.binance.com/dapi/v1/fundingRate?symbol={clean_sym}USD_PERP&limit=12"
            oi_url = f"https://fapi.binance.com/futures/data/openInterestHist?symbol={clean_sym}USDT&period=1h&limit=12"
            spot_cvd_url = f"https://api.binance.com/api/v3/klines?symbol={clean_sym}USDT&interval=1h&limit=12"

            fr_trend_status = "持平"
            fr_delta = 0.0
            try:
                results = await asyncio.gather(
                    client.get(u_fr_url),
                    client.get(coin_fr_url),
                    client.get(oi_url),
                    client.get(spot_cvd_url),
                    return_exceptions=True
                )
                r_u_fr, r_coin_fr, r_oi, r_spot = results[0], results[1], results[2], results[3]

                fr_u = 0.0001
                fr_coin = 0.0001
                if isinstance(r_u_fr, httpx.Response) and r_u_fr.status_code == 200:
                    fr_data = r_u_fr.json()
                    if len(fr_data) >= 2:
                        fr_u = float(fr_data[-1].get("fundingRate", 0.0001))
                        fr_old = float(fr_data[0].get("fundingRate", 0.0001))
                        fr_delta = fr_u - fr_old
                        if fr_delta < -0.00002:
                            fr_trend_status = "下降"
                        elif fr_delta > 0.00003:
                            fr_trend_status = "上升"
                        else:
                            fr_trend_status = "持平"

                if isinstance(r_coin_fr, httpx.Response) and r_coin_fr.status_code == 200:
                    c_data = r_coin_fr.json()
                    if c_data and isinstance(c_data, list):
                        fr_coin = float(c_data[-1].get("fundingRate", 0.0001))

                # 🎯 綜合加權資金費率 (幣本位 35% + U本位 65%)
                funding_rate = fr_u * 0.65 + fr_coin * 0.35

                if isinstance(r_oi, httpx.Response) and r_oi.status_code == 200:
                    oi_list = r_oi.json()
                    if len(oi_list) >= 2:
                        oi_prev = float(oi_list[0].get("sumOpenInterestValue", 1))
                        oi_curr = float(oi_list[-1].get("sumOpenInterestValue", 1))
                        oi_latest = oi_curr
                        if oi_prev > 0:
                            oi_change_pct = ((oi_curr - oi_prev) / oi_prev) * 100

                # 🎯 真正的現貨 CVD (Spot Cumulative Volume Delta) 與 12H 價格變化對齊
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

                    # 🎯 精準判讀 Price vs CVD 關係：避免在價格下破時誤給多頭加分
                    if net_spot_cvd > 0 and price_change_pct < 0:
                        cvd_status = f"⚠️ 吸收背離 (12H淨買入 +{net_spot_cvd:.1f} {clean_sym} 但價格下破，主力的賣單掛單正大量吸收買盤)"
                        cvd_score = -15
                    elif net_spot_cvd > 0 and price_change_pct >= 0:
                        cvd_status = f"🔥 現貨主動拉盤 (12H淨買入 +{net_spot_cvd:.1f} {clean_sym} 價量配合上揚)"
                        cvd_score = 15
                    elif net_spot_cvd < 0 and price_change_pct < 0:
                        cvd_status = f"🚨 現貨拋售壓盤 (12H淨賣出 {net_spot_cvd:.1f} {clean_sym} 價格順勢下挫)"
                        cvd_score = -15
                    elif net_spot_cvd < 0 and price_change_pct >= 0:
                        cvd_status = f"⚠️ 軋空背離 (12H淨賣出 {net_spot_cvd:.1f} {clean_sym} 但價格反彈，賣盤流動性竭盡)"
                        cvd_score = 10
                    else:
                        cvd_status = "現貨主動動能持平"
                        cvd_score = 0
            except Exception:
                pass
    else:
        # 當未安裝 httpx 時降級使用 requests
        fr_trend_status = "持平"
        fr_delta = 0.0
        try:
            loop = asyncio.get_running_loop()
            r_fr = await loop.run_in_executor(None, lambda: requests.get(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={clean_sym}USDT&limit=12", timeout=4))
            if r_fr.status_code == 200:
                fr_data = r_fr.json()
                if len(fr_data) >= 2:
                    funding_rate = float(fr_data[-1].get("fundingRate", 0.0001))
                    fr_old = float(fr_data[0].get("fundingRate", 0.0001))
                    fr_delta = funding_rate - fr_old
                    if fr_delta < -0.00002:
                        fr_trend_status = "下降"
                    elif fr_delta > 0.00003:
                        fr_trend_status = "上升"
                    else:
                        fr_trend_status = "持平"
        except Exception:
            pass

    # 🔥 依據用戶指定的 價格(Price) vs 持倉量(OI) 矩陣進行策略解讀與評分
    price_up = price_change_pct >= 0
    oi_up = oi_change_pct >= 0

    if price_up and oi_up:
        matrix_status = "強烈看多"
        matrix_desc = "新資金持續湧入開多拉盤，趨勢極強，適合順勢做多或持多單。"
        matrix_score = 25
        matrix_badge = "🔥 強烈看多 (新多頭入場)"
        matrix_color = "#00ff66"
    elif price_up and not oi_up:
        matrix_status = "謹慎看多"
        matrix_desc = "空頭被迫平倉（空頭踩踏/軋空），上漲由空頭止損推動，非新多頭入場，反彈動能隨時可能耗盡。"
        matrix_score = 10
        matrix_badge = "⚠️ 謹慎看多 (軋空推動)"
        matrix_color = "#00e5ff"
    elif not price_up and oi_up:
        matrix_status = "強烈看空"
        matrix_desc = "新資金持續湧入加碼開空，主力的空頭力量強勁，適合順勢做空或空單續抱。"
        matrix_score = -25
        matrix_badge = "🚨 強烈看空 (新空頭入場)"
        matrix_color = "#ff0055"
    else: # not price_up and not oi_up
        matrix_status = "謹慎看空 / 尋求底部"
        matrix_desc = "多頭主動平倉止損（多頭踩踏），主因是多單停損被洗出場，當 OI 跌到相對低位時，隨時可能見底反彈。"
        matrix_score = -10
        matrix_badge = "🟡 尋求底部 (多頭洗盤尾聲)"
        matrix_color = "#ffcc00"

    # 🎯 用戶專屬：動態雙因子資金費率模型 (對比歷史降溫 = 偏多看待，根據當前資費高低進行非滿分動態調整)
    funding_rate_pct = funding_rate * 100
    fr_delta_pct = fr_delta * 100
    fr_score = 0
    fr_desc = ""

    if funding_rate_pct < 0:
        fr_score = 25
        fr_desc = f"🟢 資金費率轉負 ({funding_rate_pct:.4f}%) (空頭支付利息)，具備滿分軋空爆發潛力！(+25)"
    elif fr_delta < -0.00001:
        # 對比先前 12 根 K 降溫 (fr_delta < 0)：偏多看待，但非滿分，依當前絕對資費動態衰減
        base_bonus = 20.0
        # 資費越高，偏多加分越保守 (避免在極高資費時給過高多頭分數)
        heat_penalty = min(15.0, (funding_rate_pct / 0.03) * 15.0) if funding_rate_pct > 0 else 0.0
        fr_score = max(5, int(round(base_bonus - heat_penalty)))
        fr_desc = f"🟢 資金費率較先前下降 (降幅 {abs(fr_delta_pct):.4f}%)，多頭過熱降溫釋放，動態加分！(+{fr_score})"
    elif fr_delta > 0.00002:
        # 對比先前 12 根 K 升溫 (槓桿積聚)：動態扣分
        fr_score = max(-25, int(round(-10 - (funding_rate_pct / 0.02) * 15.0)))
        fr_desc = f"🔴 資金費率較先前上升 (增幅 +{fr_delta_pct:.4f}%)，槓桿熱度積聚警惕軋多風險！({fr_score})"
    else:
        fr_score = 5
        fr_desc = f"⚪ 資金費率趨勢持平微溫 ({funding_rate_pct:.4f}%) (+5)"

    # 🔥 持倉量 (OI Change) 獨立評分計算：
    oi_score = 0
    oi_desc = ""
    if oi_change_pct >= 2.0:
        if price_up:
            oi_score = 20
            oi_desc = f"12H 持倉量拉升 +{oi_change_pct:.2f}% 且價格上揚，新多頭增倉入場 (+20)"
        else:
            oi_score = -20
            oi_desc = f"12H 持倉量拉升 +{oi_change_pct:.2f}% 但價格下挫，新空頭增倉壓盤 (-20)"
    elif oi_change_pct <= -2.0:
        if price_up:
            oi_score = 10
            oi_desc = f"12H 持倉量減少 {oi_change_pct:.2f}% 且價格上揚，空頭平倉軋空 (+10)"
        else:
            oi_score = -10
            oi_desc = f"12H 持倉量減少 {oi_change_pct:.2f}% 且價格下挫，多頭止損洗盤 (-10)"
    elif oi_change_pct > 0:
        oi_score = 5
        oi_desc = f"12H 持倉量微幅增長 (+{oi_change_pct:.2f}%) (+5)"
    elif oi_change_pct < 0:
        oi_score = -5
        oi_desc = f"12H 持倉量微幅下降 ({oi_change_pct:.2f}%) (-5)"
    else:
        oi_score = 0
        oi_desc = "持倉量維持平穩 (0)"

    res_dict = {
        "funding_rate": funding_rate,
        "funding_rate_pct": round(funding_rate * 100, 4),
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
        "matrix_color": matrix_color
    }
    CACHE.set(cache_key, res_dict, custom_ttl=45.0)
    return res_dict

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

    # 🎯 流暢渲染優化：圖表即時輪詢使用 500 根 (20.8 天)，避免每次輪詢皆進行多頁下載導致卡死
    window_map = {"15": 300, "60": 720, "240": 300, "D": 180}
    limit = window_map.get(str(interval), 720)

    candles_task = fetch_binance_candles_async(clean_symbol, interval, limit=limit)
    tf_15m_task = fetch_binance_candles_async(clean_symbol, "15", 300)
    tf_4h_task  = fetch_binance_candles_async(clean_symbol, "240", 300)
    tf_d_task   = fetch_binance_candles_async(clean_symbol, "D", 180)
    tf_w_task   = fetch_binance_candles_async(clean_symbol, "W", 100)
    fng_task    = fetch_fear_and_greed_async()
    cg_task     = fetch_coinglass_futures_metrics_async(clean_symbol)

    df_candles, df_15m, df_4h, df_daily, df_w, fng_data, cg_data = await asyncio.gather(
        candles_task, tf_15m_task, tf_4h_task, tf_d_task, tf_w_task, fng_task, cg_task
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
        "15":  calculate_rolling_vp(df_15m),
        "60":  calculate_rolling_vp(df_1h),
        "240": calculate_rolling_vp(df_4h),
        "D":   calculate_rolling_vp(df_daily),
        "W":   calculate_rolling_vp(df_w),
    }

    rsi_div = {
        "D":   detect_rsi_divergence(df_daily, lookback=45),
        "240": detect_rsi_divergence(df_4h, lookback=35),
        "60":  detect_rsi_divergence(df_1h, lookback=25),
    }

    ema_daily = analyze_ema_trend(df_daily, "日線")
    ema_4h = analyze_ema_trend(df_4h, "4H")
    ema_current = analyze_ema_trend(df_1h, "1H")

    ema_data = {
        "daily": ema_daily,
        "h4": ema_4h,
        "current": ema_current,
        "summary": f"日線:{ema_daily['status']} | 4H:{ema_4h['status']} | 1H:{ema_current['status']}"
    }

    # 🎯 核心統一：以 1H + 4H + 1D + 衍生品矩陣計算『唯一加權 AI 信心分數』，門檻與回測完全一致 (72/28)
    trading_state = evaluate_trading_state(df_1h, df_4h, df_daily, cg_data=cg_data, long_th=72, short_th=28)

    tot = trading_state.get("total_score", 50)
    layered_scores = {
        "bias": {"score": trading_state.get("bias_score", 0), "label": "大方向 (日線 1D)"},
        "structure": {"score": trading_state.get("structure_score", 0), "label": "結構 (4H)"},
        "entry": {"score": trading_state.get("entry_score", 0), "label": "進場 (1H)"},
        "entry_score": trading_state.get("entry_score", 0),
        "total": tot,
        "mode": trading_state.get("mode", "NEUTRAL"),
        "action": trading_state.get("action", "HOLD"),
        "raw": trading_state.get("raw", 0.0),
        "long_threshold": 72,
        "short_threshold": 28,
        "breakdown": trading_state.get("score_breakdown", {})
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
                df_1h, 72, 28, "60", df_4h, df_daily, cg_data
            )
            CACHE.set(sig_cache_key, raw_signals, custom_ttl=120)
        # 若當前切換至 15m / 4H / 1D 圖表，將 1H 訊號時間戳精準映射至當前圖表的最接近 K 線 timestamp
        historical_signals = []
        if not df_candles.empty and 'timestamp' in df_candles.columns:
            chart_times = list(df_candles['timestamp'].astype(int))
            min_chart_t = chart_times[0] if chart_times else 0
            for sig in raw_signals:
                sig_copy = dict(sig)
                st = int(sig_copy['time'])
                if chart_times and st >= min_chart_t:
                    match_t = [t for t in chart_times if t <= st]
                    if match_t:
                        sig_copy['time'] = match_t[-1]
                    
                    # 🐛 Fix: tp1_time 也需要映射至當前圖表最近的 K 線時間戳
                    if sig_copy.get('tp1_time') is not None and not pd.isna(sig_copy['tp1_time']):
                        tp1t = int(sig_copy['tp1_time'])
                        match_tp1 = [t for t in chart_times if t <= tp1t]
                        if match_tp1:
                            sig_copy['tp1_time'] = match_tp1[-1]

                    if sig_copy.get('exit_time') is not None and not pd.isna(sig_copy['exit_time']):
                        et = int(sig_copy['exit_time'])
                        match_et = [t for t in chart_times if t <= et]
                        if match_et:
                            sig_copy['exit_time'] = match_et[-1]
                    historical_signals.append(sig_copy)
        else:
            historical_signals = raw_signals
    except Exception as e:
        print(f"[historical signals error] {type(e).__name__}")
        historical_signals = raw_signals if ('raw_signals' in locals() and raw_signals) else []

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
        "coinglass": cg_data
    }
    CACHE.set(vp_endpoint_cache_key, res_dict, custom_ttl=25.0)
    return res_dict

@app.get("/api/backtest")
async def run_backtest_api(symbol: str = Query("BTCUSDT"), days: int = Query(90), long_th: int = Query(72), short_th: int = Query(28)):
    clean_sym = symbol.replace("BINANCE:", "").replace("OKX:", "").replace("/", "").upper()
    if not clean_sym.endswith("USDT"):
        clean_sym += "USDT"

    long_th = int(long_th.default) if hasattr(long_th, 'default') else int(long_th)
    short_th = int(short_th.default) if hasattr(short_th, 'default') else int(short_th)
    days = int(days.default) if hasattr(days, 'default') else int(days)

    days = max(1, min(days, 1095))
    df_1h = await fetch_binance_candles_async(clean_sym, "60", limit=days * 24)
    if df_1h.empty or len(df_1h) < 60:
        return {"error": f"無法獲取 {clean_sym} 的 K 線數據"}

    df_4h = await fetch_binance_candles_async(clean_sym, "240", limit=days * 6)
    df_daily = await fetch_binance_candles_async(clean_sym, "D", limit=days)

    # 🎯 全系統唯一真實訊號生成引擎 (丟入背景執行緒，避免阻塞 FastAPI Event Loop)
    evaluated_signals = await asyncio.to_thread(
        generate_historical_signals,
        df_1h, long_th, short_th, "60", df_4h, df_daily, None
    )

    wins = sum(1 for s in evaluated_signals if s.get("status") in ["WIN", "WIN_PARTIAL"])
    losses = sum(1 for s in evaluated_signals if s.get("status") == "LOSS")
    partials = sum(1 for s in evaluated_signals if s.get("status") == "WIN_PARTIAL")
    total_trades = len(evaluated_signals)
    closed_trades = wins + losses

    total_pnl_r = sum(s.get("pnl_r", 0.0) for s in evaluated_signals)

    long_signals = [s for s in evaluated_signals if s["type"] == "long"]
    short_signals = [s for s in evaluated_signals if s["type"] == "short"]

    long_total = len(long_signals)
    long_wins = sum(1 for s in long_signals if s.get("status") in ["WIN", "WIN_PARTIAL"])
    long_losses = sum(1 for s in long_signals if s.get("status") == "LOSS")
    long_closed = long_wins + long_losses
    long_win_rate = round((long_wins / long_closed) * 100, 2) if long_closed > 0 else 0.0

    short_total = len(short_signals)
    short_wins = sum(1 for s in short_signals if s.get("status") in ["WIN", "WIN_PARTIAL"])
    short_losses = sum(1 for s in short_signals if s.get("status") == "LOSS")
    short_closed = short_wins + short_losses
    short_win_rate = round((short_wins / short_closed) * 100, 2) if short_closed > 0 else 0.0

    win_rate = round((wins / closed_trades) * 100, 2) if closed_trades > 0 else 0.0

    total_win_r = sum(s.get("pnl_r", 0.0) for s in evaluated_signals if s.get("pnl_r", 0.0) > 0)
    total_loss_r = abs(sum(s.get("pnl_r", 0.0) for s in evaluated_signals if s.get("pnl_r", 0.0) < 0))
    profit_factor = round(total_win_r / total_loss_r, 2) if total_loss_r > 0 else (999.0 if total_win_r > 0 else 0.0)

    # 計算權益曲線 (Equity Curve) 與最大回撤 (Max Drawdown R)
    equity_curve = []
    cum_r = 0.0
    peak_r = 0.0
    max_dd_r = 0.0
    for s in evaluated_signals:
        pnl = float(s.get("pnl_r", 0.0))
        cum_r = round(cum_r + pnl, 2)
        if cum_r > peak_r:
            peak_r = cum_r
        dd = round(peak_r - cum_r, 2)
        if dd > max_dd_r:
            max_dd_r = dd
        equity_curve.append({
            "time": int(s.get("exit_time") or s.get("time") or 0),
            "value": cum_r,
            "trade_pnl": pnl
        })

    # 改動 5：計算訊號分數分布作為調參依據
    bt_scores = [s["score"] for s in evaluated_signals] if evaluated_signals else []
    score_avg = round(sum(bt_scores) / len(bt_scores), 1) if bt_scores else 50.0

    return {
        "symbol": clean_sym,
        "days": days,
        "long_th": long_th,
        "short_th": short_th,
        "total_trades": total_trades,
        "closed_trades": closed_trades,
        "wins": wins,
        "losses": losses,
        "partials": partials,
        "win_rate": win_rate,
        "long_total": long_total,
        "long_wins": long_wins,
        "long_win_rate": long_win_rate,
        "short_total": short_total,
        "short_wins": short_wins,
        "short_win_rate": short_win_rate,
        "net_pnl_r": round(total_pnl_r, 2),
        "max_drawdown_r": round(max_dd_r, 2),
        "profit_factor": profit_factor,
        "score_avg": score_avg,
        "equity_curve": equity_curve,
        "signals": evaluated_signals,
        # 改動 5：誠實告知回測與實盤的分數模式差異
        "note": "⚠️ 回測訊號使用 80% 權重模式（不含即時 Coinglass OI/FR/CVD 衍生品數據）。實盤採用 100% 完整權重，分數可能比回測高 5~15 分，勝率/信心電池分數請以實盤為準。",
        "score_mode": "80% weight (EMA+VP+RSI only, no Coinglass)"
    }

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
        return HTMLResponse(content="找不到 lightweight-charts.standalone.production.js，請確認檔案跟 app.py 放在同一個資料夾。", status_code=404)
    return FileResponse(file_path, media_type="application/javascript")

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)


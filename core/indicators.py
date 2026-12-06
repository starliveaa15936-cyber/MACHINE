import math
import time
import numpy as np
import pandas as pd

from core.cache import round_price


def calculate_lunar_phase(ts: float = None, df: pd.DataFrame = None) -> dict:
    """純天文數學月相演算與半月逆向失效衰減"""
    if ts is None:
        ts = time.time()

    JD = ts / 86400.0 + 2440587.5
    KNOWN_NEW_MOON_JD = 2451550.09765
    SYNODIC_MONTH = 29.530588853

    elapsed = JD - KNOWN_NEW_MOON_JD
    cycles = elapsed / SYNODIC_MONTH
    phase_frac = cycles - math.floor(cycles)
    phase_angle = phase_frac * 360.0
    illumination = round((1 - math.cos(math.radians(phase_angle))) / 2 * 100, 1)

    if phase_frac < 0.0625 or phase_frac >= 0.9375:
        phase_name, phase_emoji = "新月", "🌑"
    elif phase_frac < 0.1875:
        phase_name, phase_emoji = "眉月", "🌒"
    elif phase_frac < 0.3125:
        phase_name, phase_emoji = "上弦月", "🌓"
    elif phase_frac < 0.4375:
        phase_name, phase_emoji = "盈凸月", "🌔"
    elif phase_frac < 0.5625:
        phase_name, phase_emoji = "滿月", "🌕"
    elif phase_frac < 0.6875:
        phase_name, phase_emoji = "虧凸月", "🌖"
    elif phase_frac < 0.8125:
        phase_name, phase_emoji = "下弦月", "🌗"
    else:
        phase_name, phase_emoji = "殘月", "🌘"

    key_phases = [
        (0.0, "新月", "🌑"),
        (0.25, "上弦月", "🌓"),
        (0.5, "滿月", "🌕"),
        (0.75, "下弦月", "🌗"),
        (1.0, "新月", "🌑"),
    ]
    days_to_next = SYNODIC_MONTH
    next_phase_name, next_phase_emoji = "新月", "🌑"
    for kp_frac, kp_name, kp_emoji in key_phases:
        days_diff = (kp_frac - phase_frac) * SYNODIC_MONTH
        if 0.1 < days_diff < days_to_next:
            days_to_next = days_diff
            next_phase_name, next_phase_emoji = kp_name, kp_emoji
    days_to_next = round(days_to_next, 1)

    raw_lunar = -math.cos(math.radians(phase_angle))
    base_score = round(raw_lunar * 5.0)
    is_near_full_moon = 0.42 < phase_frac < 0.58
    is_near_new_moon = phase_frac < 0.08 or phase_frac > 0.92
    bonus = 2 if is_near_full_moon else (-2 if is_near_new_moon else 0)
    raw_score = max(-7, min(7, base_score + bonus))

    lunar_score = raw_score
    is_invalidated = False
    price_change_pct = 0.0

    if df is not None and not df.empty and len(df) >= 24:
        curr_price = float(df["close"].iloc[-1])
        target_ts = ts - (SYNODIC_MONTH / 2.0) * 86400.0
        if "timestamp" in df.columns:
            idx = (df["timestamp"].astype(float) - target_ts).abs().idxmin()
            ref_price = float(df.loc[idx, "close"])
        elif "time" in df.columns:
            idx = (df["time"].astype(float) - target_ts).abs().idxmin()
            ref_price = float(df.loc[idx, "close"])
        else:
            ref_offset = min(len(df) - 1, 354)
            ref_price = float(df["close"].iloc[-ref_offset])

        if ref_price > 0:
            price_change_pct = ((curr_price - ref_price) / ref_price) * 100.0
            if (raw_score > 0 and price_change_pct < -0.2) or (raw_score < 0 and price_change_pct > 0.2):
                is_invalidated = True
                decay_factor = max(0.0, 1.0 - (abs(price_change_pct) / 3.0))
                lunar_score = int(round(raw_score * decay_factor))

    if is_invalidated:
        detail = f"{phase_name}（照亮{illumination}%）較半月前({price_change_pct:+.1f}%) 逆向衰減至 {lunar_score:+d}分"
    elif lunar_score >= 4:
        detail = f"{phase_name}（照亮{illumination}%）滿月偏多 (+{lunar_score}分)"
    elif lunar_score <= -4:
        detail = f"{phase_name}（照亮{illumination}%）新月偏空 ({lunar_score}分)"
    else:
        detail = f"{phase_name}（照亮{illumination}%）情緒中性 ({lunar_score:+d}分)"

    return {
        "phase_angle": round(phase_angle, 1),
        "phase_frac": round(phase_frac, 4),
        "illumination": illumination,
        "phase_name": phase_name,
        "phase_emoji": phase_emoji,
        "days_to_next": days_to_next,
        "next_phase": f"{next_phase_emoji} {next_phase_name}",
        "lunar_score": lunar_score,
        "is_invalidated": is_invalidated,
        "price_change": round(price_change_pct, 2),
        "detail": detail,
    }


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    if "atr" in df.columns and not df["atr"].empty:
        return df["atr"]
    if df.empty or len(df) < period:
        return pd.Series(dtype=float)
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def calculate_adx_series(df: pd.DataFrame, period: int = 14) -> pd.Series:
    if df.empty or len(df) < period + 5:
        return pd.Series(20.0, index=df.index)
    high, low, close = df["high"], df["low"], df["close"]
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr_smooth = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    plus_smooth = pd.Series(plus_dm, index=df.index).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    minus_smooth = pd.Series(minus_dm, index=df.index).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    plus_di = 100 * (plus_smooth / tr_smooth.replace(0, np.nan))
    minus_di = 100 * (minus_smooth / tr_smooth.replace(0, np.nan))
    di_sum = plus_di + minus_di
    dx = 100 * ((plus_di - minus_di).abs() / di_sum.replace(0, np.nan))
    return dx.ewm(alpha=1 / period, min_periods=period, adjust=False).mean().fillna(20.0)


def calculate_adx(df: pd.DataFrame, length: int = 14) -> float:
    if df.empty or len(df) < length + 5:
        return 20.0
    if "adx" in df.columns and not pd.isna(df["adx"].iloc[-1]):
        return float(df["adx"].iloc[-1])
    adx_s = calculate_adx_series(df, period=length)
    val = adx_s.iloc[-1]
    return float(val) if not pd.isna(val) else 20.0


def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def calculate_ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def calculate_rolling_vp(df: pd.DataFrame, value_area_pct: float = 0.70, window: int = 120) -> dict:
    if df.empty or len(df) < 5:
        return {"vah": 0, "poc": 0, "val": 0}
    df = df.iloc[-window:] if len(df) > window else df
    price_min = df["low"].min()
    price_max = df["high"].max()
    if price_max == price_min:
        p = round_price(price_max)
        return {"vah": p, "poc": p, "val": p}

    price_range = float(price_max) - float(price_min)
    tick = max(float(price_min) * 0.0003, 1e-8)
    n_bins = max(30, min(100, int(price_range / tick)))
    bins = np.linspace(price_min, price_max, n_bins + 1)
    lows = df["low"].values
    highs = df["high"].values
    vols = df["volume"].values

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

    poc_idx = int(np.argmax(vol_profile))
    poc_price = (bins[poc_idx] + bins[poc_idx + 1]) / 2
    total_vol = vol_profile.sum()
    if total_vol <= 0:
        p = round_price(price_max)
        return {"vah": p, "poc": p, "val": p}

    target_vol = total_vol * value_area_pct
    current_vol = vol_profile[poc_idx]
    left_idx, right_idx = poc_idx, poc_idx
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

    max_bin_vol = float(vol_profile.max()) if len(vol_profile) > 0 else 1.0
    histogram = []
    for idx_b in range(len(vol_profile)):
        mid_p = (bins[idx_b] + bins[idx_b + 1]) / 2.0
        v_b = float(vol_profile[idx_b])
        histogram.append({
            "price": round_price(mid_p),
            "pct": round(v_b / max_bin_vol, 4) if max_bin_vol > 0 else 0.0,
            "in_va": bool(left_idx <= idx_b <= right_idx),
            "is_poc": bool(idx_b == poc_idx),
        })

    return {
        "vah": round_price(vah_price),
        "poc": round_price(poc_price),
        "val": round_price(val_price),
        "histogram": histogram,
    }


def detect_fvg_gaps(df: pd.DataFrame, max_gaps: int = 6) -> list:
    if df.empty or len(df) < 5:
        return []
    fvg_list = []
    n = len(df)
    for i in range(2, n):
        t_curr = int(df["timestamp"].iloc[i]) if "timestamp" in df.columns else int(df.index[i])
        h_curr, l_curr = float(df["high"].iloc[i]), float(df["low"].iloc[i])
        h_prev2, l_prev2 = float(df["high"].iloc[i - 2]), float(df["low"].iloc[i - 2])

        if l_curr > h_prev2:
            gap_bottom, gap_top = h_prev2, l_curr
            filled = any(float(df["low"].iloc[k]) <= gap_bottom for k in range(i + 1, n))
            if not filled:
                fvg_list.append({"type": "bullish", "time": t_curr, "bottom": round_price(gap_bottom), "top": round_price(gap_top)})
        elif h_curr < l_prev2:
            gap_bottom, gap_top = h_curr, l_prev2
            filled = any(float(df["high"].iloc[k]) >= gap_top for k in range(i + 1, n))
            if not filled:
                fvg_list.append({"type": "bearish", "time": t_curr, "bottom": round_price(gap_bottom), "top": round_price(gap_top)})
    return fvg_list[-max_gaps:]


def detect_rsi_divergence(df: pd.DataFrame, lookback: int = 35) -> dict:
    if df.empty or len(df) < 20:
        return {"type": "none", "score": 0, "detail": "數據不足"}
    lows = df["low"].values
    highs = df["high"].values
    rsi = df["rsi"].values if "rsi" in df.columns else calculate_rsi(df["close"], 14).values
    if np.all(np.isnan(rsi)):
        return {"type": "none", "score": 0, "detail": "RSI 計算中"}

    n = len(df)
    start_idx = max(2, n - lookback)
    swing_lows, swing_highs = [], []
    for i in range(start_idx, n - 2):
        if np.isnan(rsi[i]):
            continue
        if lows[i] <= lows[i - 1] and lows[i] <= lows[i - 2] and lows[i] <= lows[i + 1] and lows[i] <= lows[i + 2]:
            swing_lows.append((i, lows[i], rsi[i]))
        if highs[i] >= highs[i - 1] and highs[i] >= highs[i - 2] and highs[i] >= highs[i + 1] and highs[i] >= highs[i + 2]:
            swing_highs.append((i, highs[i], rsi[i]))

    if len(swing_lows) >= 2:
        last_low, prev_low = swing_lows[-1], swing_lows[-2]
        if (last_low[0] - prev_low[0]) >= 4 and (n - 1 - last_low[0]) <= 18 and last_low[2] <= 45:
            if last_low[1] < prev_low[1] * 0.9980 and last_low[2] > prev_low[2] + 2.0:
                return {
                    "type": "bullish",
                    "score": 22,
                    "detail": f"Swing 底背離 ({round_price(last_low[1])} < {round_price(prev_low[1])} | RSI:{round(last_low[2],1)})",
                }

    if len(swing_highs) >= 2:
        last_high, prev_high = swing_highs[-1], swing_highs[-2]
        if (last_high[0] - prev_high[0]) >= 4 and (n - 1 - last_high[0]) <= 18 and last_high[2] >= 55:
            if last_high[1] > prev_high[1] * 1.0020 and last_high[2] < prev_high[2] - 2.0:
                return {
                    "type": "bearish",
                    "score": -22,
                    "detail": f"Swing 頂背離 ({round_price(last_high[1])} > {round_price(prev_high[1])} | RSI:{round(last_high[2],1)})",
                }

    return {"type": "none", "score": 0, "detail": "無波段背離訊號"}


def analyze_vp_interaction(df: pd.DataFrame, vp: dict, bars: int = 5, level_name: str = "") -> dict:
    if df.empty or len(df) < bars or vp.get("poc", 0) == 0:
        return {"signal": "none", "score": 0, "detail": "無足夠數據"}

    recent = df.tail(bars)
    last = recent.iloc[-1]
    prev_last = recent.iloc[-2] if len(recent) >= 2 else last
    o, h, l, c = float(last["open"]), float(last["high"]), float(last["low"]), float(last["close"])
    prev_c = float(prev_last["close"])
    vah, poc, val = float(vp["vah"]), float(vp["poc"]), float(vp["val"])

    atr_series = calculate_atr(df, 14)
    curr_atr = float(atr_series.iloc[-1]) if not atr_series.empty and not pd.isna(atr_series.iloc[-1]) else (c * 0.01)
    tol = max(curr_atr * 0.35, c * 0.0015)

    body_top, body_bot = max(o, c), min(o, c)
    range_hl = max(h - l, 1e-9)
    upper_wick_ratio = (h - body_top) / range_hl
    lower_wick_ratio = (body_bot - l) / range_hl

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

        def is_vah_rejection():
            return (h >= vah - tol * 0.25) and (c <= vah) and (upper_wick_ratio >= 0.30) and (((c - l) / range_hl) <= 0.45)

        def is_val_support_hold():
            return (l <= val + tol * 0.25) and (c >= val) and ((lower_wick_ratio >= 0.20) or (c > o and (c - o) >= range_hl * 0.45))

        def is_poc_rejection():
            return (h >= poc - tol * 0.25) and (c <= poc) and (upper_wick_ratio >= 0.30) and (((c - l) / range_hl) <= 0.45)

        def is_poc_support_hold():
            return (l <= poc + tol * 0.25) and (c >= poc) and ((lower_wick_ratio >= 0.18) or (c > o and (c - o) >= range_hl * 0.40))

        has_support = False
        if is_val_support_hold():
            score += 22
            details.append(f"{prefix}VAL回踩強勢彈升(+22)")
            has_support = True
        elif is_poc_support_hold():
            score += 22
            details.append(f"{prefix}POC回踩支撐彈升(+22)")
            has_support = True

        if is_poc_rejection():
            score -= 22
            details.append(f"{prefix}POC上影線拒絕(-22)")
        elif is_vah_rejection():
            score -= 22
            details.append(f"{prefix}VAH上影線拒絕壓回(-22)")

        if not has_support:
            is_breakdown_val = (c < val - tol * 0.25) and (prev_c < val - tol * 0.10)
            is_breakout_vah = (c > vah + tol * 0.25) and (prev_c > vah + tol * 0.10)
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


def analyze_ema_trend(df: pd.DataFrame, tf_name: str = "") -> dict:
    if df.empty or len(df) < 55:
        return {"status": "數據不足", "score": 0, "ema20": 0, "ema50": 0, "ema200": 0, "relation": "unknown", "detail": f"{tf_name} 數據不足"}

    close = df["close"]
    ema20 = df["ema20"] if "ema20" in df.columns else calculate_ema(close, 20)
    ema50 = df["ema50"] if "ema50" in df.columns else calculate_ema(close, 50)
    ema200 = df["ema200"] if "ema200" in df.columns else calculate_ema(close, min(200, len(close) - 1))

    curr_ema20, curr_ema50, curr_ema200 = float(ema20.iloc[-1]), float(ema50.iloc[-1]), float(ema200.iloc[-1])
    prev_ema20, prev_ema50 = float(ema20.iloc[-2]), float(ema50.iloc[-2])
    prev5_ema20 = float(ema20.iloc[-6]) if len(ema20) >= 6 else curr_ema20
    last_close = float(close.iloc[-1])
    slope_pct = ((curr_ema20 - prev5_ema20) / prev5_ema20) * 100.0 if prev5_ema20 else 0.0

    is_bull_align = curr_ema20 > curr_ema50
    is_bear_align = curr_ema20 < curr_ema50
    golden_cross = (prev_ema20 <= prev_ema50) and (curr_ema20 > curr_ema50)
    death_cross = (prev_ema20 >= prev_ema50) and (curr_ema20 < curr_ema50)
    price_above_ema200 = last_close > curr_ema200

    if golden_cross and price_above_ema200:
        status, relation, score = "牛市金叉強攻", "golden_cross", 20
    elif golden_cross and not price_above_ema200:
        status, relation, score = "熊市反彈金叉 (防守假多)", "bear_bounce_cross", -5
    elif death_cross and not price_above_ema200:
        status, relation, score = "大熊市死叉崩跌", "death_cross", -20
    elif death_cross and price_above_ema200:
        status, relation, score = "牛市回檔死叉", "bull_pullback_cross", 5
    elif is_bull_align and price_above_ema200 and slope_pct > 0.08:
        status, relation, score = "強勢多頭 (200線上+斜率向上)", "bull_align", 18
    elif is_bull_align and not price_above_ema200:
        status, relation, score = "熊市低位震盪 (200線下)", "bear_range", 0
    elif is_bear_align and not price_above_ema200 and slope_pct < -0.08:
        status, relation, score = "強勢空頭 (200線下+斜率向下)", "bear_align", -18
    elif is_bear_align and price_above_ema200:
        status, relation, score = "牛市高位回落 (200線上)", "bull_range", 0
    else:
        status, relation, score = "均線平走 (盤整震盪)", "neutral", 0

    return {
        "status": status,
        "score": score,
        "ema20": round_price(curr_ema20),
        "ema50": round_price(curr_ema50),
        "ema200": round_price(curr_ema200),
        "relation": relation,
        "detail": f"{tf_name} EMA20:{round_price(curr_ema20)} / EMA50:{round_price(curr_ema50)}",
    }

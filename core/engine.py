import pandas as pd

from core.indicators import (
    analyze_ema_trend,
    analyze_vp_interaction,
    calculate_adx,
    calculate_atr,
    calculate_lunar_phase,
    calculate_rolling_vp,
    calculate_rsi,
    detect_rsi_divergence,
)


def evaluate_trading_state(
    df_candles: pd.DataFrame,
    df_4h: pd.DataFrame = None,
    df_daily: pd.DataFrame = None,
    cg_data: dict = None,
    long_th: int = 72,
    short_th: int = 28,
) -> dict:
    """
    多空完全對稱 AI 決策引擎 (Market Regime Switching + Deadlock-Free Guards)：
    - 趨勢態 (ADX >= 22 或 EMA 離差率 > 1.2%)：順勢動能主導，放寬 RSI 鈍化邊界，爆量同向吞沒歸類為順勢突破
    - 震盪態 (ADX < 22)：VP 邊界拒絕 + RSI 背離主導，嚴格執行超買/超賣與背離衝突防護
    """
    if df_candles.empty or len(df_candles) < 20:
        return {
            "total_score": 50,
            "mode": "NEUTRAL",
            "bias_score": 0,
            "structure_score": 0,
            "entry_score": 0,
            "details": ["數據不足"],
            "action": "HOLD",
            "raw": 0.0,
            "score_breakdown": {"ema_pts": 0.0, "vp_pts": 0.0, "rsi_pts": 0.0, "cg_pts": 0.0, "lunar_pts": 0.0, "damp_mult": 1.0, "regime": "RANGE", "adx": 20.0},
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

    c_last = float(df_candles["close"].iloc[-1])
    o_last = float(df_candles["open"].iloc[-1])
    v_last = float(df_candles["volume"].iloc[-1]) if "volume" in df_candles.columns else 0.0

    is_engulfing_bull = False
    is_engulfing_bear = False
    if len(df_candles) >= 2:
        c_prev1 = float(df_candles["close"].iloc[-2])
        o_prev1 = float(df_candles["open"].iloc[-2])
        v_prev1 = float(df_candles["volume"].iloc[-2]) if "volume" in df_candles.columns else 1.0
        is_engulfing_bull = (c_last > o_last) and (c_last >= o_prev1) and (o_last <= c_prev1 + abs(o_prev1 - c_prev1) * 0.25) and (v_last >= v_prev1 * 1.5)
        is_engulfing_bear = (c_last < o_last) and (c_last <= o_prev1) and (o_last >= c_prev1 - abs(c_prev1 - o_prev1) * 0.25) and (v_last >= v_prev1 * 1.5)

    ema20_cur = ema_current.get("ema20", c_last)
    ema50_cur = ema_current.get("ema50", c_last)
    ema_spread_pct = abs(c_last - ema50_cur) / max(1e-8, ema50_cur)

    near_val = abs(c_last - vp_data.get("val", 0)) < (c_last * 0.015) if vp_data.get("val", 0) > 0 else False
    near_poc = abs(c_last - vp_data.get("poc", 0)) < (c_last * 0.015) if vp_data.get("poc", 0) > 0 else False

    is_gold_bull_burst = is_engulfing_bull and (c_last >= ema20_cur or near_val or near_poc)
    is_gold_bear_burst = is_engulfing_bear and (c_last <= ema20_cur or near_val or near_poc)

    vol_baseline = df_candles["volume"].iloc[-20:-3].mean() if len(df_candles) >= 20 and "volume" in df_candles.columns else 0.0
    vol_recent = df_candles["volume"].iloc[-3:].mean() if len(df_candles) >= 3 and "volume" in df_candles.columns else 0.0
    is_vol_confirmed = (vol_recent > vol_baseline * 1.3) if (vol_baseline > 0) else True

    # 🎯 修復 1：大週期已同向時，爆量吞沒是「順勢突破/破位」而非逆勢反轉，避免被 REVERSAL_QUALITY_GUARD 誤殺
    is_htf_bear = (ema_4h.get("score", 0) < 0) and (ema_daily.get("score", 0) < 0)
    is_htf_bull = (ema_4h.get("score", 0) > 0) and (ema_daily.get("score", 0) > 0)

    is_bull_reversal = (not is_htf_bull) and ((has_bull_div and vp_interact.get("score", 0) >= 12 and is_vol_confirmed) or is_gold_bull_burst)
    is_bear_reversal = (not is_htf_bear) and ((has_bear_div and vp_interact.get("score", 0) <= -12 and is_vol_confirmed) or is_gold_bear_burst)

    # 核心一：前置市場狀態分流 (Regime Switching)
    is_trend_regime = (adx_val >= 22.0) or (ema_spread_pct > 0.012)

    if is_trend_regime:
        ema_raw = ema_daily.get("score", 0) * 0.50 + ema_4h.get("score", 0) * 0.30 + ema_current.get("score", 0) * 0.20
        if is_bull_reversal and ema_raw < 0:
            ema_raw *= 0.5
        elif is_bear_reversal and ema_raw > 0:
            ema_raw *= 0.5
        ema_pts = (ema_raw / 20.0) * 12.5

        vp_pts = (vp_interact.get("score", 0) / 20.0) * 10.0
        if is_gold_bull_burst:
            vp_pts += 8.0
        elif is_gold_bear_burst:
            vp_pts -= 8.0

        rsi_pts = 0.0
        if (ema_raw > 0 and rsi_div_current.get("type") == "bullish") or (ema_raw < 0 and rsi_div_current.get("type") == "bearish"):
            rsi_pts = 10.0 * (1.0 if ema_raw > 0 else -1.0)
    else:
        vp_pts = (vp_interact.get("score", 0) / 20.0) * 10.0
        if is_gold_bull_burst:
            vp_pts += 8.0
        elif is_gold_bear_burst:
            vp_pts -= 8.0

        rsi_raw = rsi_div_daily.get("score", 0) * 0.50 + rsi_div_4h.get("score", 0) * 0.30 + rsi_div_current.get("score", 0) * 0.20
        rsi_pts = (rsi_raw / 20.0) * 10.0

        ema_raw = ema_daily.get("score", 0) * 0.50 + ema_4h.get("score", 0) * 0.30 + ema_current.get("score", 0) * 0.20
        ema_pts = (ema_raw / 20.0) * 12.5

    if cg_data:
        raw_cg = (
            cg_data.get("matrix_score", 0) * 0.40
            + cg_data.get("fr_score", 0) * 0.25
            + cg_data.get("oi_score", 0) * 0.20
            + cg_data.get("cvd_score", 0) * 0.15
        )
        cg_pts = (raw_cg / 25.0) * 12.5
    else:
        cg_pts = 0.0
        ema_pts *= 1.33
        vp_pts *= 1.33
        rsi_pts *= 1.33

    # 月相僅作為純觀測輔助參考 (0% 決策權重，絕不汙染量化開倉分數)
    bar_ts = None
    if "timestamp" in df_candles.columns and not pd.isna(df_candles["timestamp"].iloc[-1]):
        bar_ts = float(df_candles["timestamp"].iloc[-1])
    elif "time" in df_candles.columns and not pd.isna(df_candles["time"].iloc[-1]):
        bar_ts = float(df_candles["time"].iloc[-1])
    lunar_data = calculate_lunar_phase(ts=bar_ts, df=df_candles)
    lunar_pts = 0.0
    lunar_data["lunar_pts"] = 0.0

    # 核心二：多空對稱軟性衰減 (向 50 中性收斂)
    raw_offset = ema_pts + rsi_pts + vp_pts + cg_pts
    damp_mult = 1.0
    if adx_val < 14.0:
        damp_mult *= 0.70
    if not is_vol_confirmed:
        damp_mult *= 0.80

    net_offset = raw_offset * damp_mult
    total_score = max(0, min(100, int(round(50.0 + net_offset))))

    mode = "TREND"
    action = "HOLD"
    if is_bull_reversal:
        mode = "REVERSAL_LONG"
    elif is_bear_reversal:
        mode = "REVERSAL_SHORT"

    if total_score >= long_th:
        action = "BUY_LONG"
    elif total_score <= short_th:
        action = "SELL_SHORT"

    # 反轉單品質分層防護 (僅針對真正的逆勢反轉單)
    is_support_hold_rev = is_bull_reversal and ("回踩" in vp_interact.get("detail", ""))
    if action == "BUY_LONG" and is_support_hold_rev and total_score < 74:
        action, mode = "HOLD", "REVERSAL_QUALITY_GUARD (回踩多單強度不足)"

    if action == "BUY_LONG" and is_bull_reversal and ema_current.get("score", 0) < -5 and total_score < 75:
        action, mode = "HOLD", "REVERSAL_QUALITY_GUARD (空頭均線下反轉多需>=75)"

    is_rejection_rev = is_bear_reversal and ("拒絕" in vp_interact.get("detail", "") or "上影" in vp_interact.get("detail", ""))
    if action == "SELL_SHORT" and is_bear_reversal and not (is_rejection_rev and ema_daily.get("score", 0) < 15):
        action, mode = "HOLD", "REVERSAL_QUALITY_GUARD (逆勢反轉空單缺乏壓力拒絕)"

    # 1. 100% 多空對稱 HTF 大週期過濾器 (只要 4H 或日線任一反向，嚴禁順勢逆大盤開倉)
    is_either_htf_bear = (ema_4h.get("score", 0) < 0) or (ema_daily.get("score", 0) < 0)
    is_either_htf_bull = (ema_4h.get("score", 0) > 0) or (ema_daily.get("score", 0) > 0)

    if is_either_htf_bear and action == "BUY_LONG" and not is_bull_reversal:
        action, mode, total_score = "HOLD", "HTF_FILTERED (4H/日線空頭攔截順勢多)", min(61, total_score)

    if is_either_htf_bull and action == "SELL_SHORT" and not is_bear_reversal:
        action, mode, total_score = "HOLD", "HTF_FILTERED (4H/日線多頭攔截順勢空)", max(39, total_score)

    # 雙大週期強烈反向時，反轉單需極高門檻 (>=85 / <=15) 防止熊市接刀或牛市摸頂
    if action == "BUY_LONG" and is_bull_reversal and is_htf_bear and total_score < 85:
        action, mode, total_score = "HOLD", "HTF_MACRO_GUARD (雙大週期空頭，反轉多需>=85)", min(61, total_score)
    if action == "SELL_SHORT" and is_bear_reversal and is_htf_bull and total_score > 15:
        action, mode, total_score = "HOLD", "HTF_MACRO_GUARD (雙大週期多頭，反轉空需<=15)", max(39, total_score)

    # 2. EMA20 均線對齊防護
    c_val = c_last
    ema20_val = ema_current.get("ema20", c_val)

    if action == "BUY_LONG" and not is_bull_reversal and c_val < ema20_val:
        action, mode, total_score = "HOLD", "EMA_ALIGN_GUARD (價在EMA20下方)", min(61, total_score)

    if action == "BUY_LONG" and is_bull_reversal and ((ema_4h.get("score", 0) < 0) or (ema_daily.get("score", 0) < 0)) and total_score < 80:
        action, mode, total_score = "HOLD", "HTF_MACRO_GUARD (大週期空頭壓制，反轉多需>=80)", min(61, total_score)

    if action == "SELL_SHORT" and not is_bear_reversal and c_val > ema20_val:
        action, mode, total_score = "HOLD", "EMA_ALIGN_GUARD (價在EMA20上方)", max(39, total_score)

    # 3. 修復 2：VP 結構支撐/壓力收復防護 (僅在實際觸發反向 VP 彈升/拒絕時攔截，不再於半路起跌段鎖死)
    val_price = float(vp_data.get("val", 0.0))
    vah_price = float(vp_data.get("vah", 0.0))
    if action == "SELL_SHORT" and val_price > 0 and c_val >= val_price and vp_interact.get("score", 0) > 0:
        action, mode, total_score = "HOLD", "VAL_RECLAIM_GUARD (VAL支撐強彈收復禁空)", max(39, total_score)
    elif action == "BUY_LONG" and vah_price > 0 and c_val <= vah_price and vp_interact.get("score", 0) < 0:
        action, mode, total_score = "HOLD", "VAH_REJECT_GUARD (VAH壓力拒絕禁多)", min(61, total_score)

    # 4. 修復 3：RSI 超買/超賣防護 (強趨勢態放寬至 18/82 避免殺死主跌/主升段，震盪態維持 30/70)
    if "rsi" not in df_candles.columns or df_candles["rsi"].empty:
        rsi_s = calculate_rsi(df_candles["close"], 14)
        rsi_val = float(rsi_s.iloc[-1]) if not rsi_s.empty and not pd.isna(rsi_s.iloc[-1]) else 50.0
    else:
        rsi_val = float(df_candles["rsi"].iloc[-1]) if not pd.isna(df_candles["rsi"].iloc[-1]) else 50.0

    rsi_low_th = 18.0 if (is_trend_regime and adx_val >= 25.0) else 30.0
    rsi_high_th = 82.0 if (is_trend_regime and adx_val >= 25.0) else 70.0

    if action == "SELL_SHORT" and rsi_val <= rsi_low_th:
        action, mode, total_score = "HOLD", f"RSI_OVERSOLD_GUARD (RSI<={int(rsi_low_th)}極端超賣)", max(39, total_score)
    elif action == "BUY_LONG" and rsi_val >= rsi_high_th:
        action, mode, total_score = "HOLD", f"RSI_OVERBOUGHT_GUARD (RSI>={int(rsi_high_th)}極端超買)", min(61, total_score)

    # 5. 過度偏離均線防護 (對稱多空 2.5 ATR)
    atr_s = calculate_atr(df_candles, 14)
    atr_val = float(atr_s.iloc[-1]) if (not atr_s.empty and not pd.isna(atr_s.iloc[-1])) else (c_val * 0.015)
    if action == "SELL_SHORT" and (ema20_val - c_val) > (2.5 * atr_val):
        action, mode, total_score = "HOLD", "OVEREXTENDED_DROP_GUARD (過度偏離EMA20)", max(39, total_score)
    elif action == "BUY_LONG" and (c_val - ema20_val) > (2.5 * atr_val):
        action, mode, total_score = "HOLD", "OVEREXTENDED_PUMP_GUARD (過度偏離EMA20)", min(61, total_score)

    # 6. 修復 4：反向強吞沒防護 (需同時為真實吞沒 + 大實體 >= 0.8 ATR，避免小死貓跳誤封 4 小時)
    lookback = min(3, len(df_candles) - 1)
    if action == "SELL_SHORT" and lookback >= 1:
        for idx in range(1, lookback + 1):
            c_c, o_c = float(df_candles["close"].iloc[-idx]), float(df_candles["open"].iloc[-idx])
            c_p, o_p = float(df_candles["close"].iloc[-(idx + 1)]), float(df_candles["open"].iloc[-(idx + 1)])
            if c_c > o_c and (c_c - o_c) >= (0.8 * atr_val) and c_c >= o_p and o_c <= c_p:
                action, mode, total_score = "HOLD", "BULLISH_ENGULFING_GUARD (近期大陽吞沒)", max(39, total_score)
                break
    elif action == "BUY_LONG" and lookback >= 1:
        for idx in range(1, lookback + 1):
            c_c, o_c = float(df_candles["close"].iloc[-idx]), float(df_candles["open"].iloc[-idx])
            c_p, o_p = float(df_candles["close"].iloc[-(idx + 1)]), float(df_candles["open"].iloc[-(idx + 1)])
            if c_c < o_c and (o_c - c_c) >= (0.8 * atr_val) and c_c <= o_p and o_c >= c_p:
                action, mode, total_score = "HOLD", "BEARISH_ENGULFING_GUARD (近期大陰吞沒)", min(61, total_score)
                break

    # 7. 震盪態背離衝突防護
    if not is_trend_regime:
        if action == "BUY_LONG" and (rsi_div_current.get("type") == "bearish" or rsi_div_4h.get("type") == "bearish"):
            action, mode, total_score = "HOLD", "RSI_BEAR_DIV_GUARD (震盪頂背離攔截)", min(61, total_score)
        elif action == "SELL_SHORT" and (rsi_div_current.get("type") == "bullish" or rsi_div_4h.get("type") == "bullish"):
            action, mode, total_score = "HOLD", "RSI_BULL_DIV_GUARD (震盪底背離攔截)", max(39, total_score)

    details = []
    if rsi_div_current.get("type") != "none":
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
        "lunar": lunar_data,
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

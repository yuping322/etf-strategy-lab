"""#29 Pure 3-Commodity Futures ETF Trend + 8% VolTarget (with optional #39a USD guard)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from etf_strategy_admission.strategy_api import (
    IntentBuildResult,
    StrategyRequest,
    make_target_portfolio,
)

from etf_strategy_lab.core_guards import (
    is_active_on_latest,
    normalize_close_wide,
    parse_trade_dates,
)


def generate_intent(request: StrategyRequest) -> IntentBuildResult:
    """Trade pure domestic commodity futures ETFs (159980/159981/159985) via MA trend + 8% VT."""
    signal = request.runtime.signal_config
    comm_codes = tuple(
        str(c).strip()
        for c in signal.get("commodity_codes", ["159980.SZ", "159981.SZ", "159985.SZ"])
    )
    ma_windows = tuple(max(2, int(w)) for w in signal.get("ma_windows", [20, 60, 120]))
    if not ma_windows:
        ma_windows = (20, 60, 120)
    vol_window = max(15, int(signal.get("vol_window", 60)))
    target_vol = max(0.02, float(signal.get("target_vol", 0.08)))
    vol_floor = max(0.02, float(signal.get("vol_floor", 0.06)))
    cash_code = str(signal.get("cash_code", "511880.SH")).strip()
    use_usd_guard = bool(signal.get("use_usd_guard", False))
    usd_guard_scale = float(np.clip(float(signal.get("usd_guard_scale", 0.60)), 0.10, 1.0))
    max_macro_staleness_days = max(1, int(signal.get("max_macro_staleness_days", 15)))
    max_macro_ffill_days = max(0, int(signal.get("max_macro_ffill_days", 5)))

    universe = request.data.universe()
    if universe.empty:
        return make_target_portfolio(
            request,
            pd.DataFrame(),
            observations=pd.DataFrame(),
            status="NO_REBALANCE",
            reason_codes=("EMPTY_UNIVERSE",),
        )

    meta_by_code = {str(row["security_code"]): row for _, row in universe.iterrows()}
    candidate_codes = [c for c in dict.fromkeys([*comm_codes, cash_code]) if c in meta_by_code]
    prices = (
        request.data.history(candidate_codes, fields=["close"])
        if candidate_codes
        else pd.DataFrame()
    )
    close_wide = normalize_close_wide(
        prices, as_of_date=request.context.as_of_date, positive_only=True
    )
    min_w = min(ma_windows)
    if close_wide.empty or len(close_wide) < max(min_w, vol_window) + 2:
        return make_target_portfolio(
            request,
            pd.DataFrame(),
            observations=pd.DataFrame(),
            status="NO_REBALANCE",
            reason_codes=("INSUFFICIENT_PRICE_HISTORY",),
        )

    close_wide = close_wide.where(close_wide > 0.0)
    rets = close_wide.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)

    # Optional #39a macro strong-USD / US-CN yield-spread widening guard (strictly lagged T-1)
    macro_mult = 1.0
    if use_usd_guard:
        try:
            macro_df = request.data.dataset("macro_bond_yield")
        except KeyError:
            macro_df = pd.DataFrame()
        if not macro_df.empty and {"trade_date", "usd_cnh"}.issubset(macro_df.columns):
            as_of_ts = parse_trade_dates(
                request.context.as_of_date, normalize=True, errors="coerce"
            )
            mdf = macro_df.copy()
            mdf["trade_date"] = parse_trade_dates(
                mdf["trade_date"], normalize=True, errors="coerce"
            )
            mdf = (
                mdf.loc[mdf["trade_date"].notna() & (mdf["trade_date"] < as_of_ts)]
                .sort_values("trade_date")
                .drop_duplicates(subset=["trade_date"], keep="last")
            )
            raw_fx = pd.to_numeric(mdf["usd_cnh"], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            valid_fx_dates = mdf.loc[raw_fx.notna() & (raw_fx > 0.0), "trade_date"]
            fx_fresh = (
                not valid_fx_dates.empty
                and int((as_of_ts - pd.Timestamp(valid_fx_dates.iloc[-1]).normalize()).days)
                <= max_macro_staleness_days
            )
            if fx_fresh:
                for col in ("usd_cnh", "us_10y", "cn_10y"):
                    if col in mdf.columns:
                        cleaned = pd.to_numeric(mdf[col], errors="coerce").replace(
                            [np.inf, -np.inf], np.nan
                        )
                        mdf[col] = (
                            cleaned.ffill(limit=max_macro_ffill_days)
                            if max_macro_ffill_days > 0
                            else cleaned
                        )
                fx = mdf["usd_cnh"].dropna()
                fx = fx[fx > 0.0]
                if len(fx) >= 61:
                    fx_now = float(fx.iloc[-1])
                    fx_prev = float(fx.iloc[-61])
                    fx_ma60 = float(fx.tail(60).mean())
                    fx_chg60 = fx_now / fx_prev - 1.0 if fx_prev > 0.0 else 0.0
                    spread_widening = False
                    if {"us_10y", "cn_10y"}.issubset(mdf.columns):
                        sp = (mdf["us_10y"] - mdf["cn_10y"]).dropna()
                        if len(sp) >= 61:
                            spread_widening = (float(sp.iloc[-1]) - float(sp.iloc[-61])) > 0.25
                    if (fx_now > fx_ma60 and fx_chg60 > 0.005) or (
                        fx_now > fx_ma60 and spread_widening
                    ):
                        macro_mult = usd_guard_scale

    raw_weights: dict[str, float] = {}
    scores: dict[str, float] = {}
    for code in comm_codes:
        if code not in meta_by_code or not is_active_on_latest(close_wide, code):
            continue
        s_px = close_wide[code].dropna()
        s_ret = rets[code].dropna().tail(vol_window)
        if len(s_px) < min_w + 1 or len(s_ret) < 15:
            continue
        votes = [
            1.0 if float(s_px.iloc[-1]) > float(s_px.tail(w).mean()) else 0.0
            for w in ma_windows
            if len(s_px) >= w
        ]
        if not votes:
            continue
        trend_score = float(np.mean(votes))
        scores[code] = trend_score
        if trend_score > 0.0:
            raw_vol = float(s_ret.std(ddof=1) * np.sqrt(243.0))
            if not math.isfinite(raw_vol):
                continue
            ann_vol = max(raw_vol, vol_floor)
            raw_weights[code] = trend_score / ann_vol

    final_weights: dict[str, float] = {}
    if raw_weights:
        w_sum = sum(raw_weights.values())
        norm_w = {c: v / w_sum for c, v in raw_weights.items()}
        sel_cols = list(norm_w.keys())
        w_vec = np.array([norm_w[c] for c in sel_cols], dtype=float)
        port_ret = rets[sel_cols].dropna().tail(vol_window)
        if len(port_ret) >= 15:
            rv = float(np.std(port_ret.to_numpy(dtype=float) @ w_vec, ddof=1) * np.sqrt(243.0))
            realized_vol = rv if math.isfinite(rv) else target_vol
        else:
            realized_vol = target_vol
        avg_vote = float(np.mean([scores[c] for c in sel_cols]))
        scale = min(1.0, (target_vol / max(realized_vol, vol_floor)) * avg_vote * macro_mult)
        for c, w in norm_w.items():
            final_weights[c] = w * scale

    idle = max(0.0, 1.0 - sum(final_weights.values()))
    cash_target = 0.0
    if cash_code in meta_by_code and is_active_on_latest(close_wide, cash_code) and idle > 1e-12:
        final_weights[cash_code] = idle
    else:
        cash_target = idle

    rows = []
    for code, w in final_weights.items():
        if w <= 1e-12:
            continue
        meta = meta_by_code[code]
        rows.append(
            {
                "security_code": code,
                "sleeve": str(meta["sleeve"]),
                "tracking_index_id": str(meta["tracking_index_id"]),
                "clone_group_id": str(meta["clone_group_id"]),
                "score_raw": float(scores.get(code, 0.0)),
                "target_weight": float(w),
            }
        )
    ranked = pd.DataFrame(rows)
    return make_target_portfolio(
        request,
        ranked,
        observations=ranked,
        rebalance_reason="pure_commodity_futures_vt",
        cash_target_weight=cash_target,
    )

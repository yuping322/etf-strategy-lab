"""W5 Ex-US Global Slow Trend (MA200) + Inverse-Vol Parity + PIT QDII Premium Guard."""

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


def _resolve_pit_qdii_premiums(
    request: StrategyRequest,
    close_wide: pd.DataFrame,
    codes: tuple[str, ...],
    *,
    dataset_name: str,
    nav_lag_sessions: int,
    max_staleness_days: int = 15,
) -> dict[str, float]:
    """Extract strictly point-in-time (T-lag / ann_date < as_of_date) QDII premium rates."""
    try:
        nav_df = request.data.dataset(dataset_name)
    except KeyError:
        return {}
    if nav_df.empty or "security_code" not in nav_df.columns:
        return {}

    date_col = (
        "trade_date"
        if "trade_date" in nav_df.columns
        else ("nav_date" if "nav_date" in nav_df.columns else None)
    )
    if date_col is None:
        return {}

    as_of_ts = parse_trade_dates(request.context.as_of_date, normalize=True, errors="coerce")
    if pd.isna(as_of_ts):
        return {}

    df = nav_df.copy()
    df[date_col] = parse_trade_dates(df[date_col], normalize=True, errors="coerce")
    df["security_code"] = df["security_code"].astype(str).str.strip()
    df = df.dropna(subset=[date_col])
    df = df.loc[df[date_col] <= as_of_ts]
    if df.empty:
        return {}

    # Strict PIT filtering: honor ann_date when populated, else enforce T-lag session cutoff.
    used_ann_date = False
    if "ann_date" in df.columns:
        df["ann_date"] = parse_trade_dates(df["ann_date"], normalize=True, errors="coerce")
        if df["ann_date"].notna().any():
            df = df.loc[df["ann_date"].notna() & (df["ann_date"] < as_of_ts)]
            used_ann_date = True
    if not used_ann_date:
        valid_dates = close_wide.index[close_wide.index <= as_of_ts]
        if len(valid_dates) <= nav_lag_sessions:
            return {}
        cutoff_ts = pd.Timestamp(valid_dates[-1 - nav_lag_sessions]).normalize()
        df = df.loc[df[date_col] <= cutoff_ts]

    if df.empty:
        return {}

    df = df.sort_values(date_col).drop_duplicates(subset=["security_code", date_col], keep="last")
    premiums: dict[str, float] = {}
    for code in codes:
        sub = df.loc[df["security_code"] == code]
        if sub.empty:
            continue
        last_row = sub.iloc[-1]
        row_dt = pd.Timestamp(last_row[date_col]).normalize()
        if int((as_of_ts - row_dt).days) > max_staleness_days:
            # Fail-closed when NAV feed is present but stale beyond cap
            premiums[code] = float("inf")
            continue
        if "premium_rate" in sub.columns and pd.notna(last_row["premium_rate"]):
            val = float(pd.to_numeric(last_row["premium_rate"], errors="coerce"))
            if math.isfinite(val):
                premiums[code] = val
                continue
        nav_col = (
            "unit_nav"
            if "unit_nav" in sub.columns
            else ("nav" if "nav" in sub.columns else None)
        )
        if nav_col is not None and pd.notna(last_row[nav_col]) and code in close_wide.columns:
            nav_val = float(pd.to_numeric(last_row[nav_col], errors="coerce"))
            if math.isfinite(nav_val) and nav_val > 0.0 and row_dt in close_wide.index:
                px_val = float(close_wide.loc[row_dt, code])
                if math.isfinite(px_val) and px_val > 0.0:
                    premiums[code] = px_val / nav_val - 1.0
    return premiums


def generate_intent(request: StrategyRequest) -> IntentBuildResult:
    """Trade non-US QDII equity ETFs via MA200 trend, inv-vol parity, and PIT premium guard."""
    signal = request.runtime.signal_config
    exus_codes = tuple(
        str(c).strip()
        for c in signal.get("exus_codes", ["513030.SH", "513520.SH", "159920.SZ"])
    )
    ma_window = max(10, int(signal.get("ma_window", 200)))
    vol_window = max(15, int(signal.get("vol_window", 60)))
    target_asset_vol = max(0.01, float(signal.get("target_asset_vol", 0.045)))
    vol_floor = max(0.02, float(signal.get("vol_floor", 0.12)))
    max_single_weight = float(np.clip(float(signal.get("max_single_weight", 0.35)), 0.05, 1.0))
    use_prem_guard = bool(signal.get("use_prem_guard", True))
    max_buy_premium = float(signal.get("max_buy_premium", 0.025))
    nav_lag_sessions = max(1, int(signal.get("nav_lag_sessions", 2)))
    max_nav_staleness_days = max(1, int(signal.get("max_nav_staleness_days", 15)))
    nav_dataset_name = str(signal.get("nav_dataset_name", "etf_qdii_nav")).strip()
    cash_code = str(signal.get("cash_code", "511880.SH")).strip()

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
    candidate_codes = [c for c in dict.fromkeys([*exus_codes, cash_code]) if c in meta_by_code]
    prices = (
        request.data.history(candidate_codes, fields=["close"])
        if candidate_codes
        else pd.DataFrame()
    )
    close_wide = normalize_close_wide(
        prices, as_of_date=request.context.as_of_date, positive_only=True
    )
    if close_wide.empty or len(close_wide) < max(ma_window, vol_window) + 1:
        return make_target_portfolio(
            request,
            pd.DataFrame(),
            observations=pd.DataFrame(),
            status="NO_REBALANCE",
            reason_codes=("INSUFFICIENT_PRICE_HISTORY",),
        )

    close_wide = close_wide.where(close_wide > 0.0)
    rets = close_wide.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    raw_close_wide = close_wide
    if use_prem_guard and candidate_codes:
        raw_prices = request.data.history(candidate_codes, fields=["close"], price_mode="raw")
        if not raw_prices.empty and {"trade_date", "security_code", "close"}.issubset(
            raw_prices.columns
        ):
            rpx = raw_prices.copy()
            rpx["trade_date"] = parse_trade_dates(
                rpx["trade_date"], normalize=True, errors="coerce"
            )
            rpx = rpx.dropna(subset=["trade_date"])
            rpx["close"] = pd.to_numeric(rpx["close"], errors="coerce")
            raw_close_wide = (
                rpx.pivot_table(
                    index="trade_date", columns="security_code", values="close", aggfunc="last"
                )
                .sort_index()
                .replace([np.inf, -np.inf], np.nan)
            )
    pit_premiums = (
        _resolve_pit_qdii_premiums(
            request,
            raw_close_wide,
            exus_codes,
            dataset_name=nav_dataset_name,
            nav_lag_sessions=nav_lag_sessions,
            max_staleness_days=max_nav_staleness_days,
        )
        if use_prem_guard
        else {}
    )

    risky_weights: dict[str, float] = {}
    scores: dict[str, float] = {}
    for code in exus_codes:
        if code not in meta_by_code or not is_active_on_latest(close_wide, code):
            continue
        s_px = close_wide[code].dropna()
        s_ret = rets[code].dropna().tail(vol_window)
        if len(s_px) < ma_window or len(s_ret) < min(15, vol_window):
            continue
        last_close = float(s_px.iloc[-1])
        ma_val = float(s_px.tail(ma_window).mean())
        ann_vol = float(s_ret.std(ddof=1) * np.sqrt(252.0))
        if not (math.isfinite(last_close) and math.isfinite(ma_val) and math.isfinite(ann_vol)):
            continue
        if ma_val <= 0.0 or ann_vol <= 0.0:
            continue

        prem = pit_premiums.get(code)
        prem_blocked = use_prem_guard and (prem is not None) and (prem > max_buy_premium)
        trend_ok = last_close > ma_val
        scores[code] = (last_close / ma_val - 1.0) if not prem_blocked else -1.0
        if trend_ok and not prem_blocked:
            w = min(max_single_weight, target_asset_vol / max(ann_vol, vol_floor))
            if math.isfinite(w) and w > 0.0:
                risky_weights[code] = float(w)

    total_risky = sum(risky_weights.values())
    if total_risky > 1.0:
        risky_weights = {c: w / total_risky for c, w in risky_weights.items()}
        total_risky = 1.0

    final_weights = dict(risky_weights)
    idle = max(0.0, 1.0 - total_risky)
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
        rebalance_reason="exus_slow_trend_premguard",
        cash_target_weight=cash_target,
    )

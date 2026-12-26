"""W4 Domestic Commodity Futures Dual-MA + Lagged OI Confirmation + 8% VolTarget."""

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

DEFAULT_OI_SYMBOL_MAP: dict[str, str] = {
    "159985.SZ": "M0",
    "159980.SZ": "CU0",
    "159981.SZ": "MA0",
}


def _resolve_oi_multipliers(
    request: StrategyRequest,
    comm_codes: tuple[str, ...],
    *,
    dataset_name: str,
    symbol_map: dict[str, str],
    oi_fast_window: int,
    oi_slow_window: int,
    no_oi_scale: float,
    missing_oi_scale: float,
    max_staleness_days: int = 15,
) -> dict[str, float]:
    """Resolve strictly T-1 lagged futures OI expansion multipliers per commodity ETF."""
    try:
        oi_df = request.data.dataset(dataset_name)
    except KeyError:
        return {code: missing_oi_scale for code in comm_codes}

    if oi_df.empty or "trade_date" not in oi_df.columns:
        return {code: missing_oi_scale for code in comm_codes}

    val_col = (
        "open_interest"
        if "open_interest" in oi_df.columns
        else ("hold" if "hold" in oi_df.columns else None)
    )
    key_col = (
        "security_code"
        if "security_code" in oi_df.columns
        else ("symbol" if "symbol" in oi_df.columns else None)
    )
    if val_col is None or key_col is None:
        return {code: missing_oi_scale for code in comm_codes}

    as_of_ts = parse_trade_dates(request.context.as_of_date, normalize=True, errors="coerce")
    if pd.isna(as_of_ts):
        return {code: missing_oi_scale for code in comm_codes}

    df = oi_df.copy()
    df["trade_date"] = parse_trade_dates(df["trade_date"], normalize=True, errors="coerce")
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    # Strict T-1 causal filter to avoid same-day futures settlement OI look-ahead.
    df = df.loc[
        df["trade_date"].notna()
        & (df["trade_date"] < as_of_ts)
        & df[val_col].notna()
        & (df[val_col] > 0.0)
    ].sort_values("trade_date")
    if df.empty:
        return {code: missing_oi_scale for code in comm_codes}

    df["_key"] = df[key_col].astype(str).str.strip()
    out: dict[str, float] = {}
    for code in comm_codes:
        mapped_sym = symbol_map.get(code, code)
        sub_df = (
            df.loc[(df["_key"] == code) | (df["_key"] == mapped_sym)]
            .drop_duplicates(subset=["trade_date"], keep="last")
            .sort_values("trade_date")
        )
        if len(sub_df) < oi_slow_window:
            out[code] = missing_oi_scale
            continue
        last_oi_dt = pd.Timestamp(sub_df["trade_date"].iloc[-1]).normalize()
        if int((as_of_ts - last_oi_dt).days) > max_staleness_days:
            out[code] = missing_oi_scale
            continue
        sub = sub_df[val_col]
        oi_fast = float(sub.tail(oi_fast_window).mean())
        oi_slow = float(sub.tail(oi_slow_window).mean())
        if not (math.isfinite(oi_fast) and math.isfinite(oi_slow)):
            out[code] = missing_oi_scale
            continue
        out[code] = 1.0 if oi_fast > oi_slow else no_oi_scale
    return out


def generate_intent(request: StrategyRequest) -> IntentBuildResult:
    """Trade domestic commodity futures ETFs via dual-MA trend, OI confirmation, and 8% VT."""
    signal = request.runtime.signal_config
    comm_codes = tuple(
        str(c).strip()
        for c in signal.get("commodity_codes", ["159985.SZ", "159980.SZ", "159981.SZ"])
    )
    ma_fast = max(5, int(signal.get("ma_fast", 40)))
    ma_slow = max(ma_fast, int(signal.get("ma_slow", 100)))
    vol_window = max(15, int(signal.get("vol_window", 40)))
    target_vol = max(0.02, float(signal.get("target_vol", 0.08)))
    vol_floor = max(0.02, float(signal.get("vol_floor", 0.12)))
    max_single_weight = float(np.clip(float(signal.get("max_single_weight", 0.35)), 0.05, 1.0))
    use_oi_confirmation = bool(signal.get("use_oi_confirmation", True))
    oi_fast_window = max(5, int(signal.get("oi_fast_window", 20)))
    oi_slow_window = max(oi_fast_window, int(signal.get("oi_slow_window", 60)))
    no_oi_scale = float(np.clip(float(signal.get("no_oi_scale", 0.50)), 0.0, 1.0))
    missing_oi_scale = float(np.clip(float(signal.get("missing_oi_scale", 1.0)), 0.0, 1.0))
    max_oi_staleness_days = max(1, int(signal.get("max_oi_staleness_days", 15)))
    oi_dataset_name = str(signal.get("oi_dataset_name", "futures_open_interest")).strip()
    raw_map = signal.get("oi_symbol_map", DEFAULT_OI_SYMBOL_MAP)
    symbol_map = (
        {str(k).strip(): str(v).strip() for k, v in raw_map.items()}
        if isinstance(raw_map, dict)
        else dict(DEFAULT_OI_SYMBOL_MAP)
    )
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
    candidate_codes = [c for c in dict.fromkeys([*comm_codes, cash_code]) if c in meta_by_code]
    prices = (
        request.data.history(candidate_codes, fields=["close"])
        if candidate_codes
        else pd.DataFrame()
    )
    close_wide = normalize_close_wide(
        prices, as_of_date=request.context.as_of_date, positive_only=True
    )
    if close_wide.empty or len(close_wide) < max(ma_slow, vol_window) + 1:
        return make_target_portfolio(
            request,
            pd.DataFrame(),
            observations=pd.DataFrame(),
            status="NO_REBALANCE",
            reason_codes=("INSUFFICIENT_PRICE_HISTORY",),
        )

    close_wide = close_wide.where(close_wide > 0.0)
    rets = close_wide.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    oi_mults = (
        _resolve_oi_multipliers(
            request,
            comm_codes,
            dataset_name=oi_dataset_name,
            symbol_map=symbol_map,
            oi_fast_window=oi_fast_window,
            oi_slow_window=oi_slow_window,
            no_oi_scale=no_oi_scale,
            missing_oi_scale=missing_oi_scale,
            max_staleness_days=max_oi_staleness_days,
        )
        if use_oi_confirmation
        else {code: 1.0 for code in comm_codes}
    )

    n_pool = max(1, len(comm_codes))
    risky_weights: dict[str, float] = {}
    scores: dict[str, float] = {}
    for code in comm_codes:
        if code not in meta_by_code or not is_active_on_latest(close_wide, code):
            continue
        s_px = close_wide[code].dropna()
        s_ret = rets[code].dropna().tail(vol_window)
        if len(s_px) < ma_slow or len(s_ret) < min(15, vol_window):
            continue
        last_close = float(s_px.iloc[-1])
        fast_val = float(s_px.tail(ma_fast).mean())
        slow_val = float(s_px.tail(ma_slow).mean())
        ann_vol = float(s_ret.std(ddof=1) * np.sqrt(252.0))
        if not (
            math.isfinite(last_close)
            and math.isfinite(fast_val)
            and math.isfinite(slow_val)
            and math.isfinite(ann_vol)
        ):
            continue
        if fast_val <= 0.0 or slow_val <= 0.0 or ann_vol <= 0.0:
            continue

        dual_trend = (last_close > fast_val) and (last_close > slow_val)
        mult = oi_mults.get(code, 1.0)
        scores[code] = mult if dual_trend else 0.0
        if dual_trend:
            w = min(max_single_weight, mult * (target_vol / max(ann_vol, vol_floor)) / n_pool)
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
        rebalance_reason="comm_futures_oi_trend",
        cash_target_weight=cash_target,
    )

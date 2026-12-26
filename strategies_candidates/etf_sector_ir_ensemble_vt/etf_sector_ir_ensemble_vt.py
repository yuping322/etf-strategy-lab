"""#21 Pure A-Share Sector Multi-Horizon IR Ensemble + Market Gate + VolTarget (no dedup)."""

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
)


def generate_intent(request: StrategyRequest) -> IntentBuildResult:
    """Rank domestic A-share sector ETFs by 40/60/120d IR with market trend gate and vol target."""
    signal = request.runtime.signal_config
    horizons = tuple(max(5, int(h)) for h in signal.get("ir_horizons", [40, 60, 120]))
    if not horizons:
        horizons = (40, 60, 120)
    top_k = max(1, int(signal.get("top_k", 3)))
    market_code = str(signal.get("market_gate_code", "510300.SH")).strip()
    market_ma_window = max(20, int(signal.get("market_ma_window", 120)))
    vol_window = max(15, int(signal.get("vol_window", 60)))
    target_vol = max(0.02, float(signal.get("target_vol", 0.12)))
    vol_floor = max(0.02, float(signal.get("vol_floor", 0.06)))
    cash_code = str(signal.get("cash_code", "511880.SH")).strip()
    max_single = float(
        np.clip(
            float(request.runtime.max_single_etf_weight)
            if request.runtime.max_single_etf_weight is not None
            else float(signal.get("max_single_weight", 0.40)),
            0.05,
            1.0,
        )
    )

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
    all_codes = list(meta_by_code.keys())
    if market_code not in all_codes:
        all_codes.append(market_code)
    prices = request.data.history(all_codes, fields=["close"])
    close_wide = normalize_close_wide(
        prices, as_of_date=request.context.as_of_date, positive_only=True
    )
    need = max(max(horizons), market_ma_window, vol_window) + 2
    if close_wide.empty or len(close_wide) < need:
        return make_target_portfolio(
            request,
            pd.DataFrame(),
            observations=pd.DataFrame(),
            status="NO_REBALANCE",
            reason_codes=("INSUFFICIENT_PRICE_HISTORY",),
        )

    close_wide = close_wide.where(close_wide > 0.0)
    rets = close_wide.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)

    # Market trend gate: CSI300 > MA(market_ma_window)
    gate_open = True
    if market_code in close_wide.columns:
        mkt_series = close_wide[market_code].dropna()
        if len(mkt_series) >= market_ma_window:
            gate_open = float(mkt_series.iloc[-1]) > float(mkt_series.tail(market_ma_window).mean())

    sector_codes = [
        c
        for c in meta_by_code
        if c not in {cash_code, market_code} and is_active_on_latest(close_wide, c)
    ]
    if not sector_codes:
        sector_codes = [
            c for c in meta_by_code if c != cash_code and is_active_on_latest(close_wide, c)
        ]

    mkt_ret = (
        rets[market_code]
        if market_code in rets.columns
        else (rets[sector_codes].mean(axis=1) if sector_codes else pd.Series(dtype=float))
    )

    scored: list[tuple[str, float, float]] = []
    for code in sector_codes:
        s_px = close_wide[code].dropna()
        if len(s_px) < max(horizons) + 1:
            continue
        ir_list: list[float] = []
        for h in horizons:
            sub_ret = (rets[code] - mkt_ret).dropna().tail(h)
            if len(sub_ret) < max(15, int(h * 0.8)):
                continue
            te = float(sub_ret.std(ddof=1))
            if not math.isfinite(te) or te <= 1e-8:
                continue
            ir_list.append(float(sub_ret.mean()) / te * np.sqrt(243.0))
        if not ir_list:
            continue
        ir_score = float(np.mean(ir_list))
        vol_series = rets[code].dropna().tail(vol_window)
        ann_vol = float(vol_series.std(ddof=1) * np.sqrt(243.0)) if len(vol_series) >= 15 else 0.25
        if math.isfinite(ir_score) and math.isfinite(ann_vol) and ann_vol > 1e-4:
            scored.append((code, ir_score, ann_vol))

    # Positive IR filter + market gate (no correlation dedup per #21_no_dedup PASS)
    positive = [item for item in scored if item[1] > 0.0]
    positive.sort(key=lambda x: (-x[1], x[0]))
    selected = positive[:top_k] if gate_open else []

    final_weights: dict[str, float] = {}
    if selected:
        inv_vols = {c: 1.0 / max(v, vol_floor) for c, _, v in selected}
        iv_sum = sum(inv_vols.values())
        base_w = {c: v / iv_sum for c, v in inv_vols.items()}
        # Estimate portfolio realized vol over trailing vol_window
        sel_cols = list(base_w.keys())
        w_vec = np.array([base_w[c] for c in sel_cols], dtype=float)
        port_ret = rets[sel_cols].dropna().tail(vol_window)
        if len(port_ret) >= 15:
            rv = float(np.std(port_ret.to_numpy(dtype=float) @ w_vec, ddof=1) * np.sqrt(243.0))
            realized_vol = rv if math.isfinite(rv) else target_vol
        else:
            realized_vol = target_vol
        scale = min(1.0, target_vol / max(realized_vol, vol_floor))
        # Respect single-ETF cap directly without re-normalizing/double-scaling risky sleeves
        final_weights = {
            c: min(max_single, bw * scale)
            for c, bw in base_w.items()
            if bw * scale > 1e-12
        }

    total_cash = max(0.0, 1.0 - sum(final_weights.values()))
    cash_target = 0.0
    if (
        cash_code in meta_by_code
        and is_active_on_latest(close_wide, cash_code)
        and total_cash > 1e-12
    ):
        final_weights[cash_code] = total_cash
    else:
        cash_target = total_cash

    score_map = {c: sc for c, sc, _ in scored}
    rows = []
    for code, weight in final_weights.items():
        if weight <= 1e-12:
            continue
        meta = meta_by_code[code]
        rows.append(
            {
                "security_code": code,
                "sleeve": str(meta["sleeve"]),
                "tracking_index_id": str(meta["tracking_index_id"]),
                "clone_group_id": str(meta["clone_group_id"]),
                "score_raw": float(score_map.get(code, 0.0)),
                "target_weight": float(weight),
            }
        )
    ranked = pd.DataFrame(rows)
    return make_target_portfolio(
        request,
        ranked,
        observations=ranked,
        rebalance_reason="sector_ir_ensemble_vt" if selected else "market_gate_defensive",
        cash_target_weight=cash_target,
    )

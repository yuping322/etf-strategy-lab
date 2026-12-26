"""Stateless volatility-regime & asymmetric defensive satellite engine (L0-L3 contract)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from etf_strategy_admission.strategy_api import (
    IntentBuildResult,
    StrategyRequest,
    make_target_portfolio,
)

from etf_strategy_lab.core_guards import parse_trade_dates


def _code_aliases(code: str) -> set[str]:
    clean = str(code).strip().upper()
    aliases = {clean}
    if clean.endswith(".XSHG"):
        aliases.add(clean[:-5] + ".SH")
    elif clean.endswith(".SH"):
        aliases.add(clean[:-3] + ".XSHG")
    elif clean.endswith(".XSHE"):
        aliases.add(clean[:-5] + ".SZ")
    elif clean.endswith(".SZ"):
        aliases.add(clean[:-3] + ".XSHE")
    return aliases


def _adj_close_series(
    mkt: pd.DataFrame,
    code: str,
    *,
    as_of_ts: pd.Timestamp | None = None,
) -> pd.Series:
    sub = mkt.loc[mkt["security_code"].astype(str).str.strip().str.upper() == code.upper()].copy()
    if sub.empty:
        return pd.Series(dtype=float)
    sub["trade_date"] = parse_trade_dates(sub["trade_date"], normalize=True, errors="coerce")
    sub = sub.dropna(subset=["trade_date"])
    if as_of_ts is not None and pd.notna(as_of_ts):
        sub = sub.loc[sub["trade_date"] <= as_of_ts]
    if sub.empty:
        return pd.Series(dtype=float)
    sub = sub.sort_values("trade_date", kind="mergesort").drop_duplicates(
        subset=["trade_date"], keep="last"
    )
    close = pd.to_numeric(sub["close"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    # StrategyDataView.prices(price_mode="hfq") already applies adj_factor and adds
    # raw_close; only multiply by adj_factor when caller supplied raw unadjusted prices.
    if "adj_factor" in sub.columns and "raw_close" not in sub.columns:
        adj = (
            pd.to_numeric(sub["adj_factor"], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(1.0)
        )
        adj = adj.where(adj > 0.0, np.nan)
        s = (close * adj).astype(float)
    else:
        s = close.astype(float)
    s.index = sub["trade_date"]
    s = s.dropna()
    return s[s > 0.0]


def generate_intent(request: StrategyRequest) -> IntentBuildResult:
    """Generate daily target weights for etf_vol_regime_convexity using PortfolioStateView."""
    sig = request.runtime.signal_config
    ref_index = str(sig.get("reference_index", "000300.XSHG"))
    caps_raw = sig.get("risky_caps", {"518880.SH": 0.35, "513100.SH": 0.30, "510880.SH": 0.18})
    caps = {str(k).strip().upper(): float(v) for k, v in dict(caps_raw).items()}
    risky_order = ["518880.SH", "510880.SH", "513100.SH"]
    risky_codes = [c for c in risky_order if c in caps] + [c for c in caps if c not in risky_order]

    bnd5 = str(sig.get("bond_5y_code", "511010.SH")).strip().upper()
    bnd10 = str(sig.get("bond_10y_code", "511260.SH")).strip().upper()
    mmf = str(sig.get("mmf_code", "511880.SH")).strip().upper()

    max_risky = float(sig.get("max_risky_weight", 0.70))
    vol_target = float(sig.get("vol_target_slot", 0.075))
    rv_calm = float(sig.get("rv_calm", 0.20))
    rv_exit = float(sig.get("rv_exit", 0.22))
    ma20_rv_floor = float(sig.get("csi_ma20_rv_floor", 0.12))
    shock_5d = float(sig.get("csi_5d_shock", -0.025))
    shock_3d = float(sig.get("csi_3d_shock", -0.020))
    stop_dd = float(sig.get("stop_drawdown", -0.055))
    max_hold = max(1, int(sig.get("max_hold_sessions", 40)))
    rv_gold_cap = float(sig.get("rv_gold_cap", 0.21))
    rv_eq_cap = float(sig.get("rv_eq_cap", 0.22))
    bond_hyst = float(sig.get("bond_ma_hysteresis", 0.005))
    drift_tol = float(sig.get("no_rebalance_drift_tol", 0.015))

    as_of_ts = parse_trade_dates(request.context.as_of_date, normalize=True, errors="coerce")

    try:
        idx_df = request.data.dataset("index_market_daily")
    except KeyError:
        return make_target_portfolio(
            request,
            pd.DataFrame(),
            status="DATA_BLOCKED",
            reason_codes=("INDEX_MARKET_DATA_REQUIRED",),
        )
    mkt_df = request.data.prices(price_mode="hfq")
    if mkt_df is None or mkt_df.empty:
        return make_target_portfolio(
            request,
            pd.DataFrame(),
            status="DATA_BLOCKED",
            reason_codes=("ETF_MARKET_DATA_REQUIRED",),
        )

    idx_sub = idx_df.loc[
        idx_df["security_code"].astype(str).str.strip().str.upper().isin(_code_aliases(ref_index))
    ].copy()
    if idx_sub.empty:
        return make_target_portfolio(
            request,
            pd.DataFrame(),
            status="DATA_BLOCKED",
            reason_codes=(f"MISSING_REFERENCE_INDEX:{ref_index}",),
        )
    idx_sub["trade_date"] = parse_trade_dates(
        idx_sub["trade_date"], normalize=True, errors="coerce"
    )
    idx_sub = idx_sub.dropna(subset=["trade_date"])
    if pd.notna(as_of_ts):
        idx_sub = idx_sub.loc[idx_sub["trade_date"] <= as_of_ts]
    idx_sub = idx_sub.sort_values("trade_date", kind="mergesort").drop_duplicates(
        subset=["trade_date"], keep="last"
    )
    c300 = (
        pd.to_numeric(idx_sub["close"], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .astype(float)
    )
    if len(c300) < 65 or any(px <= 0 or not math.isfinite(px) for px in c300.tail(65)):
        return make_target_portfolio(
            request,
            pd.DataFrame(),
            status="NO_REBALANCE",
            reason_codes=("INSUFFICIENT_INDEX_HISTORY",),
        )

    r1_300 = c300.pct_change(fill_method=None).dropna()
    v300 = float(r1_300.tail(20).std() * math.sqrt(252.0))
    r3_val = float(c300.iloc[-1] / c300.iloc[-4] - 1.0)
    r5_val = float(c300.iloc[-1] / c300.iloc[-6] - 1.0)
    ma20_300 = float(c300.tail(20).mean())
    ma60_300 = float(c300.tail(60).mean())
    c300_now = float(c300.iloc[-1])
    latest_mkt_dt = (
        pd.Timestamp(idx_sub["trade_date"].iloc[-1]).normalize()
        if not idx_sub.empty
        else as_of_ts
    )

    csi_below_ma60 = c300_now < ma60_300
    csi_below_ma20 = c300_now < ma20_300
    csi_ma20_stress = csi_below_ma20 and (v300 > ma20_rv_floor)
    is_shock = (r5_val <= shock_5d) or (r3_val <= shock_3d) or (v300 > rv_exit)
    is_crisis = is_shock or (csi_below_ma60 and (v300 > rv_calm * 0.85))

    universe = request.data.universe()
    meta_by_code = {
        str(row["security_code"]).strip().upper(): row for _, row in universe.iterrows()
    }
    if bnd5 not in meta_by_code and mmf not in meta_by_code:
        return make_target_portfolio(
            request,
            pd.DataFrame(),
            status="NO_REBALANCE",
            reason_codes=("MISSING_DEFENSIVE_BENCHMARK_ETF",),
        )

    p_state = request.portfolio_state
    raw_positions = p_state.positions if p_state is not None else {}
    positions = {str(k).strip().upper(): v for k, v in raw_positions.items()}
    total_nav = float(p_state.nav) if (p_state is not None and p_state.nav > 0) else 1.0

    # Evaluate risky sleeves
    target_w: dict[str, float] = {}
    state_changed = False

    for code in risky_codes:
        if code not in meta_by_code:
            continue
        px = _adj_close_series(mkt_df, code, as_of_ts=as_of_ts)
        if len(px) < 120:
            continue
        is_latest_active = pd.isna(latest_mkt_dt) or (pd.Timestamp(px.index[-1]) == latest_mkt_dt)
        p_now = float(px.iloc[-1])
        ma60 = float(px.tail(60).mean())
        ma120 = float(px.tail(120).mean())
        px_pos = px.where(px > 0.0)
        va = float(
            px_pos.pct_change(fill_method=None)
            .replace([float("inf"), float("-inf")], float("nan"))
            .dropna()
            .tail(20)
            .std()
            * math.sqrt(252.0)
        )
        if not all(math.isfinite(x) and x > 0 for x in (p_now, ma60, ma120)) or not math.isfinite(
            va
        ):
            continue

        pos = positions.get(code)
        holding = pos is not None and pos.shares > 0
        is_gold = code == "518880.SH"
        is_div = code == "510880.SH"

        if holding:
            assert pos is not None
            held_days = max(0, int(pos.holding_sessions)) + 1
            peak_px = float(px.tail(min(len(px), held_days + 1)).max())
            dd = p_now / max(peak_px, 1e-9) - 1.0
            if is_gold:
                veto = (va > rv_gold_cap + 0.03) or is_shock
            elif is_div:
                veto = is_crisis or csi_ma20_stress or csi_below_ma20
            else:
                veto = is_crisis or csi_ma20_stress
            if dd <= stop_dd or veto or held_days >= max_hold:
                state_changed = True
                continue
            cur_w = float(pos.weight) if pos.weight > 0 else float(pos.market_value) / total_nav
            target_w[code] = min(caps[code], max(0.0, cur_w))
        elif (not is_shock) and is_latest_active:
            if is_gold:
                ok = (p_now > ma60) and (p_now > ma120) and (va <= rv_gold_cap)
            elif is_div:
                ok = (
                    (p_now > ma60)
                    and (p_now > ma120)
                    and (not is_crisis)
                    and (not csi_ma20_stress)
                    and (not csi_below_ma20)
                    and (v300 <= rv_calm)
                    and (va <= rv_eq_cap)
                )
            else:
                ok = (
                    (p_now > ma60)
                    and (p_now > ma120)
                    and (not is_crisis)
                    and (not csi_ma20_stress)
                    and (v300 <= rv_calm)
                    and (va <= rv_eq_cap)
                )
            if ok:
                rem_budget = max(0.0, max_risky - sum(target_w.values()))
                alloc = min(caps[code], vol_target / max(va, 0.10), rem_budget)
                if alloc >= 0.05:
                    target_w[code] = alloc
                    state_changed = True

    risky_sum = sum(target_w.values())
    if risky_sum > max_risky and risky_sum > 0:
        scale = max_risky / risky_sum
        target_w = {k: v * scale for k, v in target_w.items()}
        risky_sum = max_risky

    # Hysteresis-protected PIT defensive leg (10Y -> 5Y -> MMF)
    rem_def = max(0.0, 1.0 - risky_sum)
    cur_def = next(
        (d for d in (bnd10, bnd5, mmf) if d in positions and positions[d].shares > 0),
        bnd5,
    )
    px10 = (
        _adj_close_series(mkt_df, bnd10, as_of_ts=as_of_ts)
        if bnd10 in meta_by_code
        else pd.Series(dtype=float)
    )
    px5 = (
        _adj_close_series(mkt_df, bnd5, as_of_ts=as_of_ts)
        if bnd5 in meta_by_code
        else pd.Series(dtype=float)
    )
    has_10y = (bnd10 in meta_by_code) and (len(px10) >= 120)
    has_5y = (bnd5 in meta_by_code) and (len(px5) >= 120)

    if has_10y:
        p10, m10 = float(px10.iloc[-1]), float(px10.tail(120).mean())
        p5, m5 = (float(px5.iloc[-1]), float(px5.tail(120).mean())) if has_5y else (1.0, 1.0)
        if cur_def == bnd10:
            def_code = (
                bnd10
                if p10 >= m10 * (1.0 - bond_hyst)
                else (bnd5 if (has_5y and p5 >= m5) else mmf)
            )
        elif cur_def == bnd5:
            def_code = (
                bnd10
                if p10 >= m10 * (1.0 + bond_hyst)
                else (mmf if (has_5y and p5 < m5 * (1.0 - bond_hyst)) else bnd5)
            )
        else:
            def_code = (
                bnd10
                if p10 >= m10 * (1.0 + bond_hyst)
                else (bnd5 if (has_5y and p5 >= m5 * (1.0 + bond_hyst)) else mmf)
            )
    else:
        p5, m5 = (float(px5.iloc[-1]), float(px5.tail(120).mean())) if has_5y else (1.0, 1.0)
        if cur_def != mmf:
            def_code = mmf if (has_5y and p5 < m5 * (1.0 - bond_hyst)) else bnd5
        else:
            def_code = bnd5 if ((not has_5y) or (p5 >= m5 * (1.0 + bond_hyst))) else mmf

    if def_code not in meta_by_code:
        def_code = bnd5 if bnd5 in meta_by_code else mmf

    if rem_def > 1e-6 and def_code in meta_by_code:
        target_w[def_code] = target_w.get(def_code, 0.0) + rem_def

    tot_w = sum(target_w.values())
    if tot_w > 0:
        target_w = {k: v / tot_w for k, v in target_w.items()}

    gate_state = "RISK_OFF" if risky_sum < 1e-6 else "RISK_ON"
    obs = pd.DataFrame(
        [
            {
                "security_code": def_code,
                "gate_state": gate_state,
                "csi300_rv20": round(v300, 4),
                "csi300_r5": round(r5_val, 4),
                "csi300_r3": round(r3_val, 4),
                "is_shock": bool(is_shock),
                "is_crisis": bool(is_crisis),
                "risky_weight": round(risky_sum, 4),
            }
        ]
    )

    if p_state is not None and positions and not state_changed:
        cur_weights = {
            c: (float(p.weight) if p.weight > 0 else float(p.market_value) / total_nav)
            for c, p in positions.items()
            if p.shares > 0
        }
        all_codes = set(cur_weights) | set(target_w)
        if set(cur_weights) == set(target_w) and all(
            abs(cur_weights.get(c, 0.0) - target_w.get(c, 0.0)) <= drift_tol for c in all_codes
        ):
            return make_target_portfolio(
                request,
                pd.DataFrame(),
                observations=obs,
                status="NO_REBALANCE",
                reason_codes=("HOLDING_WITHIN_DRIFT_TOLERANCE",),
            )

    rows = []
    for code, weight in sorted(target_w.items()):
        if weight <= 1e-6 or code not in meta_by_code:
            continue
        meta = meta_by_code[code]
        rows.append(
            {
                "security_code": code,
                "sleeve": meta["sleeve"],
                "tracking_index_id": meta["tracking_index_id"],
                "clone_group_id": meta["clone_group_id"],
                "score_raw": round(weight, 6),
                "target_weight": round(weight, 6),
                "gate_state": gate_state,
            }
        )
    target_df = pd.DataFrame(rows)
    if not target_df.empty:
        target_df["target_weight"] = target_df["target_weight"] / target_df["target_weight"].sum()
    return make_target_portfolio(
        request,
        target_df,
        observations=obs,
        rebalance_reason="vol_regime_convexity_rebalance",
    )

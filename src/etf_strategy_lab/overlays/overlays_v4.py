"""Round 1-4 validated portfolio overlays, execution guards, and meta-allocators.

All functions in this module are strictly point-in-time (PIT) safe and operate
only on data known at or before the decision timestamp. Adding this module
preserves all existing strategies, combos, and legacy enhancement functions.

Included PASS components:
- ``compute_pca_absorption_hysteresis_scale`` (#38): low-frequency hysteresis
  eigenvalue Absorption Ratio (K=3, 60d cov, 252d z-score, >+1.5 -> 50%,
  <+0.3 -> 100%, weekly evaluation) systemic risk damper.
- ``apply_crowding_cap_overlay`` (#10): cross-engine lookthrough crowding cap
  (default 0.65 on tailwind buckets) + portfolio vol target + correlation spike
  circuit breaker.
- ``apply_qdii_premium_guard_filter`` (#24): strictly PIT ``ann_date``-gated
  QDII IOPV premium skip/halve execution plugin (>2% skip buys to cash/MMF).
- ``compute_capped_hrp_meta_weights`` (#40A / #40B / A1-A2 / B2 / B4):
  zero-leverage causal meta-allocator supporting capped HRP with drawdown
  penalty, inverse-correlation weighting, and low-vol group caps.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from etf_strategy_admission.portfolio.enhancements import compute_hrp_weights

from etf_strategy_lab.core_guards import (
    coerce_finite_float,
    coerce_finite_int,
    ensure_unique_columns,
    normalize_time_frame,
    project_capped_simplex,
)


@dataclass(frozen=True)
class PcaHysteresisResult:
    """Output of the #38 low-frequency hysteresis PCA Absorption Ratio overlay."""

    exposure_scale: float
    in_stress: bool
    ar_latest: float | None
    ar_zscore: float | None
    n_assets_used: int


def compute_pca_absorption_hysteresis_scale(
    returns_df: pd.DataFrame,
    *,
    prev_in_stress: bool = False,
    cov_window: int = 60,
    z_window: int = 252,
    n_eigs: int = 3,
    enter_z: float = 1.5,
    exit_z: float = 0.3,
    stress_scale: float = 0.50,
    min_assets: int = 8,
    exclude_codes: Sequence[str] = ("511880.SH",),
) -> PcaHysteresisResult:
    """Compute #38 low-frequency hysteresis PCA Absorption Ratio exposure scale.

    Evaluates the rolling ``cov_window``-day covariance top-``n_eigs`` variance
    share ``AR_t = sum(lambda_1..K) / sum(lambda_all)`` across all dynamically
    listed non-MMF ETFs, standardizes ``AR_t`` over trailing ``z_window`` days,
    and applies a hysteresis state machine:
    - If ``z > enter_z``: enter stress -> ``stress_scale`` (default 0.50).
    - If ``z < exit_z``: exit stress -> ``1.0``.
    - Otherwise: hold ``prev_in_stress`` state to eliminate whipsaw turnover.
    """
    cov_win = coerce_finite_int(cov_window, "cov_window", min_value=2)
    z_win = coerce_finite_int(z_window, "z_window", min_value=2)
    k_eigs = coerce_finite_int(n_eigs, "n_eigs", min_value=1)
    min_n = coerce_finite_int(min_assets, "min_assets", min_value=2)
    enter_thresh = coerce_finite_float(enter_z, "enter_z")
    exit_thresh = coerce_finite_float(exit_z, "exit_z")
    if enter_thresh < exit_thresh:
        raise ValueError(
            f"enter_z ({enter_thresh}) must be >= exit_z ({exit_thresh})"
        )
    s_scale = coerce_finite_float(
        stress_scale, "stress_scale", min_value=0.0, max_value=1.0
    )

    if returns_df.empty:
        return PcaHysteresisResult(
            exposure_scale=s_scale if prev_in_stress else 1.0,
            in_stress=bool(prev_in_stress),
            ar_latest=None,
            ar_zscore=None,
            n_assets_used=0,
        )

    ensure_unique_columns(returns_df, "returns_df")
    norm_df = normalize_time_frame(returns_df)
    excl = set(exclude_codes)
    keep_cols = [c for c in norm_df.columns if str(c) not in excl]
    if len(keep_cols) < min_n:
        return PcaHysteresisResult(
            exposure_scale=s_scale if prev_in_stress else 1.0,
            in_stress=bool(prev_in_stress),
            ar_latest=None,
            ar_zscore=None,
            n_assets_used=len(keep_cols),
        )

    need_rows = cov_win + z_win
    tail = norm_df[keep_cols].tail(need_rows + 5)
    if len(tail) < need_rows:
        return PcaHysteresisResult(
            exposure_scale=s_scale if prev_in_stress else 1.0,
            in_stress=bool(prev_in_stress),
            ar_latest=None,
            ar_zscore=None,
            n_assets_used=len(keep_cols),
        )

    min_obs = min(cov_win, max(min(15, cov_win), int(cov_win * 0.75)))
    ar_vals: list[float] = []
    last_n_assets = 0

    for idx in range(cov_win - 1, len(tail)):
        sub = (
            tail.iloc[idx - cov_win + 1 : idx + 1]
            .dropna(axis=1, thresh=min_obs)
            .fillna(0.0)
        )
        if sub.shape[1] < min_n:
            ar_vals.append(float("nan"))
            continue
        mat = sub.to_numpy(dtype=float)
        stds = np.std(mat, axis=0, ddof=1)
        valid = np.isfinite(stds) & (stds > 1e-10)
        n_valid = int(np.sum(valid))
        if n_valid < min_n:
            ar_vals.append(float("nan"))
            continue
        last_n_assets = n_valid
        cov = np.cov(mat[:, valid], rowvar=False, ddof=1)
        cov = np.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)
        cov = 0.5 * (cov + cov.T)
        eigs = np.sort(np.linalg.eigvalsh(cov))[::-1]
        pos_eigs = np.clip(eigs, 0.0, None)
        total = float(np.sum(pos_eigs))
        if total <= 1e-12:
            ar_vals.append(float("nan"))
            continue
        k = min(k_eigs, len(pos_eigs))
        ar_vals.append(float(np.sum(pos_eigs[:k]) / total))

    ar_series = pd.Series(ar_vals, dtype=float).dropna()
    if len(ar_series) < z_win:
        return PcaHysteresisResult(
            exposure_scale=s_scale if prev_in_stress else 1.0,
            in_stress=bool(prev_in_stress),
            ar_latest=float(ar_series.iloc[-1]) if not ar_series.empty else None,
            ar_zscore=None,
            n_assets_used=last_n_assets,
        )

    window_slice = ar_series.tail(z_win)
    ar_now = float(window_slice.iloc[-1])
    ar_mean = float(window_slice.mean())
    ar_std = max(1e-4, float(window_slice.std(ddof=1)))
    z_now = (ar_now - ar_mean) / ar_std

    if not math.isfinite(z_now):
        in_stress = bool(prev_in_stress)
    elif z_now > enter_thresh:
        in_stress = True
    elif z_now < exit_thresh:
        in_stress = False
    else:
        in_stress = bool(prev_in_stress)

    scale = s_scale if in_stress else 1.0
    return PcaHysteresisResult(
        exposure_scale=scale,
        in_stress=in_stress,
        ar_latest=ar_now,
        ar_zscore=float(z_now) if math.isfinite(z_now) else None,
        n_assets_used=last_n_assets,
    )


def apply_crowding_cap_overlay(
    target_weights: Mapping[str, float],
    *,
    tailwind_codes: Sequence[str] = (
        "513100.SH",
        "513500.SH",
        "518880.SH",
        "511260.SH",
        "511010.SH",
    ),
    max_tailwind_weight: float = 0.65,
    realized_ann_vol: float | None = None,
    target_vol: float | None = None,
    avg_pairwise_corr: float | None = None,
    corr_breaker_threshold: float = 0.70,
    corr_breaker_scale: float = 0.70,
    cash_code: str | None = "511880.SH",
) -> tuple[dict[str, float], float]:
    """Apply #10 lookthrough crowding cap + vol target + correlation circuit breaker.

    Returns ``(adjusted_weights, cash_weight)`` with total weight summing to 1.0
    (zero leverage). Any weight trimmed from crowded tailwind buckets or
    de-risking is parked in ``cash_code`` (or pure cash if ``cash_code`` is None).
    """
    cap_tw = coerce_finite_float(
        max_tailwind_weight, "max_tailwind_weight", min_value=0.0, max_value=1.0
    )
    corr_thresh = coerce_finite_float(
        corr_breaker_threshold, "corr_breaker_threshold", min_value=-1.0, max_value=1.0
    )
    corr_scale = coerce_finite_float(
        corr_breaker_scale, "corr_breaker_scale", min_value=0.0, max_value=1.0
    )
    tv = (
        coerce_finite_float(target_vol, "target_vol", min_value=0.0, strict_min=True)
        if target_vol is not None
        else None
    )
    rv = (
        coerce_finite_float(realized_ann_vol, "realized_ann_vol", min_value=0.0)
        if realized_ann_vol is not None
        else None
    )
    apc = (
        coerce_finite_float(
            avg_pairwise_corr, "avg_pairwise_corr", min_value=-1.0, max_value=1.0
        )
        if avg_pairwise_corr is not None
        else None
    )

    clean = {
        str(k): float(v)
        for k, v in target_weights.items()
        if not isinstance(v, bool) and math.isfinite(float(v)) and float(v) > 1e-12
    }
    if not clean:
        return ({cash_code: 1.0}, 0.0) if cash_code else ({}, 1.0)

    total_in = sum(clean.values())
    if total_in > 1.0 + 1e-12:
        clean = {k: v / total_in for k, v in clean.items()}

    # 1. Tailwind bucket crowding cap (default 0.65); never cap cash_code itself
    tw_set = {str(c) for c in tailwind_codes} - ({cash_code} if cash_code else set())
    tw_sum = sum(v for k, v in clean.items() if k in tw_set)
    if tw_sum > cap_tw + 1e-12 and tw_sum > 0.0:
        ratio = cap_tw / tw_sum
        for k in list(clean):
            if k in tw_set:
                clean[k] *= ratio

    # 2. Portfolio vol-target + correlation-spike circuit breaker
    scale = 1.0
    if tv is not None and rv is not None and rv > 1e-6:
        scale = min(scale, tv / rv)
    if apc is not None and apc > corr_thresh:
        scale = min(scale, corr_scale)

    adjusted: dict[str, float] = {}
    for k, v in clean.items():
        if cash_code and k == cash_code:
            adjusted[k] = adjusted.get(k, 0.0) + v
        else:
            adjusted[k] = adjusted.get(k, 0.0) + v * scale

    used = sum(adjusted.values())
    idle = max(0.0, 1.0 - used)
    if cash_code and idle > 1e-12:
        adjusted[cash_code] = adjusted.get(cash_code, 0.0) + idle
        idle = 0.0

    adjusted = {k: v for k, v in adjusted.items() if v > 1e-12}
    return adjusted, float(idle)


def apply_qdii_premium_guard_filter(
    target_weights: Mapping[str, float],
    pit_premium_rates: Mapping[str, float],
    *,
    current_weights: Mapping[str, float] | None = None,
    max_buy_premium: float = 0.02,
    mode: str = "skip",
    cash_code: str | None = "511880.SH",
) -> tuple[dict[str, float], list[str]]:
    """Apply #24 PIT ``ann_date``-gated QDII premium guard on new purchases.

    When an ETF's latest PIT-known IOPV premium rate exceeds ``max_buy_premium``
    (default 2.0%), any *increase* above ``current_weights[code]`` is either
    skipped (``mode="skip"``, recommended) or halved (``mode="halve"``), and the
    blocked weight is parked in ``cash_code``. Existing positions are not
    force-liquidated on premium alone.
    """
    if mode not in {"skip", "halve"}:
        raise ValueError(f"Unsupported QDII premium guard mode: {mode!r}")
    prem_cap = coerce_finite_float(max_buy_premium, "max_buy_premium", min_value=0.0)

    curr = {
        str(k): float(v)
        for k, v in (current_weights or {}).items()
        if not isinstance(v, bool) and math.isfinite(float(v))
    }
    adjusted: dict[str, float] = {}
    blocked_codes: list[str] = []
    parked = 0.0

    for raw_code, raw_w in target_weights.items():
        code = str(raw_code)
        if isinstance(raw_w, bool):
            continue
        w = float(raw_w)
        if not math.isfinite(w) or w <= 1e-12:
            continue
        prem = pit_premium_rates.get(code)
        prev_w = max(0.0, curr.get(code, 0.0))
        prem_f = (
            float(prem)
            if prem is not None and not isinstance(prem, bool)
            else float("nan")
        )
        if (
            (cash_code is None or code != cash_code)
            and not math.isnan(prem_f)
            and prem_f > prem_cap
            and w > prev_w + 1e-12
        ):
            blocked_codes.append(code)
            delta = w - prev_w
            if mode == "skip":
                kept = prev_w
                parked += delta
            else:
                kept = prev_w + 0.5 * delta
                parked += 0.5 * delta
            if kept > 1e-12:
                adjusted[code] = adjusted.get(code, 0.0) + kept
        else:
            adjusted[code] = adjusted.get(code, 0.0) + w

    if cash_code and parked > 1e-12:
        adjusted[cash_code] = adjusted.get(cash_code, 0.0) + parked

    total = sum(adjusted.values())
    if total > 1.0 + 1e-12:
        adjusted = {k: v / total for k, v in adjusted.items()}

    return {k: v for k, v in adjusted.items() if v > 1e-12}, sorted(blocked_codes)


def _inverse_correlation_weights(frame: pd.DataFrame) -> pd.Series:
    cols = list(frame.columns)
    n = len(cols)
    if n <= 1:
        return pd.Series(1.0, index=cols, dtype=float)
    mat = frame.to_numpy(dtype=float)
    stds = np.nanstd(mat, axis=0, ddof=1) if len(frame) > 1 else np.zeros(n, dtype=float)
    active_idx = [i for i in range(n) if np.isfinite(stds[i]) and stds[i] > 1e-12]
    corr = np.eye(n, dtype=float)
    if len(active_idx) >= 2:
        sub_corr = frame.iloc[:, active_idx].corr().fillna(0.0).to_numpy(dtype=float)
        sub_corr = np.clip(sub_corr, -1.0, 1.0)
        np.fill_diagonal(sub_corr, 1.0)
        for pos_i, col_i in enumerate(active_idx):
            for pos_j, col_j in enumerate(active_idx):
                corr[col_i, col_j] = sub_corr[pos_i, pos_j]
    # Lower average correlation with peers receives higher weight
    avg_corr = (corr.sum(axis=1) - 1.0) / max(1, n - 1)
    raw = np.clip(1.0 - avg_corr, 0.05, None)
    return pd.Series(raw / raw.sum(), index=cols, dtype=float)


def compute_capped_hrp_meta_weights(
    strategy_returns: pd.DataFrame,
    *,
    method: str = "hrp_dd",
    lookback: int = 120,
    dd_penalty_lambda: float = 1.5,
    single_caps: Mapping[str, float] | None = None,
    group_caps: Sequence[tuple[Sequence[str], float]] = (),
    default_max_weight: float = 1.0,
) -> pd.Series:
    """Compute #40 zero-leverage causal meta-strategy weights with hard caps.

    Supported ``method`` values:
    - ``"hrp_dd"`` (#40A / #40B): trailing ``lookback``-day HRP multiplied by
      ``exp(-dd_penalty_lambda * trailing_drawdown)``.
    - ``"inv_corr"`` (A1 / A2 V2_STEADY): inverse average pairwise correlation
      (prevents low-vol bond sleeves from dominating risk budget).
    - ``"equal"`` (B2 / B4 V2_GROWTH): zero-parameter equal weight subject to
      explicit per-engine / group caps.

    Strictly zero-leverage: output weights are non-negative and sum to 1.0
    (or <= 1.0 if caps are mathematically infeasible to sum to 1.0).
    """
    lb = coerce_finite_int(lookback, "lookback", min_value=5)
    dd_lam = coerce_finite_float(dd_penalty_lambda, "dd_penalty_lambda", min_value=0.0)
    def_max = coerce_finite_float(
        default_max_weight, "default_max_weight", min_value=0.0, max_value=1.0, strict_min=True
    )
    if method not in {"equal", "inv_corr", "hrp_dd"}:
        raise ValueError(f"Unsupported meta-allocation method: {method!r}")

    if strategy_returns.empty or strategy_returns.shape[1] == 0:
        return pd.Series(dtype=float)

    ensure_unique_columns(strategy_returns, "strategy_returns")
    norm_ret = normalize_time_frame(strategy_returns)
    tail = norm_ret.tail(lb).dropna(axis=1, how="all")
    cols = list(tail.columns)
    if not cols:
        return pd.Series(dtype=float)

    # Filter out nascent columns with < 10 finite observations when mature columns exist
    min_col_obs = min(10, lb)
    if len(tail) >= min_col_obs:
        mature_cols = [c for c in cols if int(tail[c].notna().sum()) >= min_col_obs]
        if mature_cols:
            tail = tail[mature_cols]
            cols = mature_cols

    if len(cols) == 1 or len(tail) < min_col_obs or method == "equal":
        w = pd.Series(1.0 / len(cols), index=cols, dtype=float)
    elif method == "inv_corr":
        clean = tail.dropna(how="any")
        w = _inverse_correlation_weights(clean if len(clean) >= min_col_obs else tail.fillna(0.0))
    else:
        clean = tail.dropna(how="any")
        if len(clean) < min_col_obs:
            clean = tail.fillna(0.0)
        cov = clean.cov() * 243.0
        cov = cov.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        diag_trace = float(np.trace(cov.to_numpy(dtype=float)))
        if diag_trace <= 1e-15:
            w = pd.Series(1.0 / len(cols), index=cols, dtype=float)
        else:
            try:
                w = compute_hrp_weights(cov).reindex(cols)
            except Exception:
                w = pd.Series(1.0 / len(cols), index=cols, dtype=float)
            if (
                w.isna().any()
                or not np.all(np.isfinite(w.to_numpy(dtype=float)))
                or float(w.sum()) <= 1e-12
            ):
                w = pd.Series(1.0 / len(cols), index=cols, dtype=float)
        if dd_lam > 0.0:
            cum = (1.0 + clean.clip(lower=-1.0)).cumprod()
            peak = cum.cummax()
            dd = (1.0 - cum.div(peak.where(peak > 0.0))).fillna(1.0).iloc[-1].clip(0.0, 1.0)
            pen = np.exp(-dd_lam * dd)
            w = (w * pen).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            s = float(w.sum())
            if s > 1e-12:
                w = w / s
            else:
                w = pd.Series(1.0 / len(cols), index=cols, dtype=float)

    projected = project_capped_simplex(
        w,
        single_caps=single_caps,
        group_caps=group_caps,
        default_max_weight=def_max,
    )
    return projected.reindex(strategy_returns.columns).fillna(0.0)

#!/usr/bin/env python3
"""Quantitative strategy clustering & orthogonal 3-4 core group selector.

Supports three read-only modes without modifying any existing strategy bundle:
  1. ``--mode structural``: Audits all formal (``src/etf_strategy_lab/strategies``)
     and candidate (``strategies_candidates``) strategies using their ETF
     universes and macro-bucket mappings, computing pairwise Jaccard similarity,
     tailwind crowding ratios, and hierarchical redundancy clusters.
  2. ``--mode empirical --ledgers-dir <path>``: Reads backtest NAV and holdings
     ledgers (``daily_portfolio_pnl.{parquet,csv}`` + ``holdings.{parquet,csv}``),
     computes full-sample and left-tail (10% quantile) correlation matrices,
     time-average and stress-window lookthrough holdings overlap, combined
     tailwind crowding weights, and runs ``rules.yaml`` v3-gated greedy
     orthogonal selection for 3-core and 4-core strategy groups.
  3. ``--self-check``: Runs a deterministic synthetic benchmark (4 orthogonal
     factors + 8 redundant clones) to verify clustering, tail correlation,
     lookthrough overlap, and 3-core/4-core selection end-to-end.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from etf_strategy_lab.core_guards import (
    atomic_write_text,
    coerce_finite_float,
    coerce_finite_int,
    ensure_unique_columns,
    normalize_time_frame,
    parse_trade_dates,
    project_capped_simplex,
    safe_cagr,
    safe_drawdown,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RULES_PATH = ROOT / "config" / "etf_decision_rules" / "3.0" / "rules.yaml"
DEFAULT_UNIVERSE_PATH = ROOT / "config" / "universe_memberships.yaml"
DEFAULT_CAND_UNIVERSE_PATH = (
    ROOT / "strategies_candidates" / "universe_memberships_candidates.yaml"
)
DEFAULT_BUCKETS_PATH = ROOT / "config" / "instrument_macro_buckets.yaml"

SCHEMA_VERSION = "orthogonal_core_selector/1.0"
_RETURN_STEMS = ("daily_returns", "daily_portfolio_pnl", "daily", "returns", "pnl")
_HOLDINGS_STEMS = ("holdings", "positions", "weights", "daily_holdings")
_TAILWIND_BUCKETS = frozenset({"CN_LONG_BOND", "GOLD", "US_CROSS_BORDER"})
_MACRO_BUCKET_ORDER = (
    "CN_EQUITY_BROAD",
    "CN_EQUITY_SMALL",
    "CN_EQUITY_SECTOR",
    "US_CROSS_BORDER",
    "EX_US_CROSS_BORDER",
    "GOLD",
    "COMMODITY_NON_GOLD",
    "CN_LONG_BOND",
    "CN_CASH_SHORT_BOND",
    "OTHER",
)


@dataclass(frozen=True)
class V3GateThresholds:
    """Subset of ``admission_gates_v3`` thresholds enforced for orthogonal selection."""

    time_avg_overlap_promote: float = 0.50
    stress_overlap_promote: float = 0.55
    core_stress_drawdown_threshold: float = -0.02
    crowded_bucket_max_avg_weight: float = 0.65
    max_r_squared: float = 0.45
    tail_quantile: float = 0.10
    tail_corr_promote: float = 0.35
    marginal_weight: float = 0.10
    marginal_delta_sharpe_promote: float = 0.05
    annualization_days: int = 252
    crowded_tailwind_buckets: tuple[str, ...] = (
        "CN_LONG_BOND",
        "GOLD",
        "US_CROSS_BORDER",
    )


def load_v3_thresholds(rules_path: Path | None = None) -> V3GateThresholds:
    path = rules_path or DEFAULT_RULES_PATH
    if not path.is_file():
        return V3GateThresholds()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    v3 = raw.get("admission_gates_v3", {}) if isinstance(raw, dict) else {}
    g2 = v3.get("g2_lookthrough_overlap", {}) if isinstance(v3, dict) else {}
    g3 = v3.get("g3_residual_orthogonality", {}) if isinstance(v3, dict) else {}
    tw = tuple(
        str(x)
        for x in g2.get(
            "crowded_tailwind_buckets", ("CN_LONG_BOND", "GOLD", "US_CROSS_BORDER")
        )
    )
    return V3GateThresholds(
        time_avg_overlap_promote=coerce_finite_float(
            g2.get("time_avg_overlap_promote", 0.50),
            "time_avg_overlap_promote",
            min_value=0.0,
            max_value=1.0,
        ),
        stress_overlap_promote=coerce_finite_float(
            g2.get("stress_overlap_promote", 0.55),
            "stress_overlap_promote",
            min_value=0.0,
            max_value=1.0,
        ),
        core_stress_drawdown_threshold=coerce_finite_float(
            g2.get("core_stress_drawdown_threshold", -0.02),
            "core_stress_drawdown_threshold",
            min_value=-1.0,
            max_value=0.0,
        ),
        crowded_bucket_max_avg_weight=coerce_finite_float(
            g2.get("crowded_bucket_max_avg_weight", 0.65),
            "crowded_bucket_max_avg_weight",
            min_value=0.0,
            max_value=1.0,
        ),
        max_r_squared=coerce_finite_float(
            g3.get("max_r_squared", 0.45),
            "max_r_squared",
            min_value=0.0,
            max_value=1.0,
        ),
        tail_quantile=coerce_finite_float(
            g3.get("tail_quantile", 0.10),
            "tail_quantile",
            min_value=0.01,
            max_value=0.50,
        ),
        tail_corr_promote=coerce_finite_float(
            g3.get("tail_corr_promote", 0.35),
            "tail_corr_promote",
            min_value=-1.0,
            max_value=1.0,
        ),
        marginal_weight=coerce_finite_float(
            g3.get("marginal_weight", 0.10),
            "marginal_weight",
            min_value=0.0,
            max_value=1.0,
            strict_min=True,
        ),
        marginal_delta_sharpe_promote=coerce_finite_float(
            g3.get("marginal_delta_sharpe_promote", 0.05),
            "marginal_delta_sharpe_promote",
        ),
        annualization_days=coerce_finite_int(
            g3.get("annualization_days", 252),
            "annualization_days",
            min_value=1,
        ),
        crowded_tailwind_buckets=tw,
    )


def load_macro_bucket_map(buckets_path: Path | None = None) -> dict[str, str]:
    path = buckets_path or DEFAULT_BUCKETS_PATH
    if not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    insts = raw.get("instruments", raw) if isinstance(raw, dict) else {}
    out: dict[str, str] = {}
    if isinstance(insts, dict):
        for code, meta in insts.items():
            if isinstance(meta, dict) and "macro_bucket" in meta:
                out[str(code)] = str(meta["macro_bucket"])
            elif isinstance(meta, str):
                out[str(code)] = meta
    return out


def load_all_universes(
    formal_path: Path | None = None,
    cand_path: Path | None = None,
) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for p in (
        formal_path or DEFAULT_UNIVERSE_PATH,
        cand_path or DEFAULT_CAND_UNIVERSE_PATH,
    ):
        if not p.is_file():
            continue
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        univs = raw.get("universes", {}) if isinstance(raw, dict) else {}
        if isinstance(univs, dict):
            for uid, udata in univs.items():
                if isinstance(udata, dict):
                    codes = [str(c) for c in udata.get("tradable_codes", [])]
                    out[str(uid)] = codes
    return out


def _classify_signal_archetype(strategy_id: str, family: str, desc: str) -> str:
    sid = strategy_id.lower()
    text = f"{sid} {family.lower()} {desc.lower()}"
    if any(k in sid for k in ("premium", "grid", "fear_greed")):
        return "mean_reversion_rv"
    if any(k in sid for k in ("commodity", "pure_commodity")):
        return "commodity_cta"
    if any(k in sid for k in ("cta_", "tsmom", "global_offensive")):
        return "cross_asset_trend"
    if any(k in sid for k in ("rate_curve", "zero_eq_defensive", "dividend_duration")):
        return "rates_defensive_duration"
    rp_keys = (
        "hrp",
        "all_weather",
        "risk_parity",
        "fixed_income",
        "macro_",
        "vol_managed",
        "multi_sleeve",
    )
    if any(k in sid for k in rp_keys):
        return "macro_rp_allocation"
    if any(k in sid for k in ("ashare_bab", "lowvol_max", "sector_ir", "industry_rotation")):
        return "ashare_quality_sector"
    mom_keys = ("bbi", "dual_ma", "usd_trend", "pullback", "epo")
    if "momentum" in text or "trend" in text or any(k in sid for k in mom_keys):
        return "equity_momentum_timing"
    return family or "other"


def inspect_structural_catalog(repo_root: Path | None = None) -> dict[str, Any]:
    """Inspect all 35 formal + 5 candidate strategies and cluster by overlap."""
    root = repo_root or ROOT
    universes = load_all_universes(
        root / "config" / "universe_memberships.yaml",
        root / "strategies_candidates" / "universe_memberships_candidates.yaml",
    )
    bucket_map = load_macro_bucket_map(root / "config" / "instrument_macro_buckets.yaml")

    records: list[dict[str, Any]] = []
    scan_dirs = (
        ("formal", root / "src" / "etf_strategy_lab" / "strategies"),
        ("candidate", root / "strategies_candidates"),
    )
    for tier, base_dir in scan_dirs:
        if not base_dir.is_dir():
            continue
        for child in sorted(base_dir.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            syaml = child / "strategy.yaml"
            if not syaml.is_file():
                continue
            meta = yaml.safe_load(syaml.read_text(encoding="utf-8")) or {}
            profiles_dir = child / "profiles"
            codes: set[str] = set()
            profile_names: list[str] = []
            univ_ids: list[str] = []
            if profiles_dir.is_dir():
                for pf in sorted(profiles_dir.glob("*.yaml")):
                    if "fixture" in pf.name:
                        continue
                    profile_names.append(pf.name)
                    pdata = yaml.safe_load(pf.read_text(encoding="utf-8")) or {}
                    uid = (
                        pdata.get("universe_id")
                        or pdata.get("universe")
                        or (pdata.get("params", {}) or {}).get("universe_id")
                    )
                    if uid and str(uid) in universes:
                        univ_ids.append(str(uid))
                        codes.update(universes[str(uid)])

            bucket_counts = Counter(bucket_map.get(c, "OTHER") for c in codes)
            n_codes = len(codes)
            tw_codes = sorted(
                c for c in codes if bucket_map.get(c, "OTHER") in _TAILWIND_BUCKETS
            )
            tw_ratio = float(len(tw_codes) / n_codes) if n_codes > 0 else 0.0
            family = str(meta.get("family", ""))
            desc = str(meta.get("description") or meta.get("summary") or "")
            archetype = _classify_signal_archetype(child.name, family, desc)
            records.append(
                {
                    "strategy_id": child.name,
                    "tier": tier,
                    "family": family,
                    "archetype": archetype,
                    "profiles": profile_names,
                    "universe_ids": sorted(set(univ_ids)),
                    "n_etfs": n_codes,
                    "etf_codes": sorted(codes),
                    "tailwind_etf_count": len(tw_codes),
                    "tailwind_etf_ratio": round(tw_ratio, 4),
                    "macro_buckets": dict(sorted(bucket_counts.items())),
                }
            )

    n = len(records)
    ids = [r["strategy_id"] for r in records]
    code_sets = [set(r["etf_codes"]) for r in records]

    jaccard = np.eye(n, dtype=float)
    bucket_vecs = np.zeros((n, len(_MACRO_BUCKET_ORDER)), dtype=float)
    for i, r in enumerate(records):
        for j, bname in enumerate(_MACRO_BUCKET_ORDER):
            bucket_vecs[i, j] = float(r["macro_buckets"].get(bname, 0))
        norm = float(np.linalg.norm(bucket_vecs[i]))
        if norm > 1e-12:
            bucket_vecs[i] /= norm

    bucket_cos = np.clip(bucket_vecs @ bucket_vecs.T, 0.0, 1.0)
    for i in range(n):
        for j in range(i + 1, n):
            union = len(code_sets[i] | code_sets[j])
            jac = float(len(code_sets[i] & code_sets[j]) / union) if union > 0 else 0.0
            jaccard[i, j] = jaccard[j, i] = jac

    sim_mat = 0.60 * jaccard + 0.40 * bucket_cos
    np.fill_diagonal(sim_mat, 1.0)
    dist_mat = np.clip(1.0 - sim_mat, 0.0, 1.0)
    np.fill_diagonal(dist_mat, 0.0)

    clusters_map: dict[int, list[str]] = defaultdict(list)
    if n >= 2:
        condensed = squareform(dist_mat, checks=False)
        Z = linkage(condensed, method="average")
        labels = fcluster(Z, t=0.55, criterion="distance")
        for idx, cid in enumerate(labels):
            clusters_map[int(cid)].append(ids[idx])
            records[idx]["structural_cluster_id"] = int(cid)
            peers = [j for j in range(n) if j != idx and labels[j] == cid]
            records[idx]["avg_peer_jaccard"] = (
                round(float(np.mean([jaccard[idx, j] for j in peers])), 4)
                if peers
                else 0.0
            )
    elif n == 1:
        clusters_map[1].append(ids[0])
        records[0]["structural_cluster_id"] = 1
        records[0]["avg_peer_jaccard"] = 0.0

    high_pairs: list[dict[str, Any]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if jaccard[i, j] >= 0.50:
                high_pairs.append(
                    {
                        "strategy_a": ids[i],
                        "strategy_b": ids[j],
                        "etf_jaccard": round(float(jaccard[i, j]), 4),
                        "bucket_cosine": round(float(bucket_cos[i, j]), 4),
                    }
                )
    high_pairs.sort(key=lambda x: (-x["etf_jaccard"], -x["bucket_cosine"]))

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "structural",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_strategies": n,
        "formal_count": sum(1 for r in records if r["tier"] == "formal"),
        "candidate_count": sum(1 for r in records if r["tier"] == "candidate"),
        "formal_with_tailwind_etf": sum(
            1 for r in records if r["tier"] == "formal" and r["tailwind_etf_count"] > 0
        ),
        "cluster_count": len(clusters_map),
        "clusters": {
            f"cluster_{cid}": members
            for cid, members in sorted(
                clusters_map.items(), key=lambda kv: (-len(kv[1]), kv[0])
            )
        },
        "high_overlap_pairs_ge_050": high_pairs,
        "strategies": records,
    }


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported ledger format: {path}")


def _find_first(directory: Path, stems: tuple[str, ...]) -> Path | None:
    for stem in stems:
        for ext in (".parquet", ".csv"):
            cand = directory / f"{stem}{ext}"
            if cand.is_file():
                return cand
    return None


def _extract_daily_returns(df: pd.DataFrame) -> pd.Series:
    work = df.copy()
    date_col = next(
        (c for c in ("trade_date", "date", "dt", "timestamp") if c in work.columns),
        None,
    )
    if date_col is not None:
        idx = parse_trade_dates(work[date_col], normalize=True, errors="coerce")
        work = work.set_index(idx)
    else:
        work.index = parse_trade_dates(work.index, normalize=True, errors="coerce")
    work = normalize_time_frame(work)

    for col in ("daily_return", "return", "ret", "portfolio_return"):
        if col in work.columns:
            s = pd.to_numeric(work[col], errors="coerce").dropna()
            return s[np.isfinite(s)]
    for col in ("nav", "equity", "cum_nav", "portfolio_value"):
        if col in work.columns:
            nav = pd.to_numeric(work[col], errors="coerce").dropna()
            nav = nav[np.isfinite(nav) & (nav > 0.0)]
            return nav.pct_change(fill_method=None).dropna()
    raise ValueError("Ledger missing recognized return or NAV column")


def _extract_daily_weights(holdings_df: pd.DataFrame) -> pd.DataFrame:
    """Return a Date x SecurityCode weight matrix (supports weight or market_value)."""
    if holdings_df.empty:
        return pd.DataFrame()
    work = holdings_df.copy()
    date_col = next(
        (c for c in ("trade_date", "date", "dt") if c in work.columns), None
    )
    code_col = next(
        (c for c in ("security_code", "code", "symbol", "ts_code") if c in work.columns),
        None,
    )
    w_col = next(
        (
            c
            for c in ("weight", "actual_weight", "target_weight", "market_value")
            if c in work.columns
        ),
        None,
    )
    if date_col is None or code_col is None or w_col is None:
        return pd.DataFrame()
    work["_td"] = parse_trade_dates(work[date_col], normalize=True, errors="coerce")
    work["_code"] = work[code_col].astype(str)
    work["_w"] = (
        pd.to_numeric(work[w_col], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(lower=0.0)
    )
    mat = (
        work.groupby(["_td", "_code"])["_w"]
        .sum()
        .unstack(fill_value=0.0)
        .sort_index()
    )
    row_sums = mat.sum(axis=1)
    if w_col == "market_value":
        mat = mat.div(row_sums.replace(0.0, np.nan), axis=0).fillna(0.0)
    else:
        over = row_sums > 1.0 + 1e-12
        if over.any():
            mat.loc[over] = mat.loc[over].div(row_sums.loc[over], axis=0)
    return mat


def compute_strategy_metrics(
    rets: pd.Series, *, ann_days: int = 252
) -> dict[str, float]:
    days_per_yr = coerce_finite_int(ann_days, "ann_days", min_value=1)
    clean = (
        pd.to_numeric(rets, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    if not clean.index.is_monotonic_increasing:
        clean = clean.sort_index()
    if len(clean) < 2:
        return {"cagr": 0.0, "ann_vol": 0.0, "sharpe": 0.0, "mdd": 0.0, "calmar": 0.0}
    nav = (1.0 + clean).cumprod()
    yrs = max(len(clean) / float(days_per_yr), 1e-6)
    cagr = safe_cagr(float(nav.iloc[-1]), yrs)
    vol = float(clean.std(ddof=1) * math.sqrt(days_per_yr))
    sharpe = float((clean.mean() * days_per_yr) / vol) if vol > 1e-12 else 0.0
    dd = pd.Series(
        safe_drawdown(nav.to_numpy(dtype=float)),
        index=nav.index,
        dtype=float,
    )
    mdd = float(dd.min())
    calmar = float(cagr / abs(mdd)) if mdd < -1e-9 else 0.0
    return {
        "cagr": cagr,
        "ann_vol": vol,
        "sharpe": sharpe,
        "mdd": mdd,
        "calmar": calmar,
    }


def compute_left_tail_corr(
    ret_a: pd.Series, ret_b: pd.Series, *, tail_quantile: float = 0.10
) -> float:
    q = coerce_finite_float(tail_quantile, "tail_quantile", min_value=0.01, max_value=0.50)
    aligned = (
        pd.concat([ret_a, ret_b], axis=1, join="inner")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    if len(aligned) < 20:
        return 0.0
    a = aligned.iloc[:, 0]
    b = aligned.iloc[:, 1]
    q_a = float(a.quantile(q))
    q_b = float(b.quantile(q))
    mask = (a <= q_a) | (b <= q_b)
    sub = aligned.loc[mask]
    if len(sub) < 5:
        return 0.0
    sa = float(sub.iloc[:, 0].std(ddof=1))
    sb = float(sub.iloc[:, 1].std(ddof=1))
    if sa <= 1e-12 or sb <= 1e-12:
        return 0.0
    val = float(sub.iloc[:, 0].corr(sub.iloc[:, 1]))
    return val if math.isfinite(val) else 0.0


def compute_lookthrough_overlap(
    weights_a: pd.DataFrame,
    weights_b: pd.DataFrame,
    *,
    stress_dates: pd.DatetimeIndex | None = None,
) -> float:
    if weights_a.empty or weights_b.empty:
        return 0.0
    common_dates = weights_a.index.intersection(weights_b.index)
    if stress_dates is not None:
        common_dates = common_dates.intersection(stress_dates)
    if len(common_dates) == 0:
        return 0.0
    all_cols = weights_a.columns.union(weights_b.columns)
    wa = weights_a.reindex(index=common_dates, columns=all_cols, fill_value=0.0).to_numpy(
        dtype=float
    )
    wb = weights_b.reindex(index=common_dates, columns=all_cols, fill_value=0.0).to_numpy(
        dtype=float
    )
    daily_ov = np.minimum(wa, wb).sum(axis=1)
    return float(np.mean(daily_ov))


def compute_combined_tailwind_weight(
    member_weights: Mapping[str, float],
    holdings_map: Mapping[str, pd.DataFrame],
    bucket_map: Mapping[str, str],
    tailwind_buckets: Sequence[str],
) -> float:
    """Compute time-average lookthrough weight in crowded tailwind buckets."""
    tw_set = set(str(b) for b in tailwind_buckets)
    active = [
        (m, float(w), holdings_map.get(m, pd.DataFrame()))
        for m, w in member_weights.items()
        if float(w) > 1e-12 and not holdings_map.get(m, pd.DataFrame()).empty
    ]
    if not active:
        return 0.0
    common_dates = active[0][2].index
    for _, _, df in active[1:]:
        common_dates = common_dates.intersection(df.index)
    if len(common_dates) == 0:
        return 0.0
    daily_tw = pd.Series(0.0, index=common_dates, dtype=float)
    for _, w, df in active:
        tw_cols = [c for c in df.columns if bucket_map.get(str(c), "OTHER") in tw_set]
        if tw_cols:
            daily_tw = daily_tw + w * df.reindex(common_dates)[tw_cols].sum(axis=1)
    return float(daily_tw.mean())


def compute_regression_r_squared(
    candidate: pd.Series, basis: pd.DataFrame
) -> float:
    if basis.empty or basis.shape[1] == 0:
        return 0.0
    aligned = (
        pd.concat([candidate.rename("_y"), basis], axis=1, join="inner")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    if len(aligned) < max(20, basis.shape[1] + 5):
        return 0.0
    y = aligned["_y"].to_numpy(dtype=float)
    X = aligned.drop(columns=["_y"]).to_numpy(dtype=float)
    X_aug = np.column_stack([np.ones(len(y), dtype=float), X])
    beta, *_ = np.linalg.lstsq(X_aug, y, rcond=None)
    y_hat = X_aug @ beta
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot <= 1e-15:
        return 0.0
    return float(np.clip(1.0 - ss_res / ss_tot, 0.0, 1.0))


def _inverse_correlation_weights(frame: pd.DataFrame) -> pd.Series:
    cols = list(frame.columns)
    n = len(cols)
    if n == 0:
        return pd.Series(dtype=float)
    if n == 1 or len(frame) < 2:
        return pd.Series(1.0 / n, index=cols, dtype=float)
    corr = frame.corr().fillna(0.0).to_numpy(dtype=float)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    avg_corr = (corr.sum(axis=1) - 1.0) / max(1, n - 1)
    raw = np.clip(1.0 - avg_corr, 0.05, None)
    return pd.Series(raw / raw.sum(), index=cols, dtype=float)


def _inv_vol_weights(frame: pd.DataFrame) -> pd.Series:
    cols = list(frame.columns)
    n = len(cols)
    if n == 0:
        return pd.Series(dtype=float)
    if len(frame) < 2:
        return pd.Series(1.0 / n, index=cols, dtype=float)
    vols = frame.std(ddof=1).replace(0.0, np.nan).fillna(1.0)
    inv_v = 1.0 / np.clip(vols.to_numpy(dtype=float), 1e-6, None)
    return pd.Series(inv_v / float(np.sum(inv_v)), index=cols, dtype=float)


def _stress_dates_from_returns(
    port_rets: pd.Series, drawdown_threshold: float
) -> pd.DatetimeIndex:
    if port_rets.empty:
        return pd.DatetimeIndex([])
    nav = (1.0 + port_rets.clip(lower=-1.0)).cumprod()
    dd = pd.Series(safe_drawdown(nav.to_numpy(dtype=float)), index=nav.index, dtype=float)
    mask = dd <= drawdown_threshold
    return pd.DatetimeIndex(dd.index[mask])


def select_orthogonal_groups(
    returns_df: pd.DataFrame,
    holdings_map: Mapping[str, pd.DataFrame] | None = None,
    *,
    bucket_map: Mapping[str, str] | None = None,
    thresholds: V3GateThresholds | None = None,
    target_sizes: Sequence[int] = (3, 4),
    max_single_weight: float = 0.40,
) -> dict[str, Any]:
    """Select optimal orthogonal strategy groups of size k using v3 gate rules."""
    th = thresholds or V3GateThresholds()
    cap_single = coerce_finite_float(
        max_single_weight, "max_single_weight", min_value=0.0, max_value=1.0, strict_min=True
    )
    sizes = [
        coerce_finite_int(k, "target_sizes[]", min_value=1) for k in target_sizes
    ]
    if not sizes:
        raise ValueError("target_sizes must be non-empty")

    ensure_unique_columns(returns_df, "returns_df")
    norm_df = normalize_time_frame(returns_df)
    if norm_df.empty or norm_df.shape[1] == 0:
        raise ValueError("returns_df has no strategy columns")

    hmap = {
        str(k): normalize_time_frame(v) if not v.empty else pd.DataFrame()
        for k, v in (holdings_map or {}).items()
    }
    bmap = bucket_map or {}

    # Filter out columns with insufficient finite data (< 2 observations)
    valid_cols: list[str] = []
    rejection_log: list[dict[str, Any]] = []
    for c in list(norm_df.columns):
        finite_n = int(pd.to_numeric(norm_df[c], errors="coerce").dropna().shape[0])
        if finite_n < 2:
            rejection_log.append(
                {
                    "action": "DROPPED_INSUFFICIENT_DATA",
                    "strategy_id": str(c),
                    "valid_observations": finite_n,
                }
            )
        else:
            valid_cols.append(str(c))

    if not valid_cols:
        raise ValueError("No strategy column has at least 2 finite observations")

    work_df = norm_df[valid_cols]
    n = len(valid_cols)

    metrics: dict[str, dict[str, float]] = {}
    tw_avg_weight: dict[str, float] = {}
    tw_set = set(th.crowded_tailwind_buckets)
    for c in valid_cols:
        metrics[c] = compute_strategy_metrics(
            work_df[c], ann_days=th.annualization_days
        )
        wdf = hmap.get(c, pd.DataFrame())
        if not wdf.empty:
            tw_cols = [
                code for code in wdf.columns if bmap.get(str(code), "OTHER") in tw_set
            ]
            tw_avg_weight[c] = (
                float(wdf[tw_cols].sum(axis=1).mean()) if tw_cols else 0.0
            )
        else:
            tw_avg_weight[c] = 0.0

    full_corr = work_df.corr().fillna(0.0)
    tail_corr = pd.DataFrame(np.eye(n, dtype=float), index=valid_cols, columns=valid_cols)
    overlap_mat = pd.DataFrame(np.eye(n, dtype=float), index=valid_cols, columns=valid_cols)
    for i in range(n):
        for j in range(i + 1, n):
            ci, cj = valid_cols[i], valid_cols[j]
            tc = compute_left_tail_corr(
                work_df[ci], work_df[cj], tail_quantile=th.tail_quantile
            )
            tail_corr.loc[ci, cj] = tail_corr.loc[cj, ci] = tc
            ov = compute_lookthrough_overlap(
                hmap.get(ci, pd.DataFrame()), hmap.get(cj, pd.DataFrame())
            )
            overlap_mat.loc[ci, cj] = overlap_mat.loc[cj, ci] = ov

    ranked = sorted(
        valid_cols,
        key=lambda c: (metrics[c]["sharpe"], metrics[c]["calmar"]),
        reverse=True,
    )
    selected: list[str] = [ranked[0]]
    max_k = max(sizes)

    while len(selected) < min(max_k, n):
        cur_frame = work_df[selected].dropna(how="any")
        if len(cur_frame) < 2:
            break
        cur_w = _inv_vol_weights(cur_frame)
        cur_port = (cur_frame * cur_w).sum(axis=1)
        cur_m = compute_strategy_metrics(cur_port, ann_days=th.annualization_days)
        stress_dates = _stress_dates_from_returns(
            cur_port, th.core_stress_drawdown_threshold
        )

        best_cand: str | None = None
        best_score = -1e18
        best_diag: dict[str, Any] = {}

        for cand in ranked:
            if cand in selected:
                continue
            r2 = compute_regression_r_squared(work_df[cand], work_df[selected])
            max_tc = max(float(tail_corr.loc[cand, s]) for s in selected)
            max_ov = max(float(overlap_mat.loc[cand, s]) for s in selected)
            max_stress_ov = max(
                compute_lookthrough_overlap(
                    hmap.get(cand, pd.DataFrame()),
                    hmap.get(s, pd.DataFrame()),
                    stress_dates=stress_dates,
                )
                for s in selected
            )

            trial_cols = [*selected, cand]
            trial_frame = work_df[trial_cols].dropna(how="any")
            if len(trial_frame) < 2:
                continue
            trial_w = _inv_vol_weights(trial_frame)
            trial_port = (trial_frame * trial_w).sum(axis=1)
            trial_m = compute_strategy_metrics(
                trial_port, ann_days=th.annualization_days
            )
            d_sharpe = trial_m["sharpe"] - cur_m["sharpe"]
            d_mdd = trial_m["mdd"] - cur_m["mdd"]
            combined_tw = compute_combined_tailwind_weight(
                trial_w.to_dict(), hmap, bmap, th.crowded_tailwind_buckets
            )

            reasons: list[str] = []
            if r2 > th.max_r_squared:
                reasons.append(f"r2={r2:.3f}>{th.max_r_squared:.2f}")
            if max_tc > th.tail_corr_promote:
                reasons.append(f"tail_corr={max_tc:.3f}>{th.tail_corr_promote:.2f}")
            if max_ov > th.time_avg_overlap_promote:
                reasons.append(
                    f"overlap={max_ov:.3f}>{th.time_avg_overlap_promote:.2f}"
                )
            if max_stress_ov > th.stress_overlap_promote:
                reasons.append(
                    f"stress_overlap={max_stress_ov:.3f}>{th.stress_overlap_promote:.2f}"
                )
            if combined_tw > th.crowded_bucket_max_avg_weight:
                reasons.append(
                    f"tailwind_crowding={combined_tw:.3f}>{th.crowded_bucket_max_avg_weight:.2f}"
                )
            if d_sharpe < th.marginal_delta_sharpe_promote:
                reasons.append(
                    f"delta_sharpe={d_sharpe:.3f}<{th.marginal_delta_sharpe_promote:.2f}"
                )

            if reasons:
                continue

            score = (
                2.0 * d_sharpe
                + 0.5 * (trial_m["calmar"] - cur_m["calmar"])
                - 0.3 * max_tc
                - 0.2 * max_ov
                - 0.2 * max_stress_ov
            )
            if score > best_score:
                best_score = score
                best_cand = cand
                best_diag = {
                    "strategy_id": cand,
                    "r_squared_vs_selected": round(r2, 4),
                    "max_tail_corr": round(max_tc, 4),
                    "max_lookthrough_overlap": round(max_ov, 4),
                    "max_stress_lookthrough_overlap": round(max_stress_ov, 4),
                    "combined_tailwind_weight": round(combined_tw, 4),
                    "marginal_delta_sharpe": round(d_sharpe, 4),
                    "marginal_delta_mdd": round(d_mdd, 4),
                }

        if best_cand is None:
            break
        selected.append(best_cand)
        rejection_log.append({"action": "SELECTED", **best_diag})

    for cand in ranked:
        if cand in selected:
            continue
        r2 = compute_regression_r_squared(work_df[cand], work_df[selected])
        max_tc = max(float(tail_corr.loc[cand, s]) for s in selected)
        max_ov = max(float(overlap_mat.loc[cand, s]) for s in selected)
        rejection_log.append(
            {
                "action": "ARCHIVED",
                "strategy_id": cand,
                "r_squared_vs_core": round(r2, 4),
                "max_tail_corr_vs_core": round(max_tc, 4),
                "max_lookthrough_overlap_vs_core": round(max_ov, 4),
                "standalone_sharpe": round(metrics[cand]["sharpe"], 4),
            }
        )

    groups: dict[str, Any] = {}
    for k in sizes:
        members = selected[:k]
        if not members:
            continue
        sub = work_df[members].dropna(how="any")
        w_eq = pd.Series(1.0 / len(members), index=members, dtype=float)
        w_ic = project_capped_simplex(
            _inverse_correlation_weights(sub), default_max_weight=cap_single
        )
        w_iv = project_capped_simplex(
            _inv_vol_weights(sub), default_max_weight=cap_single
        )

        port_eq = (sub * w_eq).sum(axis=1)
        port_ic = (sub * w_ic).sum(axis=1)
        port_iv = (sub * w_iv).sum(axis=1)
        m_eq = compute_strategy_metrics(port_eq, ann_days=th.annualization_days)
        m_ic = compute_strategy_metrics(port_ic, ann_days=th.annualization_days)
        m_iv = compute_strategy_metrics(port_iv, ann_days=th.annualization_days)

        grp_stress_dates = _stress_dates_from_returns(
            port_iv, th.core_stress_drawdown_threshold
        )
        pair_tail = [
            float(tail_corr.loc[members[i], members[j]])
            for i in range(len(members))
            for j in range(i + 1, len(members))
        ]
        pair_full = [
            float(full_corr.loc[members[i], members[j]])
            for i in range(len(members))
            for j in range(i + 1, len(members))
        ]
        pair_stress_ov = [
            compute_lookthrough_overlap(
                hmap.get(members[i], pd.DataFrame()),
                hmap.get(members[j], pd.DataFrame()),
                stress_dates=grp_stress_dates,
            )
            for i in range(len(members))
            for j in range(i + 1, len(members))
        ]
        comb_tw = compute_combined_tailwind_weight(
            w_iv.to_dict(), hmap, bmap, th.crowded_tailwind_buckets
        )

        groups[f"core_{k}"] = {
            "requested_size": int(k),
            "actual_size": len(members),
            "members": members,
            "inv_corr_weights": {m: round(float(w_ic[m]), 4) for m in members},
            "inv_vol_weights": {m: round(float(w_iv[m]), 4) for m in members},
            "avg_pairwise_corr": round(float(np.mean(pair_full)), 4) if pair_full else 0.0,
            "max_pairwise_tail_corr": round(float(np.max(pair_tail)), 4) if pair_tail else 0.0,
            "max_pairwise_stress_overlap": (
                round(float(np.max(pair_stress_ov)), 4) if pair_stress_ov else 0.0
            ),
            "combined_avg_tailwind_weight": round(comb_tw, 4),
            "metrics_equal_weight": {kk: round(vv, 4) for kk, vv in m_eq.items()},
            "metrics_inv_corr": {kk: round(vv, 4) for kk, vv in m_ic.items()},
            "metrics_inv_vol": {kk: round(vv, 4) for kk, vv in m_iv.items()},
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "empirical",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_strategies_evaluated": n,
        "selected_core_order": selected,
        "groups": groups,
        "standalone_metrics": {
            c: {
                **{k: round(v, 4) for k, v in metrics[c].items()},
                "avg_tailwind_weight": round(tw_avg_weight[c], 4),
            }
            for c in valid_cols
        },
        "selection_audit": rejection_log,
    }


def _make_exact_stream(
    rng: np.random.Generator, n: int, ann_sharpe: float, daily_vol: float
) -> np.ndarray:
    z = rng.standard_normal(n)
    z = (z - float(np.mean(z))) / float(np.std(z, ddof=1))
    daily_mean = (ann_sharpe / math.sqrt(252.0)) * daily_vol
    return daily_mean + daily_vol * z


def run_self_check() -> dict[str, Any]:
    """Deterministic synthetic verification: 4 orthogonal factors + 8 noisy clones."""
    rng = np.random.default_rng(42)
    n_days = 1000
    dates = pd.bdate_range("2022-01-03", periods=n_days)

    f_rates = _make_exact_stream(rng, n_days, 1.35, 0.0030)
    f_comm = _make_exact_stream(rng, n_days, 1.25, 0.0075)
    f_ashare = _make_exact_stream(rng, n_days, 1.20, 0.0095)
    f_global = _make_exact_stream(rng, n_days, 1.40, 0.0090)

    def _clone(
        base: np.ndarray, mix: np.ndarray, w: float, drag: float, noise: float
    ) -> np.ndarray:
        eps = rng.normal(0.0, noise, n_days)
        eps = eps - float(np.mean(eps))
        return w * base + (1.0 - w) * mix - drag + eps

    data = {
        "core_rates_duration": f_rates,
        "core_pure_commodity": f_comm,
        "core_ashare_quality": f_ashare,
        "core_global_trend": f_global,
        "clone_rates_rp_1": _clone(f_rates, f_global, 0.92, 0.00018, 0.0015),
        "clone_rates_rp_2": _clone(f_rates, f_ashare, 0.90, 0.00022, 0.0018),
        "clone_comm_blend_1": _clone(f_comm, f_global, 0.90, 0.00020, 0.0025),
        "clone_comm_blend_2": _clone(f_comm, f_rates, 0.88, 0.00020, 0.0025),
        "clone_ashare_mom_1": _clone(f_ashare, f_global, 0.92, 0.00025, 0.0025),
        "clone_ashare_mom_2": _clone(f_ashare, f_rates, 0.88, 0.00025, 0.0025),
        "clone_global_hrp_1": _clone(f_global, f_rates, 0.90, 0.00025, 0.0025),
        "clone_global_hrp_2": _clone(f_global, f_comm, 0.88, 0.00025, 0.0025),
    }
    ret_df = pd.DataFrame(data, index=dates)
    res = select_orthogonal_groups(ret_df, target_sizes=(3, 4))
    expected_cores = {
        "core_rates_duration",
        "core_pure_commodity",
        "core_ashare_quality",
        "core_global_trend",
    }
    selected_set = set(res["groups"]["core_4"]["members"])
    if selected_set != expected_cores:
        raise AssertionError(
            f"Self-check failed: expected {sorted(expected_cores)}, got {sorted(selected_set)}"
        )
    res["self_check_status"] = "PASS"
    return res


def discover_empirical_ledgers(
    ledgers_dir: Path,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    if not ledgers_dir.is_dir():
        raise FileNotFoundError(f"Ledgers directory not found: {ledgers_dir}")
    ret_series: dict[str, pd.Series] = {}
    holdings_map: dict[str, pd.DataFrame] = {}
    for child in sorted(ledgers_dir.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        rpath = _find_first(child, _RETURN_STEMS)
        if rpath is None:
            continue
        ret_series[child.name] = _extract_daily_returns(_read_table(rpath))
        hpath = _find_first(child, _HOLDINGS_STEMS)
        if hpath is not None:
            holdings_map[child.name] = _extract_daily_weights(_read_table(hpath))
    if not ret_series:
        raise ValueError(f"No valid strategy ledgers found under {ledgers_dir}")
    return pd.DataFrame(ret_series).sort_index(), holdings_map


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Cluster ETF strategies and select an orthogonal 3-4 core group."
    )
    parser.add_argument(
        "--mode",
        choices=("structural", "empirical"),
        default="structural",
        help="Run structural universe/bucket audit or empirical ledger selection.",
    )
    parser.add_argument(
        "--ledgers-dir",
        type=Path,
        default=None,
        help="Directory containing per-strategy backtest ledger subdirectories.",
    )
    parser.add_argument(
        "--rules",
        type=Path,
        default=DEFAULT_RULES_PATH,
        help="Path to etf_decision_rules/3.0/rules.yaml.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write strict JSON output (allow_nan=False).",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Run deterministic synthetic self-check and exit.",
    )
    args = parser.parse_args(argv)

    if args.self_check:
        result = run_self_check()
    elif args.mode == "structural":
        result = inspect_structural_catalog(ROOT)
    else:
        if args.ledgers_dir is None:
            parser.error("--ledgers-dir is required when --mode=empirical")
        ret_df, holdings_map = discover_empirical_ledgers(args.ledgers_dir)
        thresholds = load_v3_thresholds(args.rules)
        bucket_map = load_macro_bucket_map(DEFAULT_BUCKETS_PATH)
        result = select_orthogonal_groups(
            ret_df,
            holdings_map,
            bucket_map=bucket_map,
            thresholds=thresholds,
            target_sizes=(3, 4),
        )

    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output_json is not None:
        atomic_write_text(args.output_json, payload + "\n")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

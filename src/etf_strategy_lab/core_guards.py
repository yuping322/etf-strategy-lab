"""L0 shared validation, time-series normalization, and simplex projection guards.

Centralizes input coercion, finite-value enforcement, index sorting/deduplication,
unique-column checks, safe CAGR, and zero-leverage capped simplex projection so
overlays, meta-allocators, and research scripts cannot silently misbehave on
NaN/Inf/bool configs, duplicate columns, or unsorted DatetimeIndex inputs.
"""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def coerce_finite_float(
    val: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
) -> float:
    """Coerce ``val`` to a finite float, rejecting ``bool``, ``NaN``, and ``Inf``."""
    if isinstance(val, bool) or val is None:
        raise ValueError(f"{name} must be a finite float, got {val!r}")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite float, got {val!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_value is not None:
        if strict_min and out <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {out}")
        if not strict_min and out < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {out}")
    if max_value is not None and out > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {out}")
    return out


def optional_finite_float(val: Any) -> float | None:
    """Return a finite float or ``None`` (rejects ``bool``, ``NaN``, and ``Inf``)."""
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def coerce_finite_int(
    val: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Coerce ``val`` to an int, rejecting ``bool``, ``NaN``, ``Inf``, and non-integers."""
    if isinstance(val, bool) or val is None:
        raise ValueError(f"{name} must be an integer, got {val!r}")
    if isinstance(val, (int, np.integer)):
        out = int(val)
    elif isinstance(val, (float, np.floating)):
        fval = float(val)
        if not math.isfinite(fval) or not fval.is_integer():
            raise ValueError(f"{name} must be an integer, got {val!r}")
        out = int(fval)
    else:
        raise ValueError(f"{name} must be an integer, got {val!r}")
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    if max_value is not None and out > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {out}")
    return out


def ensure_unique_columns(df: pd.DataFrame, name: str = "frame") -> pd.DataFrame:
    """Reject DataFrames with duplicate column labels."""
    if df.columns.has_duplicates:
        dups = sorted({str(c) for c in df.columns[df.columns.duplicated()]})
        raise ValueError(f"{name} contains duplicate columns: {dups}")
    return df


def normalize_time_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Sort index chronologically, deduplicate timestamps (keep last), and strip Inf."""
    if df.empty:
        return df.copy()
    out = df.replace([np.inf, -np.inf], np.nan)
    if not out.index.is_monotonic_increasing:
        out = out.sort_index()
    if out.index.has_duplicates:
        out = out[~out.index.duplicated(keep="last")]
    return out


def normalize_time_series(
    series: pd.Series, *, positive_only: bool = False
) -> pd.Series:
    """Coerce to numeric, strip Inf/NaN, sort chronologically, and deduplicate index."""
    if series.empty:
        return pd.Series(dtype=float)
    out = (
        pd.to_numeric(series, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    if positive_only:
        out = out[out > 0.0]
    if not out.index.is_monotonic_increasing:
        out = out.sort_index()
    if out.index.has_duplicates:
        out = out[~out.index.duplicated(keep="last")]
    return out


def safe_cagr(terminal_nav: float, years: float) -> float:
    """Compute CAGR safely without complex/NaN errors when terminal NAV <= 0."""
    if not math.isfinite(terminal_nav) or terminal_nav <= 0.0:
        return -1.0
    yrs = max(float(years), 1e-6)
    val = float(terminal_nav ** (1.0 / yrs) - 1.0)
    return val if math.isfinite(val) else -1.0


def project_capped_simplex(
    raw_weights: pd.Series,
    *,
    single_caps: Mapping[str, float] | None = None,
    group_caps: Sequence[tuple[Sequence[str], float]] = (),
    default_max_weight: float = 1.0,
    max_iter: int = 40,
) -> pd.Series:
    """Zero-leverage iterative projection onto single-asset and group weight caps.

    Guarantees ``0 <= w_i <= single_cap_i``, ``sum_{i in g} w_i <= group_cap_g``,
    and ``sum(w) <= 1.0`` (equals 1.0 whenever caps are mathematically feasible).
    """
    cols = list(raw_weights.index)
    if not cols:
        return pd.Series(dtype=float)

    def_cap = coerce_finite_float(
        default_max_weight, "default_max_weight", min_value=0.0, max_value=1.0, strict_min=True
    )
    caps: dict[str, float] = {}
    for c in cols:
        if single_caps is not None and c in single_caps:
            sc = coerce_finite_float(
                single_caps[c], f"single_caps[{c!r}]", min_value=0.0, max_value=1.0
            )
            caps[c] = min(def_cap, sc)
        else:
            caps[c] = def_cap

    validated_groups: list[tuple[list[int], float]] = []
    col_to_idx = {c: i for i, c in enumerate(cols)}
    for g_idx, (grp_members, g_cap_raw) in enumerate(group_caps):
        g_cap = coerce_finite_float(
            g_cap_raw, f"group_caps[{g_idx}]", min_value=0.0, max_value=1.0
        )
        idxs = [col_to_idx[m] for m in grp_members if m in col_to_idx]
        if idxs:
            validated_groups.append((idxs, g_cap))

    vals = (
        raw_weights.reindex(cols)
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    vals = np.maximum(vals, 0.0)
    s0 = float(vals.sum())
    if s0 > 1e-12:
        vals = vals / s0
    else:
        vals = np.full(len(cols), 1.0 / len(cols), dtype=float)

    cap_arr = np.array([caps[c] for c in cols], dtype=float)

    for _ in range(max_iter):
        for idxs, g_cap in validated_groups:
            g_sum = float(vals[idxs].sum())
            if g_sum > g_cap + 1e-12 and g_sum > 0.0:
                vals[idxs] *= g_cap / g_sum

        vals = np.minimum(vals, cap_arr)
        vals = np.maximum(vals, 0.0)

        deficit = 1.0 - float(vals.sum())
        if abs(deficit) <= 1e-10:
            break
        if deficit < 0.0:
            vals /= float(vals.sum())
            continue

        locked = vals >= cap_arr - 1e-10
        for idxs, g_cap in validated_groups:
            if float(vals[idxs].sum()) >= g_cap - 1e-10:
                for idx in idxs:
                    locked[idx] = True

        free = ~locked
        if not free.any():
            break
        free_base = float(vals[free].sum())
        if free_base > 1e-12:
            vals[free] += deficit * (vals[free] / free_base)
        else:
            vals[free] += deficit / float(free.sum())

    for idxs, g_cap in validated_groups:
        g_sum = float(vals[idxs].sum())
        if g_sum > g_cap + 1e-12 and g_sum > 0.0:
            vals[idxs] *= g_cap / g_sum
    vals = np.minimum(vals, cap_arr)
    vals = np.maximum(vals, 0.0)

    out = pd.Series(vals, index=cols, dtype=float)
    total = float(out.sum())
    if total > 1.0 + 1e-12:
        out = out / total
    return out


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text to ``path`` via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise

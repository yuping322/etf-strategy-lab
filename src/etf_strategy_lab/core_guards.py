"""L0 shared validation, time-series normalization, date parsing, and simplex projection guards.

Centralizes input coercion, finite-value enforcement, timezone-safe date parsing,
index sorting/deduplication, unique-column checks, safe CAGR/drawdown, and
zero-leverage capped simplex projection so overlays, candidates, and research
scripts cannot silently misbehave on NaN/Inf/bool configs, duplicate columns,
halted ETFs, or unsorted DatetimeIndex inputs.
"""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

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


def _fmt_yyyymmdd(ival: int) -> str:
    return f"{ival // 10000:04d}-{(ival // 100) % 100:02d}-{ival % 100:02d}"


def _coerce_yyyymmdd_scalar(val: Any) -> Any:
    if isinstance(val, bool) or val is None:
        return val
    if isinstance(val, (int, np.integer)):
        ival = int(val)
        return _fmt_yyyymmdd(ival) if 19000101 <= ival <= 21991231 else val
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if math.isfinite(fval) and fval.is_integer() and 19000101 <= int(fval) <= 21991231:
            return _fmt_yyyymmdd(int(fval))
    return val


def _coerce_yyyymmdd_numeric(values: Any) -> Any:
    """Convert 8-digit YYYYMMDD numeric inputs to ISO-like strings before to_datetime.

    Handles scalar, numeric-dtype, and object-dtype Series/Index so pandas never
    misinterprets YYYYMMDD numbers (e.g. 20250102) as nanoseconds since 1970-01-01.
    """
    if isinstance(values, (pd.Series, pd.Index)):
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            num = pd.to_numeric(values, errors="coerce")
            finite = num.dropna()
            if (
                not finite.empty
                and bool((finite == np.floor(finite)).all())
                and bool(((finite >= 19000101) & (finite <= 21991231)).all())
            ):
                if isinstance(values, pd.Series):
                    return num.map(lambda x: _fmt_yyyymmdd(int(x)) if pd.notna(x) else None)
                return pd.Index([_fmt_yyyymmdd(int(x)) if pd.notna(x) else None for x in num])
            return values
        if values.dtype == object:
            has_num = any(
                isinstance(x, (int, np.integer, float, np.floating)) and not isinstance(x, bool)
                for x in values
            )
            if has_num:
                if isinstance(values, pd.Series):
                    return values.map(_coerce_yyyymmdd_scalar)
                return pd.Index([_coerce_yyyymmdd_scalar(x) for x in values])
        return values
    return _coerce_yyyymmdd_scalar(values)


def parse_trade_dates(
    values: Any,
    *,
    normalize: bool = True,
    errors: Literal["coerce", "raise"] = "coerce",
    tz_local: str = "Asia/Shanghai",
) -> Any:
    """Parse date-like Series/Index/scalar into tz-naive normalized timestamps.

    Handles 8-digit numeric YYYYMMDD inputs (avoiding 1970-ns misinterpretation)
    and converts timezone-aware (including mixed-offset) inputs to ``tz_local``
    before dropping tz info so comparisons never raise ``TypeError``.
    """
    import warnings as _warnings

    coerced = _coerce_yyyymmdd_numeric(values)
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", FutureWarning)
        try:
            parsed = pd.to_datetime(coerced, errors=errors)
        except ValueError:
            parsed = pd.to_datetime(coerced, errors=errors, utc=True)
    if isinstance(parsed, pd.Series) and parsed.dtype == object:
        parsed = pd.to_datetime(coerced, errors=errors, utc=True)
    elif isinstance(parsed, pd.Index) and not isinstance(parsed, pd.DatetimeIndex):
        if parsed.dtype == object:
            parsed = pd.to_datetime(coerced, errors=errors, utc=True)
    if isinstance(parsed, pd.Series):
        if isinstance(parsed.dtype, pd.DatetimeTZDtype):
            parsed = parsed.dt.tz_convert(tz_local).dt.tz_localize(None)
        if normalize:
            parsed = parsed.dt.normalize()
        return parsed
    if isinstance(parsed, pd.DatetimeIndex):
        if parsed.tz is not None:
            parsed = parsed.tz_convert(tz_local).tz_localize(None)
        if normalize:
            parsed = parsed.normalize()
        return parsed
    if isinstance(parsed, pd.Timestamp):
        if pd.isna(parsed):
            return parsed
        if parsed.tzinfo is not None:
            parsed = parsed.tz_convert(tz_local).tz_localize(None)
        if normalize:
            parsed = parsed.normalize()
        return parsed
    return parsed


def normalize_close_wide(
    prices: pd.DataFrame,
    *,
    as_of_date: Any | None = None,
    positive_only: bool = True,
) -> pd.DataFrame:
    """Build a strictly PIT-filtered, chronologically sorted close-price panel."""
    if prices.empty or not {"trade_date", "security_code", "close"}.issubset(prices.columns):
        return pd.DataFrame()
    px = prices.copy()
    px["trade_date"] = parse_trade_dates(px["trade_date"], normalize=True, errors="coerce")
    px["security_code"] = px["security_code"].astype(str).str.strip()
    px["close"] = pd.to_numeric(px["close"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    px = px.dropna(subset=["trade_date", "close"])
    if positive_only:
        px = px.loc[px["close"] > 0.0]
    if as_of_date is not None:
        as_of_ts = parse_trade_dates(as_of_date, normalize=True, errors="coerce")
        if pd.notna(as_of_ts):
            px = px.loc[px["trade_date"] <= as_of_ts]
    if px.empty:
        return pd.DataFrame()
    return (
        px.pivot_table(index="trade_date", columns="security_code", values="close", aggfunc="last")
        .sort_index()
        .replace([np.inf, -np.inf], np.nan)
    )


def is_active_on_latest(close_wide: pd.DataFrame, code: str) -> bool:
    """Return True iff ``code`` has a finite positive price on the latest session."""
    if close_wide.empty or code not in close_wide.columns:
        return False
    val = close_wide[code].iloc[-1]
    return bool(pd.notna(val) and np.isfinite(float(val)) and float(val) > 0.0)


def safe_drawdown(nav: np.ndarray) -> np.ndarray:
    """Compute non-positive drawdown array without divide-by-zero RuntimeWarnings."""
    arr = np.asarray(nav, dtype=float)
    if arr.size == 0:
        return np.array([], dtype=float)
    peak = np.maximum.accumulate(arr)
    ratio = np.divide(arr, peak, out=np.zeros_like(arr), where=peak > 0.0)
    dd = np.where(peak > 0.0, ratio - 1.0, -1.0)
    return np.clip(dd, -1.0, 0.0)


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

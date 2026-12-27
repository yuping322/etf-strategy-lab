"""Select the optional exporter without coupling to a newer admission release."""

import importlib
import os


def resolve_engine(engine: str | None) -> str:
    mode = (engine or os.environ.get("ETF_LAB_DATA_ENGINE") or "auto").strip().lower()
    if mode not in {"auto", "legacy", "qdata"}:
        raise ValueError(f"Unsupported ETF_LAB_DATA_ENGINE: {mode!r}")
    if mode == "legacy":
        return "legacy"
    try:
        sdk = importlib.import_module("qdata")
    except ModuleNotFoundError as exc:
        if exc.name == "qdata" and mode == "auto":
            return "legacy"
        raise
    if not getattr(sdk, "__version__", "").startswith("2."):
        if mode == "auto":
            return "legacy"
        raise RuntimeError("qdata v2 required. Install with pip install -r requirements-qdata.txt")
    # A broken installation must not silently change the data source.
    importlib.import_module("qdata.export.etf_bundle")
    return "qdata"

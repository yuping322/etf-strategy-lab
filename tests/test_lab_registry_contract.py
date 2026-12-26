"""Contract tests for the etf-strategy-lab plugin package."""

from __future__ import annotations

import ast
import importlib
import inspect
from pathlib import Path

import yaml
from etf_strategy_admission.dependency.registry_lock import build_registry_lock
from etf_strategy_admission.registry import discover_installed_strategy_registry
from etf_strategy_admission.runner_support import fixture_provider

REPO_ROOT = Path(__file__).resolve().parents[1]
FORMAL_STRAT_ROOT = REPO_ROOT / "src" / "etf_strategy_lab" / "strategies"


def test_installed_registry_exposes_all_35_formal_strategies() -> None:
    instruments = fixture_provider().instrument_master()
    registry = discover_installed_strategy_registry(instruments)
    items = registry.list()
    assert len(items) == 35
    for item in items:
        assert item.card_path.is_file(), f"missing strategy.yaml for {item.strategy_id}"
        assert item.profile_paths, f"missing profiles for {item.strategy_id}"
        assert (
            item.data_requirements_path is not None and item.data_requirements_path.is_file()
        ), f"missing data_requirements.yaml for {item.strategy_id}"
        assert "strategies_candidates" not in str(item.card_path)

    lock = build_registry_lock(registry, project_root=REPO_ROOT)
    assert len(lock["strategies"]) == 35
    for entry in lock["strategies"]:
        assert entry["distribution"] == "etf-strategy-lab"
        assert entry["distribution_version"] == "1.0.0"
        assert entry["strategy_module_sha256"], f"missing module hash for {entry['strategy_id']}"


def test_formal_strategies_only_import_allowed_core_surfaces() -> None:
    allowed_prefixes = (
        "etf_strategy_admission.strategy_api",
        "etf_strategy_admission.portfolio.enhancements",
    )
    violations: list[str] = []
    for py_file in sorted(FORMAL_STRAT_ROOT.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith("etf_strategy_admission") and not any(
                    node.module == prefix or node.module.startswith(f"{prefix}.")
                    for prefix in allowed_prefixes
                ):
                    violations.append(
                        f"{py_file.relative_to(REPO_ROOT)}:{node.lineno}: {node.module}"
                    )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("etf_strategy_admission") and not any(
                        alias.name == prefix or alias.name.startswith(f"{prefix}.")
                        for prefix in allowed_prefixes
                    ):
                        violations.append(
                            f"{py_file.relative_to(REPO_ROOT)}:{node.lineno}: {alias.name}"
                        )
    assert violations == [], "Disallowed core imports in formal strategies:\n" + "\n".join(
        violations
    )


def _iter_non_frozen_py_files(*, include_tests: bool = False) -> list[Path]:
    scan_roots = [
        REPO_ROOT / "src" / "etf_strategy_lab" / "overlays",
        REPO_ROOT / "src" / "etf_strategy_lab" / "core_guards.py",
        REPO_ROOT / "strategies_candidates",
        REPO_ROOT / "research",
        REPO_ROOT / "data_legacy",
    ]
    if include_tests:
        scan_roots.append(REPO_ROOT / "tests")
    files: list[Path] = []
    for root in scan_roots:
        if root.is_file():
            files.append(root)
        elif root.is_dir():
            for path in sorted(root.rglob("*.py")):
                if "__pycache__" not in path.parts:
                    files.append(path)
    return files


def test_no_deprecated_pct_change_default_fill_method() -> None:
    violations: list[str] = []
    for path in _iter_non_frozen_py_files(include_tests=False):
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "pct_change"
            ):
                kw_map = {kw.arg: ast.unparse(kw.value) for kw in node.keywords if kw.arg}
                if kw_map.get("fill_method") != "None":
                    violations.append(f"{rel}:{node.lineno}")
    assert violations == [], (
        "All .pct_change() calls must pass fill_method=None:\n" + "\n".join(violations)
    )


def test_no_unqualified_json_dumps_in_lab_modules() -> None:
    """Permanent AST guard: every json.dumps/json.dump must set allow_nan=False."""
    violations: list[str] = []
    for path in _iter_non_frozen_py_files(include_tests=True):
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("dumps", "dump")
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "json"
            ):
                kw_map = {kw.arg: ast.unparse(kw.value) for kw in node.keywords if kw.arg}
                if kw_map.get("allow_nan") != "False":
                    violations.append(f"{rel}:{node.lineno}")
    assert violations == [], (
        "All json.dumps/json.dump calls must pass allow_nan=False:\n" + "\n".join(violations)
    )


def test_explicit_utf8_encoding_on_path_io_in_lab_modules() -> None:
    """Permanent AST guard: every Path.read_text/write_text must pass encoding."""
    violations: list[str] = []
    for path in _iter_non_frozen_py_files(include_tests=True):
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("read_text", "write_text")
            ):
                kw_map = {kw.arg: ast.unparse(kw.value) for kw in node.keywords if kw.arg}
                if "encoding" not in kw_map:
                    violations.append(f"{rel}:{node.lineno}: .{node.func.attr}()")
    assert violations == [], (
        "All Path.read_text()/write_text() calls must specify encoding='utf-8':\n"
        + "\n".join(violations)
    )


def test_orthogonal_core_blueprint_matches_overlays_v4_signatures() -> None:
    """Contract guard: blueprint YAML functions and kwargs must match overlays_v4."""
    bp_path = REPO_ROOT / "research" / "orthogonal_core_groups.yaml"
    bp = yaml.safe_load(bp_path.read_text(encoding="utf-8"))

    def _verify_spec(spec: str, cfg: dict[str, object], ctx: str) -> None:
        mod_name, fn_name = spec.split(":", 1)
        mod = importlib.import_module(mod_name)
        fn = getattr(mod, fn_name)
        valid_params = set(inspect.signature(fn).parameters.keys())
        unknown = [
            k for k in cfg if k not in valid_params and k not in {"function", "eval_frequency"}
        ]
        assert unknown == [], f"{ctx} has unknown parameters for {spec}: {unknown}"

    for name, cfg in bp["overlays_v4_defaults"].items():
        _verify_spec(cfg["function"], cfg, f"overlays_v4_defaults.{name}")
    for gname, gcfg in bp["groups"].items():
        ma = gcfg["meta_allocator"]
        _verify_spec(ma["function"], ma, f"groups.{gname}.meta_allocator")


def test_no_lookahead_bfill_or_negative_shift_in_non_frozen_modules() -> None:
    """Permanent AST guard: ban .bfill() and negative .shift(-k) in non-frozen code."""
    violations: list[str] = []
    for path in _iter_non_frozen_py_files(include_tests=False):
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            if node.func.attr == "bfill":
                violations.append(f"{rel}:{node.lineno}: .bfill()")
            elif node.func.attr == "shift" and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.UnaryOp) and isinstance(arg0.op, ast.USub):
                    violations.append(f"{rel}:{node.lineno}: .shift(-...)")
    assert violations == [], (
        "Lookahead .bfill() or negative .shift() detected:\n" + "\n".join(violations)
    )


def test_no_unbounded_ffill_in_non_frozen_modules() -> None:
    """Permanent AST guard: every .ffill() in non-frozen code must pass explicit limit=..."""
    violations: list[str] = []
    for path in _iter_non_frozen_py_files(include_tests=False):
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "ffill"
            ):
                has_limit = any(
                    kw.arg == "limit"
                    and not (isinstance(kw.value, ast.Constant) and kw.value.value is None)
                    for kw in node.keywords
                )
                if not has_limit:
                    violations.append(f"{rel}:{node.lineno}: unbounded .ffill()")
    assert violations == [], (
        "All .ffill() calls must specify a finite limit=...:\n" + "\n".join(violations)
    )


def test_unified_date_parsing_in_candidates_and_top_level_research() -> None:
    """Permanent AST guard: strategies_candidates and research/*.py must use parse_trade_dates."""
    targets = list(sorted((REPO_ROOT / "strategies_candidates").rglob("*.py"))) + list(
        sorted((REPO_ROOT / "research").glob("*.py"))
    )
    violations: list[str] = []
    for path in targets:
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "to_datetime"
            ):
                violations.append(f"{rel}:{node.lineno}: raw .to_datetime()")
    assert violations == [], (
        "Use core_guards.parse_trade_dates instead of raw pd.to_datetime:\n"
        + "\n".join(violations)
    )


def test_no_eager_division_in_np_where_in_non_frozen_modules() -> None:
    """Permanent AST guard: ban np.where(cond, a / b, ...) which triggers RuntimeWarning."""
    violations: list[str] = []
    for path in _iter_non_frozen_py_files(include_tests=False):
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "where"
                and len(node.args) >= 2
            ):
                for branch in node.args[1:]:
                    for sub in ast.walk(branch):
                        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Div):
                            violations.append(f"{rel}:{node.lineno}: eager division in np.where")
                            break
    assert violations == [], (
        "Use safe_drawdown or np.divide(..., where=...) instead of np.where(..., a/b, ...):\n"
        + "\n".join(violations)
    )

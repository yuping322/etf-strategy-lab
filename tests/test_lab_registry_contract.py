"""Contract tests for the etf-strategy-lab plugin package."""

from __future__ import annotations

import ast
from pathlib import Path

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


def test_no_deprecated_pct_change_default_fill_method() -> None:
    scan_roots = (
        REPO_ROOT / "src" / "etf_strategy_lab" / "overlays",
        REPO_ROOT / "strategies_candidates",
        REPO_ROOT / "research",
        REPO_ROOT / "data_legacy",
    )
    violations: list[str] = []
    for root in scan_roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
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

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from etf_strategy_admission.dependency.source_evidence import verify_source_evidence


def test_jk2bt_source_evidence_matches_reference_files() -> None:
    root = Path(__file__).parents[1]
    source_root = root.parent / "jk2bt-main"
    if not source_root.exists():
        pytest.skip("jk2bt-main source repository is not present")
    receipt = verify_source_evidence(
        root / "research/jk2bt/jk2bt_strategy_sources.yaml",
        source_root=source_root,
    )
    assert receipt["status"] == "PASS"
    assert len(receipt["checked"]) == 6


def test_source_evidence_detects_hash_drift(tmp_path: Path) -> None:
    root = Path(__file__).parents[1]
    source_root = root.parent / "jk2bt-main"
    if not source_root.exists():
        pytest.skip("jk2bt-main source repository is not present")
    src_yaml = root / "research/jk2bt/jk2bt_strategy_sources.yaml"
    raw = yaml.safe_load(src_yaml.read_text(encoding="utf-8"))
    classic = next(
        item for item in raw["sources"] if item["evidence_id"] == "jk2bt_etf_momentum_classic_81"
    )
    classic["sha256"] = "drift"
    manifest = tmp_path / "sources.yaml"
    manifest.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    receipt = verify_source_evidence(
        manifest,
        source_root=source_root,
        strategy_id="etf_momentum_classic",
    )
    assert receipt["status"] == "BLOCK"
    assert "source_hash_mismatch:jk2bt_etf_momentum_classic_81" in receipt["issues"]

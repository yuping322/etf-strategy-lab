"""Every registered profile must have an explicit, source-bound research policy."""

import hashlib
from pathlib import Path

import yaml


def test_registry_research_boundary():
    root = Path(__file__).parents[1] / "src/etf_strategy_lab/strategies"
    cards = sorted(root.glob("*/strategy.yaml"))
    assert len(cards) >= 35
    for card in cards:
        folder = card.parent
        spec = yaml.safe_load((folder / "research_spec.yaml").read_text(encoding="utf-8"))
        assert spec["schema"] == "research_spec/v1"
        assert spec["strategy_id"] == folder.name
        assert spec["parent_version"] == yaml.safe_load(card.read_bytes())["version"]
        for name in (folder.name + ".py", "strategy.yaml", "data_requirements.yaml"):
            assert spec["files"][name] == hashlib.sha256((folder / name).read_bytes()).hexdigest()
        profiles = list(folder.glob("profiles/*.yaml"))
        assert set(spec["profiles"]) == {p.stem for p in profiles}
        for profile in profiles:
            settings = yaml.safe_load(profile.read_bytes())
            rule = spec["profiles"][profile.stem]
            assert rule["profile_sha256"] == hashlib.sha256(profile.read_bytes()).hexdigest()
            assert rule["warmup"]
            assert set(rule["templates"]) == {"signal_step_v1"}
            change = rule["templates"]["signal_step_v1"]
            assert len(change) == 1
            key, value = next(iter(change.items()))
            original = settings["signal"][key]
            assert type(original) is type(value) and original != value
            assert key in (folder / (folder.name + ".py")).read_text(encoding="utf-8")
            assert key.endswith(("_window", "_days", "_threshold", "_sessions")) or key in {
                "deadband", "bbi_windows", "macd_signal", "top_n"
            }

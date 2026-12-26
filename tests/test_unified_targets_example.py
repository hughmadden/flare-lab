"""Validation tests for shipped unified-baseline example target configurations."""

from __future__ import annotations

from pathlib import Path

from flare_lab.config import load_targets_file
from flare_lab.export.report_builder import scan_public_hygiene

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_TARGETS = REPO_ROOT / "configs" / "targets.unified-baseline.example.yaml"


def test_unified_baseline_example_targets_load_and_pass_hygiene() -> None:
    assert EXAMPLE_TARGETS.is_file()
    raw = EXAMPLE_TARGETS.read_text(encoding="utf-8")
    hygiene = scan_public_hygiene(raw)
    assert hygiene["clean"], f"Example targets config failed hygiene scan: {hygiene['findings']}"

    targets = load_targets_file(EXAMPLE_TARGETS)
    assert set(targets) == {"sm89-tp8-unified", "sm121-tp4-unified", "sm120-tp4-unified"}
    for alias, cfg in targets.items():
        assert cfg.base_url.startswith("http://127.0.0.1:")
        assert cfg.admin_base_url is not None and cfg.admin_base_url.startswith("http://127.0.0.1:")
        assert cfg.admin_base_url != cfg.base_url, f"{alias} should illustrate separated admin_base_url"
        assert cfg.serving_key_env == "FLARE_API_KEY"
        assert cfg.admin_key_env == "FLARE_ADMIN_API_KEY"
        assert "vision-on" in cfg.tags
        assert "unified-baseline" in cfg.tags
        pub = cfg.public_dict()
        assert "base_url" not in pub
        assert "admin_base_url" not in pub

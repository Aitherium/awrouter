"""Tests for awrouter cognitive bricks alignment, version, and console scripts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib  # type: ignore

import awrouter
from awrouter import cli
from awrouter.cognitive import (
    BRICK_ALIASES,
    COGNITIVE_BRICKS,
    COGNITIVE_BRICK_IDS,
    canonical_brick_name,
    probe_cognitive_stack,
)

PKG_ROOT = Path(__file__).resolve().parents[1]


def test_awrouter_version_and_pyproject_contracts() -> None:
    assert awrouter.__version__ == "0.3.2"
    doc = tomllib.loads((PKG_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    proj = doc["project"]
    assert proj["version"] == "0.3.2"
    assert not proj.get("dependencies"), "awrouter must keep zero mandatory dependencies"
    scripts = proj["scripts"]
    assert scripts["awrouter"] == "awrouter.cli:main"
    assert scripts["aither-router"] == "awrouter.cli:main"


def test_cognitive_bricks_and_aliases_alignment() -> None:
    assert len(COGNITIVE_BRICK_IDS) == 12
    assert canonical_brick_name("awroutine") == "awrise"
    assert canonical_brick_name("aither-router") == "awrouter"
    assert canonical_brick_name("awpatch") == "microsec"
    assert "awroutine" in BRICK_ALIASES

    by_id = {b["id"]: b for b in COGNITIVE_BRICKS}
    for pub_id in (
        "awpredict",
        "awm",
        "awgraph",
        "awrepl",
        "awrecurse",
        "awgit",
        "awrise",
        "awseal",
        "awsettings",
        "awrouter",
        "openaw-copilot",
    ):
        assert pub_id in by_id
        assert by_id[pub_id]["pypi_published"] is True

    for unpub_id in ("microsec", "awneuron", "awmodel", "awharness", "awengine"):
        assert unpub_id in by_id
        assert by_id[unpub_id]["pypi_published"] is False


def test_cli_bricks_json_no_planes(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(["bricks", "--json", "--no-planes"])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["total_count"] >= 15
    assert "awrouter" in report["bricks"]
    assert "microsec" in report["bricks"]
    assert report["bricks"]["microsec"]["pypi_published"] is False
    assert isinstance(probe_cognitive_stack(probe_planes=False)["aliases"], dict)

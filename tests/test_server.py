"""Server dispatch tests (without actually opening a stdio session)."""

from __future__ import annotations

import json

import pytest

from focal_budget_mcp.server import _dispatch, TOOLS


@pytest.mark.no_parquet_ok
def test_every_tool_has_input_schema():
    for tool in TOOLS:
        assert tool.name
        assert tool.description
        assert isinstance(tool.inputSchema, dict)
        assert tool.inputSchema.get("type") == "object"


@pytest.mark.no_parquet_ok
def test_list_samples_dispatch():
    r = _dispatch("list_samples", {})
    assert isinstance(r, list)
    assert {row["sample"] for row in r} == {"practitioners", "mturk", "ai_gss2024"}


@pytest.mark.no_parquet_ok
def test_list_replication_labels_dispatch():
    r = _dispatch("list_replication_labels", {})
    assert "labels" in r
    assert any("tab:base_vs_wz" in lbl for lbl in r["labels"])


def test_list_variables_dispatch():
    r = _dispatch("list_variables", {"sample": "practitioners"})
    names = {c["name"] for c in r["columns"]}
    for required in ("y", "priority", "perform", "Focal"):
        assert required in names


def test_run_feols_dispatch():
    r = _dispatch(
        "run_feols",
        {"sample": "practitioners", "outcome": "y",
         "treatments": ["priority", "perform"]},
    )
    assert r["n_obs"] > 0


def test_replicate_table_dispatch():
    r = _dispatch(
        "replicate_table",
        {"label": "tab:base_vs_wz/practitioners/base"},
    )
    assert r["n_obs"] > 0


def test_unknown_tool_raises():
    with pytest.raises(ValueError):
        _dispatch("does_not_exist", {})

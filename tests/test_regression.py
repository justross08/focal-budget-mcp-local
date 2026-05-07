"""Regression-engine smoke tests."""

from __future__ import annotations

import math

import pytest

from focal_budget_mcp import regression as _reg
from focal_budget_mcp import specs as _specs


def _find_coef(result: dict, term: str) -> dict:
    for c in result["coefficients"]:
        if c["term"] == term:
            return c
    raise AssertionError(f"Coefficient {term!r} not in result: "
                         f"{[c['term'] for c in result['coefficients']]}")


def test_base_spec_runs_for_each_sample():
    for sample in ("practitioners", "mturk", "ai_gss2024"):
        spec = _specs.spec_main_table(sample, with_controls=False)
        r = _reg.run(spec).to_dict()
        assert r["n_obs"] > 0
        # priority and perform should be in the coefficient table
        _find_coef(r, "priority")
        _find_coef(r, "perform")


def test_se_is_hc1_when_requested():
    spec = _specs.spec_main_table("practitioners", with_controls=False)
    r = _reg.run(spec).to_dict()
    assert r["se_type"] == "HC1"


def test_run_feols_interaction_expansion():
    r = _reg.run_feols(
        sample="practitioners",
        outcome="y",
        treatments=["priority", "perform"],
        controls=["Female*priority"],
    )
    terms = {c["term"] for c in r["coefficients"]}
    # The a*b expansion should produce main effect of Female and interaction
    assert "Female" in terms
    assert "Female:priority" in terms


def test_compare_samples_returns_one_row_per_sample():
    r = _reg.compare_samples(
        outcome="y",
        treatments=["priority", "perform"],
        subsets={"mturk": "Lebronpresident == 0"},
    )
    assert len(r["results"]) == 3
    for row in r["results"]:
        # Either a full result or an explicit error marker
        assert ("n_obs" in row) or ("error" in row)


@pytest.mark.parametrize("sample,outcome", [
    ("practitioners", "performQ"),
    ("practitioners", "align"),
    ("mturk", "post_performance"),
    ("mturk", "qualityofperfindicator"),
    ("mturk", "post_priority"),
    ("mturk", "qualityofpriorityindicator"),
    ("ai_gss2024", "rating_perform"),
    ("ai_gss2024", "rating_prior"),
])
def test_replicate_validation_runs(sample, outcome):
    from focal_budget_mcp import validation as _validation
    r = _validation.replicate_validation(sample, outcome, with_controls=False).to_dict()
    assert r["n_obs"] > 0


def test_r_squared_is_finite():
    r = _reg.run(_specs.spec_main_table("mturk", with_controls=True)).to_dict()
    assert math.isfinite(r["r_squared"])
    assert math.isfinite(r["adj_r_squared"])

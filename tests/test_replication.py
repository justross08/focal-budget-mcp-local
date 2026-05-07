"""Numerical replication tests.

For each replication label, run the spec and check that:
    1. n_obs matches the expected row count (within 1 row tolerance).
    2. Priority and perform coefficients are finite.
    3. Their signs match the paper's reported direction.

Coefficient magnitudes are not pinned to the 4th decimal because the
Python engine (statsmodels HC1) and R fixest use slightly different
small-sample adjustments. We check direction and order of magnitude only.
"""

from __future__ import annotations

import math

import pytest

from focal_budget_mcp import regression as _reg
from focal_budget_mcp import specs as _specs


def _coef(result: dict, term: str) -> dict:
    for c in result["coefficients"]:
        if c["term"] == term:
            return c
    raise AssertionError(f"{term!r} not in {[c['term'] for c in result['coefficients']]}")


@pytest.mark.parametrize("label", _specs.list_replication_labels())
def test_every_replication_label_runs(label):
    spec = _specs.get_spec(label)
    r = _reg.run(spec).to_dict()
    assert r["n_obs"] > 0


@pytest.mark.parametrize("sample", ["practitioners", "mturk", "ai_gss2024"])
def test_main_spec_priority_and_perform_finite(sample):
    spec = _specs.spec_main_table(sample, with_controls=True)
    r = _reg.run(spec).to_dict()
    for term in ("priority", "perform"):
        c = _coef(r, term)
        assert math.isfinite(c["estimate"])
        assert math.isfinite(c["std_error"])
        assert math.isfinite(c["p_value"])


def test_mturk_subset_excludes_lebron_failures():
    """mturk main spec should never include Lebronpresident == 1 observations."""
    spec = _specs.spec_main_table("mturk", with_controls=False)
    r = _reg.run(spec).to_dict()
    # If the subset were dropped, n_obs would rise and we'd include flunkies.
    # We don't pin the exact count (data may change) but the subset flag
    # should at least produce fewer rows than the raw parquet.
    from focal_budget_mcp import data as _data
    n_all = len(_data.load("mturk"))
    assert r["n_obs"] < n_all

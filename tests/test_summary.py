"""Summary / balance-test smoke tests."""

from __future__ import annotations

import pytest

from focal_budget_mcp import summary as _summary


def test_summary_stats_numeric():
    out = _summary.summary_stats("practitioners", ["y"])
    assert out["sample"] == "practitioners"
    assert "y" in out["stats"]
    y_stats = out["stats"]["y"]
    assert y_stats["n"] > 0
    assert y_stats["mean"] is not None


def test_summary_stats_groupby():
    out = _summary.summary_stats(
        "practitioners", ["y"], group_by=["Focal"]
    )
    assert out["group_by"] == ["Focal"]
    assert len(out["groups"]) >= 2


def test_crosstab_shape():
    out = _summary.crosstab("mturk", "Focal", "priority",
                            subset="Lebronpresident == 0")
    assert out["row_var"] == "Focal"
    assert out["col_var"] == "priority"
    # Dimensions match rows × columns
    assert len(out["values"]) == len(out["rows"])
    for row in out["values"]:
        assert len(row) == len(out["columns"])


def test_crosstab_proportions_sum_to_one():
    out = _summary.crosstab(
        "mturk", "Focal", "priority",
        subset="Lebronpresident == 0",
        proportions=True,
    )
    for row in out["values"]:
        s = sum(v for v in row if v is not None)
        assert abs(s - 1.0) < 1e-9 or s == 0


def test_balance_test_reports_arms():
    out = _summary.balance_test("practitioners")
    assert out["arms"] == ["Control", "Perform", "Priority"]
    assert len(out["rows"]) >= 1
    for row in out["rows"]:
        if row.get("means"):
            # Means should be reported for all three arms
            assert set(row["means"].keys()) == {"Control", "Perform", "Priority"}


@pytest.mark.parametrize("sample", ["practitioners", "mturk", "ai_gss2024"])
def test_balance_test_runs_per_sample(sample):
    # ai_gss2024 / practitioners / mturk defaults are whitelisted in summary.py
    subset = "Lebronpresident == 0" if sample == "mturk" else None
    out = _summary.balance_test(sample, subset=subset)
    assert out["sample"] == sample

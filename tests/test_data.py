"""Data-layer smoke tests."""

from __future__ import annotations

import pytest

from focal_budget_mcp import data as _data


@pytest.mark.no_parquet_ok
def test_list_samples_contains_three():
    samples = _data.list_samples()
    assert set(samples) == {"practitioners", "mturk", "ai_gss2024"}


@pytest.mark.no_parquet_ok
def test_sample_meta_roundtrip():
    for s in ("practitioners", "mturk", "ai_gss2024"):
        meta = _data.sample_meta(s)
        assert "label" in meta
        assert "description" in meta


@pytest.mark.no_parquet_ok
def test_sample_meta_unknown_raises():
    with pytest.raises(ValueError):
        _data.sample_meta("nope")


@pytest.mark.no_parquet_ok
def test_compile_subset_rejects_function_calls():
    with pytest.raises(_data.SubsetError):
        _data.compile_subset("len(x) > 0", ["x"])


@pytest.mark.no_parquet_ok
def test_compile_subset_rejects_attribute_access():
    with pytest.raises(_data.SubsetError):
        _data.compile_subset("x.strip() == 'a'", ["x"])


@pytest.mark.no_parquet_ok
def test_compile_subset_rejects_unknown_column():
    with pytest.raises(_data.SubsetError):
        _data.compile_subset("not_a_col == 1", ["a", "b"])


def test_load_each_sample_has_treatment_columns():
    for s in ("practitioners", "mturk", "ai_gss2024"):
        df = _data.load(s)
        for col in ("priority", "perform", "Focal", "y"):
            assert col in df.columns, (
                f"Sample {s} missing required column {col!r}. "
                "Check export_to_parquet.R."
            )


def test_load_subset_filters_mturk_lebron():
    df_all = _data.load("mturk")
    df_filt = _data.load_subset("mturk", "Lebronpresident == 0")
    assert len(df_filt) < len(df_all)
    assert (df_filt["Lebronpresident"] == 0).all()


def test_load_subset_supports_and_or():
    df = _data.load_subset("mturk", "Lebronpresident == 0 and Female == 1")
    assert ((df["Lebronpresident"] == 0) & (df["Female"] == 1)).all()

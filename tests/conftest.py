"""Pytest configuration.

All tests are skipped when the parquet files aren't present. Users should
run ``MCP/build/export_to_parquet.R`` once before running tests.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def parquet_dir() -> Path:
    """Locate the MCP/data directory (or honour FOCAL_BUDGET_DATA_DIR)."""
    env = os.environ.get("FOCAL_BUDGET_DATA_DIR")
    if env:
        return Path(env)
    # Walk up from this file: tests/ → MCP/ → data/
    here = Path(__file__).resolve()
    return here.parents[1] / "data"


@pytest.fixture(autouse=True)
def _skip_if_no_parquet(request, parquet_dir: Path) -> None:
    """Auto-skip any test that needs data when parquets are missing."""
    if "no_parquet_ok" in request.keywords:
        return
    required = ["practitioners.parquet", "mturk.parquet", "ai_gss2024.parquet"]
    missing = [f for f in required if not (parquet_dir / f).exists()]
    if missing:
        pytest.skip(
            f"Parquet files missing from {parquet_dir}: {missing}. "
            "Run MCP/build/export_to_parquet.R to generate them."
        )

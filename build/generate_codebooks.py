"""Generate (or refresh) codebook YAMLs under MCP/codebook/.

Run once after ``export_to_parquet.R`` has produced the parquet files.
This script preserves hand-written ``description`` / ``label`` / ``status``
entries and only refreshes the auto-computed summary block.

Usage:

    python -m focal_budget_mcp.build.generate_codebooks        # all three samples
    python -m focal_budget_mcp.build.generate_codebooks mturk  # one sample

Or, from the MCP/ directory:

    python build/generate_codebooks.py
"""

from __future__ import annotations

import sys

from focal_budget_mcp import codebook as _cb
from focal_budget_mcp.data import list_samples


def main(argv: list[str]) -> int:
    samples = argv or list_samples()
    for s in samples:
        out = _cb.write_skeleton(s, overwrite=False)
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

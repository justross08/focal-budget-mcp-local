"""Codebook generation and lookup.

Per sample, a YAML file lives at ``MCP/codebook/<sample>.yaml`` with the
schema::

    sample: <name>
    description: <free text>
    description_status: exhaustive | paper_variables | auto
    variables:
      <column_name>:
        description: <free text>
        label: <short label>
        status: documented | auto
        dtype: <inferred>
        n: <count>
        n_missing: <count>
        summary: {...}          # mean/sd/levels as appropriate

``build_skeleton()`` inspects the parquet and emits the auto block; a human
can then replace ``status: auto`` rows with ``status: documented`` and fill
in descriptions. The AI GSS2024 codebook is meant to be exhaustive;
Practitioners and mTurk ship with paper-used variables documented and the
rest auto-flagged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

from . import data as _data


# Variables the paper actually uses per sample (others are "auto" status)
PAPER_VARIABLES: dict[str, list[str]] = {
    "practitioners": [
        "y", "y_2", "ydiff", "priority", "perform", "Focal",
        "Female", "masters", "city", "deptOther", "deptBudget",
        "performQ", "align", "correct",
    ],
    "mturk": [
        "y", "priority", "perform", "Focal",
        "Female", "age", "education", "primaryjob", "tenure",
        "Lebronpresident",
        "post_performance", "qualityofperfindicator",
        "post_priority", "qualityofpriorityindicator",
    ],
    # AI GSS gets exhaustive coverage (documented for every column)
    "ai_gss2024": None,  # sentinel — all columns are "documented" targets
}


def _summarise_col(s: pd.Series, max_levels: int = 20) -> dict[str, Any]:
    out: dict[str, Any] = {
        "dtype": str(s.dtype),
        "n": int(s.notna().sum()),
        "n_missing": int(s.isna().sum()),
    }
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        sn = s.astype(float)
        if sn.notna().any():
            out["summary"] = {
                "mean": float(np.nanmean(sn)),
                "std": float(np.nanstd(sn, ddof=1)) if sn.notna().sum() > 1 else None,
                "min": float(np.nanmin(sn)),
                "max": float(np.nanmax(sn)),
            }
        else:
            out["summary"] = None
    else:
        counts = s.value_counts(dropna=False)
        out["summary"] = {
            "n_unique": int(counts.shape[0]),
            "top_levels": {str(k): int(v) for k, v in counts.head(max_levels).items()},
            "truncated": bool(counts.shape[0] > max_levels),
        }
    return out


def build_skeleton(sample: str) -> dict[str, Any]:
    """Inspect the sample parquet and produce a codebook dict."""
    df = _data.load(sample)
    meta = _data.sample_meta(sample)

    paper_vars = PAPER_VARIABLES.get(sample)
    if paper_vars is None:
        documented = set(df.columns)  # AI GSS: exhaustive
        status = "exhaustive"
    else:
        documented = set(paper_vars)
        status = "paper_variables"

    variables: dict[str, Any] = {}
    for col in df.columns:
        entry: dict[str, Any] = {
            "description": "",
            "label": "",
            "status": "documented" if col in documented else "auto",
        }
        entry.update(_summarise_col(df[col]))
        variables[col] = entry

    return {
        "sample": sample,
        "label": meta.get("label", ""),
        "description": meta.get("description", ""),
        "description_status": status,
        "variables": variables,
    }


def codebook_dir() -> Path:
    """Locate the codebook/ directory shipped with the package or repo."""
    # Package data first
    try:
        import importlib.resources as ir
        p = ir.files("focal_budget_mcp").joinpath("codebook")
        if p.is_dir():
            return Path(str(p))
    except (ModuleNotFoundError, AttributeError):
        pass
    here = Path(__file__).resolve()
    candidate = here.parents[2] / "codebook"
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


def _codebook_path(sample: str) -> Path:
    return codebook_dir() / f"{sample}.yaml"


def write_skeleton(sample: str, overwrite: bool = False) -> Path:
    """Write a YAML skeleton to ``codebook/<sample>.yaml``.

    Safe mode (``overwrite=False``): if the file already exists, merge the
    existing ``description`` / ``label`` / ``status`` for each variable so
    hand-written content is preserved; only the auto-computed summary block
    is refreshed.
    """
    import yaml

    out = _codebook_path(sample)
    skeleton = build_skeleton(sample)

    if out.exists() and not overwrite:
        with open(out) as f:
            existing = yaml.safe_load(f) or {}
        existing_vars = (existing.get("variables") or {})
        merged: dict[str, Any] = {}
        for col, auto in skeleton["variables"].items():
            prev = existing_vars.get(col, {})
            merged[col] = {
                "description": prev.get("description") or auto["description"],
                "label": prev.get("label") or auto["label"],
                "status": prev.get("status") or auto["status"],
                "dtype": auto["dtype"],
                "n": auto["n"],
                "n_missing": auto["n_missing"],
                "summary": auto["summary"],
            }
        skeleton["variables"] = merged

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        yaml.safe_dump(skeleton, f, sort_keys=False, allow_unicode=True)
    return out


def load_codebook(sample: str) -> dict[str, Any]:
    """Return the parsed codebook dict, or a fresh skeleton if missing."""
    import yaml

    p = _codebook_path(sample)
    if not p.exists():
        return build_skeleton(sample)
    with open(p) as f:
        return yaml.safe_load(f) or {}


def describe_variables(
    sample: str,
    variables: Optional[Iterable[str]] = None,
) -> dict[str, Any]:
    """Return codebook entries for a subset of variables (or all)."""
    cb = load_codebook(sample)
    all_vars: dict[str, Any] = cb.get("variables", {})
    if variables is None:
        return cb
    missing = [v for v in variables if v not in all_vars]
    selected = {v: all_vars[v] for v in variables if v in all_vars}
    return {
        "sample": sample,
        "variables": selected,
        "missing": missing,
    }


__all__ = [
    "PAPER_VARIABLES",
    "build_skeleton",
    "codebook_dir",
    "describe_variables",
    "load_codebook",
    "write_skeleton",
]

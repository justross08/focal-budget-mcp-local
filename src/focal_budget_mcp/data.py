"""Data access layer.

Responsibilities:
    * Locate and load the three parquet files shipped under ``data/``.
    * Provide cached pandas DataFrames keyed by sample name.
    * Parse whitelisted subset expressions (e.g. ``"Lebronpresident == 0 & Female == 1"``)
      into a safe pandas query.

Subset parser: we walk a Python ``ast`` tree and only permit a small grammar —
comparisons, boolean combinators, column references, numeric and string literals.
No attribute access, no function calls, no assignments. The whitelist is the
security boundary. We intentionally do **not** use ``pandas.DataFrame.query``'s
``local_dict`` injection for anything the caller can name.
"""

from __future__ import annotations

import ast
import functools
import importlib.resources as ir
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Sample registry
# ---------------------------------------------------------------------------

SAMPLES: dict[str, dict[str, str]] = {
    "practitioners": {
        "file": "practitioners.parquet",
        "label": "Human Practitioners (NC local-government budget officers)",
        "description": (
            "Human subject pool recruited at a statewide professional "
            "association meeting of local-government budget practitioners, "
            "2019."
        ),
    },
    "mturk": {
        "file": "mturk.parquet",
        "label": "Human mTurk Workers",
        "description": (
            "Human subject pool recruited through Amazon Mechanical Turk, "
            "November 2019. Respondents who failed the Lebron-James "
            "attention check (Lebronpresident == 1) are present in the "
            "parquet but excluded by the paper's analyses."
        ),
    },
    "ai_gss2024": {
        "file": "ai_gss2024.parquet",
        "label": "AI GSS2024 Synthetic Respondents",
        "description": (
            "LLM-generated synthetic respondents (gpt-5, temperature 0) "
            "whose personas were constructed from 2024 General Social "
            "Survey respondents' answers."
        ),
    },
}


def list_samples() -> list[str]:
    return list(SAMPLES.keys())


def sample_meta(sample: str) -> dict[str, str]:
    if sample not in SAMPLES:
        raise ValueError(
            f"Unknown sample '{sample}'. Valid samples: {list_samples()}"
        )
    return SAMPLES[sample]


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

def _data_dir() -> Path:
    """Locate the packaged ``data/`` directory.

    Order of resolution:
        1. ``FOCAL_BUDGET_DATA_DIR`` env var (useful for tests).
        2. Installed package data (via importlib.resources).
        3. Repo-relative ``MCP/data/`` walking up from this file.
    """
    import os

    env = os.environ.get("FOCAL_BUDGET_DATA_DIR")
    if env:
        p = Path(env).expanduser()
        if p.is_dir():
            return p
        raise FileNotFoundError(f"FOCAL_BUDGET_DATA_DIR set but not found: {p}")

    # Installed-package location (pyproject ships ``data/`` into
    # ``focal_budget_mcp/data``).
    try:
        pkg_data = ir.files("focal_budget_mcp").joinpath("data")
        if pkg_data.is_dir():  # type: ignore[attr-defined]
            return Path(str(pkg_data))
    except (ModuleNotFoundError, AttributeError):
        pass

    # Repo layout: this file lives at MCP/src/focal_budget_mcp/data.py;
    # parquet files live at MCP/data/.
    here = Path(__file__).resolve()
    candidate = here.parents[2] / "data"
    if candidate.is_dir():
        return candidate

    raise FileNotFoundError(
        "Could not locate data directory. Set FOCAL_BUDGET_DATA_DIR or "
        "run MCP/build/export_to_parquet.R to produce MCP/data/*.parquet."
    )


def parquet_path(sample: str) -> Path:
    return _data_dir() / sample_meta(sample)["file"]


# ---------------------------------------------------------------------------
# Cached DataFrame access
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=3)
def load(sample: str) -> pd.DataFrame:
    """Load a sample parquet into a DataFrame (cached)."""
    path = parquet_path(sample)
    if not path.exists():
        raise FileNotFoundError(
            f"Parquet not found at {path}. Run MCP/build/export_to_parquet.R."
        )
    df = pd.read_parquet(path)
    return df


def load_subset(sample: str, subset: Optional[str] = None) -> pd.DataFrame:
    df = load(sample)
    if subset is None or subset.strip() == "":
        return df
    mask = compile_subset(subset, df.columns)(df)
    return df.loc[mask].copy()


# ---------------------------------------------------------------------------
# Whitelisted subset-expression parser
# ---------------------------------------------------------------------------

_ALLOWED_COMPARE = (
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
)

_ALLOWED_BOOLOP = (ast.And, ast.Or)

_ALLOWED_UNARYOP = (ast.Not, ast.USub, ast.UAdd)


@dataclass
class _SubsetFn:
    """Callable produced by :func:`compile_subset`."""

    expr: str
    fn: "callable"

    def __call__(self, df: pd.DataFrame) -> pd.Series:
        return self.fn(df)


class SubsetError(ValueError):
    pass


def compile_subset(expr: str, columns) -> _SubsetFn:
    """Compile a subset expression into a callable mask function.

    Allowed grammar:
        * Column name (matching a column in ``columns``)
        * Numeric literal, string literal, ``True``/``False``/``None``
        * Comparisons: ==, !=, <, <=, >, >=, in, not in
        * Boolean: and, or, not
        * Parentheses, tuples/lists of literals
    """
    columns = set(map(str, columns))
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise SubsetError(f"Could not parse subset expression: {e}") from e

    def _visit(node):  # noqa: C901 — explicit recursive structure is the point
        if isinstance(node, ast.Expression):
            return _visit(node.body)

        if isinstance(node, ast.BoolOp):
            if not isinstance(node.op, _ALLOWED_BOOLOP):
                raise SubsetError(f"Disallowed bool op: {type(node.op).__name__}")
            sub = [_visit(v) for v in node.values]
            if isinstance(node.op, ast.And):
                return lambda df: functools.reduce(lambda a, b: a & b, (s(df) for s in sub))
            return lambda df: functools.reduce(lambda a, b: a | b, (s(df) for s in sub))

        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, _ALLOWED_UNARYOP):
                raise SubsetError(f"Disallowed unary op: {type(node.op).__name__}")
            sub = _visit(node.operand)
            if isinstance(node.op, ast.Not):
                return lambda df: ~sub(df)
            if isinstance(node.op, ast.USub):
                return lambda df: -sub(df)
            return sub

        if isinstance(node, ast.Compare):
            left = _visit(node.left)
            # Chain comparisons: a < b < c -> (a<b) & (b<c)
            clauses = []
            prev = left
            for op, comparator in zip(node.ops, node.comparators):
                if not isinstance(op, _ALLOWED_COMPARE):
                    raise SubsetError(
                        f"Disallowed comparison op: {type(op).__name__}"
                    )
                right = _visit(comparator)
                clauses.append((op, prev, right))
                prev = right

            def fn(df, clauses=clauses):
                result = None
                for op, lf, rf in clauses:
                    a = lf(df) if callable(lf) else lf
                    b = rf(df) if callable(rf) else rf
                    if isinstance(op, ast.Eq):
                        m = a == b
                    elif isinstance(op, ast.NotEq):
                        m = a != b
                    elif isinstance(op, ast.Lt):
                        m = a < b
                    elif isinstance(op, ast.LtE):
                        m = a <= b
                    elif isinstance(op, ast.Gt):
                        m = a > b
                    elif isinstance(op, ast.GtE):
                        m = a >= b
                    elif isinstance(op, ast.In):
                        m = a.isin(b) if hasattr(a, "isin") else (a in b)
                    elif isinstance(op, ast.NotIn):
                        m = ~a.isin(b) if hasattr(a, "isin") else (a not in b)
                    result = m if result is None else (result & m)
                return result

            return fn

        if isinstance(node, ast.Name):
            col = node.id
            if col == "True":
                return lambda df: True
            if col == "False":
                return lambda df: False
            if col not in columns:
                raise SubsetError(
                    f"Unknown column in subset expression: {col!r}. "
                    f"Only column names from the dataset are allowed."
                )
            return lambda df, col=col: df[col]

        if isinstance(node, ast.Constant):
            return node.value

        if isinstance(node, (ast.Tuple, ast.List)):
            values = []
            for elt in node.elts:
                if not isinstance(elt, ast.Constant):
                    raise SubsetError(
                        "Only literal values allowed inside tuples/lists."
                    )
                values.append(elt.value)
            return values

        raise SubsetError(f"Disallowed expression node: {type(node).__name__}")

    compiled = _visit(tree)
    if not callable(compiled):
        # Constant expression — wrap into a mask
        val = compiled
        compiled = lambda df, val=val: pd.Series([bool(val)] * len(df), index=df.index)

    return _SubsetFn(expr=expr, fn=compiled)


__all__ = [
    "SAMPLES",
    "SubsetError",
    "compile_subset",
    "list_samples",
    "load",
    "load_subset",
    "parquet_path",
    "sample_meta",
]

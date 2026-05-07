"""MCP stdio server for the Focal Budget paper.

Exposes a curated tool surface so readers of Ross et al. (2026) can:

Discovery
    * ``list_samples`` — enumerate the three bundled samples.
    * ``describe_dataset`` — codebook metadata for a sample (+ optional
      variables filter).
    * ``list_variables`` — lightweight column listing with dtype and missing.
    * ``list_replication_labels`` — every paper-replication label available.

Summary
    * ``summary_stats`` — per-variable stats (optionally grouped).
    * ``crosstab`` — 2-way table with optional row proportions.
    * ``balance_test`` — paper-style balance across the three treatment arms.

Regression
    * ``run_feols`` — general FEOLS regression with HC1 / cluster / multi-FE.
    * ``compare_samples`` — same spec across samples, returned side-by-side.
    * ``replicate_table`` — paper-exact spec for a given label.
    * ``validation_regression`` / ``replicate_validation`` — instrument
      validation tools.

Figures
    * ``figure`` — dispatch to one of the four curated plots.

Each tool returns JSON-serialisable content and, where applicable, a
``text/markdown`` preview plus a ``path`` for figure outputs.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import asdict, is_dataclass
from typing import Any, Optional

import mcp.server.stdio
import mcp.types as types
from mcp.server import Server
from mcp.server.models import InitializationOptions
from mcp.server import NotificationOptions

from . import __version__
from . import codebook as _codebook
from . import data as _data
from . import figures as _figures
from . import regression as _reg
from . import specs as _specs
from . import summary as _summary
from . import validation as _validation


logger = logging.getLogger("focal_budget_mcp")

SERVER_NAME = "focal-budget-mcp"

# ---------------------------------------------------------------------------
# Tool surface
# ---------------------------------------------------------------------------

TOOLS: list[types.Tool] = [
    types.Tool(
        name="list_samples",
        description=(
            "List the three bundled samples (practitioners, mturk, ai_gss2024) "
            "with descriptive labels and short descriptions."
        ),
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="describe_dataset",
        description=(
            "Return codebook metadata for a sample. If `variables` is given, "
            "only those are returned. If the codebook YAML is absent a "
            "skeleton is generated from the parquet and returned in-memory."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "sample": {"type": "string", "enum": ["practitioners", "mturk", "ai_gss2024"]},
                "variables": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["sample"],
        },
    ),
    types.Tool(
        name="list_variables",
        description=(
            "Return the column names of the sample with dtype, non-null count, "
            "and missing count. Lighter than describe_dataset."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "sample": {"type": "string", "enum": ["practitioners", "mturk", "ai_gss2024"]},
            },
            "required": ["sample"],
        },
    ),
    types.Tool(
        name="list_replication_labels",
        description=(
            "Enumerate every paper-replication label that replicate_table "
            "will accept (e.g. tab:base_vs_wz/mturk/wz)."
        ),
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="summary_stats",
        description=(
            "Per-variable summary statistics. For numeric columns: n, mean, "
            "std, quartiles, min/max. For categorical: level counts. Optional "
            "group_by produces one block per group. Optional `subset` applies "
            "a whitelisted pandas-style filter (==, !=, <, >, in, and/or/not)."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "sample": {"type": "string", "enum": ["practitioners", "mturk", "ai_gss2024"]},
                "variables": {"type": "array", "items": {"type": "string"}},
                "group_by": {"type": "array", "items": {"type": "string"}},
                "subset": {"type": "string"},
            },
            "required": ["sample", "variables"],
        },
    ),
    types.Tool(
        name="crosstab",
        description=(
            "Two-way contingency table. If `proportions` is true the rows sum "
            "to 1 (row proportions)."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "sample": {"type": "string", "enum": ["practitioners", "mturk", "ai_gss2024"]},
                "row_var": {"type": "string"},
                "col_var": {"type": "string"},
                "subset": {"type": "string"},
                "proportions": {"type": "boolean", "default": False},
            },
            "required": ["sample", "row_var", "col_var"],
        },
    ),
    types.Tool(
        name="balance_test",
        description=(
            "Paper-style balance: for each variable, the mean in each of the "
            "three treatment arms (Control / Perform / Priority) and a "
            "p-value from a joint Wald test of priority = perform = 0 in an "
            "OLS with Focal fixed effects and HC1 SEs."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "sample": {"type": "string", "enum": ["practitioners", "mturk", "ai_gss2024"]},
                "variables": {"type": "array", "items": {"type": "string"}},
                "subset": {"type": "string"},
            },
            "required": ["sample"],
        },
    ),
    types.Tool(
        name="run_feols",
        description=(
            "General FEOLS regression. outcome ~ treatments + controls | "
            "fixed_effects with HC1 (or HC0/HC2/HC3) or cluster-robust SEs. "
            "Interaction terms 'a:b' and 'a*b' are expanded automatically. "
            "String/factor controls are expanded to drop-first dummies."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "sample": {"type": "string", "enum": ["practitioners", "mturk", "ai_gss2024"]},
                "outcome": {"type": "string"},
                "treatments": {"type": "array", "items": {"type": "string"}, "default": []},
                "controls": {"type": "array", "items": {"type": "string"}, "default": []},
                "fixed_effects": {"type": "array", "items": {"type": "string"}, "default": ["Focal"]},
                "cluster": {"type": "array", "items": {"type": "string"}},
                "subset": {"type": "string"},
                "se": {"type": "string", "enum": ["HC0", "HC1", "HC2", "HC3", "NONROBUST"], "default": "HC1"},
            },
            "required": ["sample", "outcome"],
        },
    ),
    types.Tool(
        name="compare_samples",
        description=(
            "Run the same spec across samples and return a side-by-side "
            "result set. Defaults to all three samples. Per-sample subsets "
            "can be passed in `subsets` (e.g. {\"mturk\": \"Lebronpresident == 0\"})."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "outcome": {"type": "string"},
                "treatments": {"type": "array", "items": {"type": "string"}},
                "controls": {"type": "array", "items": {"type": "string"}, "default": []},
                "fixed_effects": {"type": "array", "items": {"type": "string"}, "default": ["Focal"]},
                "samples": {"type": "array", "items": {"type": "string"}},
                "subsets": {"type": "object"},
            },
            "required": ["outcome", "treatments"],
        },
    ),
    types.Tool(
        name="replicate_table",
        description=(
            "Replicate a paper regression by label. Use list_replication_labels "
            "to see the available labels (e.g. tab:base_vs_wz/ai_gss2024/wz)."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "label": {"type": "string"},
            },
            "required": ["label"],
        },
    ),
    types.Tool(
        name="validation_regression",
        description=(
            "Instrument-validation regression. `outcome` must be one of the "
            "sample's validation outcomes (see list_variables or describe_dataset). "
            "Regresses outcome on priority + perform with Focal FE by default."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "sample": {"type": "string", "enum": ["practitioners", "mturk", "ai_gss2024"]},
                "outcome": {"type": "string"},
                "controls": {"type": "array", "items": {"type": "string"}, "default": []},
                "fixed_effects": {"type": "array", "items": {"type": "string"}, "default": ["Focal"]},
                "cluster": {"type": "array", "items": {"type": "string"}},
                "subset": {"type": "string"},
                "se": {"type": "string", "default": "HC1"},
            },
            "required": ["sample", "outcome"],
        },
    ),
    types.Tool(
        name="replicate_validation",
        description=(
            "Paper-exact instrument-validation spec for a named outcome "
            "(e.g. sample='mturk', outcome='post_performance')."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "sample": {"type": "string", "enum": ["practitioners", "mturk", "ai_gss2024"]},
                "outcome": {"type": "string"},
                "with_controls": {"type": "boolean", "default": True},
            },
            "required": ["sample", "outcome"],
        },
    ),
    types.Tool(
        name="figure",
        description=(
            "Generate a curated figure. kind ∈ {forest, allocation_dist, "
            "means_focal_arm, balance}. The figure is written to a local "
            "PNG and the path is returned; the MCP client can surface it."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["forest", "allocation_dist", "means_focal_arm", "balance"],
                },
                "sample": {"type": "string", "enum": ["practitioners", "mturk", "ai_gss2024"]},
                "outcome": {"type": "string", "default": "y"},
                "samples": {"type": "array", "items": {"type": "string"}},
                "subset": {"type": "string"},
                "variables": {"type": "array", "items": {"type": "string"}},
                "with_controls": {"type": "boolean", "default": True},
                "title": {"type": "string"},
            },
            "required": ["kind"],
        },
    ),
]


# ---------------------------------------------------------------------------
# Tool dispatch
# ---------------------------------------------------------------------------

def _to_json(obj: Any) -> str:
    """JSON-encode dataclasses and numpy types."""
    def default(o):
        if is_dataclass(o):
            return asdict(o)
        try:
            import numpy as np
            if isinstance(o, (np.integer,)):
                return int(o)
            if isinstance(o, (np.floating,)):
                return float(o)
            if isinstance(o, (np.ndarray,)):
                return o.tolist()
        except ModuleNotFoundError:
            pass
        return str(o)
    return json.dumps(obj, default=default, indent=2)


def _dispatch(name: str, args: dict) -> Any:
    if name == "list_samples":
        return [
            {"sample": s, **_data.sample_meta(s)}
            for s in _data.list_samples()
        ]

    if name == "describe_dataset":
        return _codebook.describe_variables(args["sample"], args.get("variables"))

    if name == "list_variables":
        df = _data.load(args["sample"])
        return {
            "sample": args["sample"],
            "columns": [
                {
                    "name": c,
                    "dtype": str(df[c].dtype),
                    "n": int(df[c].notna().sum()),
                    "n_missing": int(df[c].isna().sum()),
                }
                for c in df.columns
            ],
        }

    if name == "list_replication_labels":
        return {"labels": _specs.list_replication_labels()}

    if name == "summary_stats":
        return _summary.summary_stats(
            sample=args["sample"],
            variables=args["variables"],
            group_by=args.get("group_by"),
            subset=args.get("subset"),
        )

    if name == "crosstab":
        return _summary.crosstab(
            sample=args["sample"],
            row_var=args["row_var"],
            col_var=args["col_var"],
            subset=args.get("subset"),
            proportions=args.get("proportions", False),
        )

    if name == "balance_test":
        return _summary.balance_test(
            sample=args["sample"],
            variables=args.get("variables"),
            subset=args.get("subset"),
        )

    if name == "run_feols":
        return _reg.run_feols(
            sample=args["sample"],
            outcome=args["outcome"],
            treatments=args.get("treatments", []),
            controls=args.get("controls", []),
            fixed_effects=args.get("fixed_effects", ["Focal"]),
            cluster=args.get("cluster"),
            subset=args.get("subset"),
            se=args.get("se", "HC1"),
        )

    if name == "compare_samples":
        return _reg.compare_samples(
            outcome=args["outcome"],
            treatments=args["treatments"],
            controls=args.get("controls", []),
            fixed_effects=args.get("fixed_effects", ["Focal"]),
            samples=args.get("samples", ("practitioners", "mturk", "ai_gss2024")),
            subsets=args.get("subsets"),
        )

    if name == "replicate_table":
        spec = _specs.get_spec(args["label"])
        return _reg.run(spec).to_dict()

    if name == "validation_regression":
        return _validation.validation_regression(
            sample=args["sample"],
            outcome=args["outcome"],
            controls=args.get("controls", []),
            fixed_effects=args.get("fixed_effects", ("Focal",)),
            cluster=args.get("cluster"),
            subset=args.get("subset"),
            se=args.get("se", "HC1"),
        ).to_dict()

    if name == "replicate_validation":
        return _validation.replicate_validation(
            sample=args["sample"],
            outcome=args["outcome"],
            with_controls=args.get("with_controls", True),
        ).to_dict()

    if name == "figure":
        kind = args["kind"]
        if kind == "forest":
            return _figures.forest_plot_treatment_effects(
                samples=tuple(args.get("samples") or ("practitioners", "mturk", "ai_gss2024")),
                outcome=args.get("outcome", "y"),
                with_controls=args.get("with_controls", True),
                title=args.get("title", "Treatment effects on focal budget allocation"),
            )
        if kind == "allocation_dist":
            return _figures.allocation_distribution(
                sample=args["sample"],
                outcome=args.get("outcome", "y"),
                subset=args.get("subset"),
                title=args.get("title"),
            )
        if kind == "means_focal_arm":
            return _figures.treatment_means_by_focal(
                sample=args["sample"],
                outcome=args.get("outcome", "y"),
                subset=args.get("subset"),
                title=args.get("title"),
            )
        if kind == "balance":
            return _figures.balance_plot(
                sample=args["sample"],
                variables=args.get("variables"),
                subset=args.get("subset"),
                title=args.get("title"),
            )
        raise ValueError(f"Unknown figure kind: {kind!r}")

    raise ValueError(f"Unknown tool: {name!r}")


# ---------------------------------------------------------------------------
# Server wiring
# ---------------------------------------------------------------------------

def build_server() -> Server:
    server: Server = Server(SERVER_NAME)

    @server.list_tools()
    async def _list_tools() -> list[types.Tool]:
        return TOOLS

    @server.call_tool()
    async def _call_tool(name: str, arguments: Optional[dict]) -> list[types.TextContent]:
        args = arguments or {}
        try:
            result = _dispatch(name, args)
        except Exception as e:  # noqa: BLE001 — surface as tool error
            logger.exception("Tool %s failed", name)
            return [
                types.TextContent(
                    type="text",
                    text=f"ERROR in {name}: {type(e).__name__}: {e}",
                )
            ]
        return [types.TextContent(type="text", text=_to_json(result))]

    return server


async def _run_stdio() -> None:
    server = build_server()
    async with mcp.server.stdio.stdio_server() as (read, write):
        await server.run(
            read,
            write,
            InitializationOptions(
                server_name=SERVER_NAME,
                server_version=__version__,
                capabilities=server.get_capabilities(
                    notification_options=NotificationOptions(),
                    experimental_capabilities={},
                ),
            ),
        )


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("FOCAL_BUDGET_LOG", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    asyncio.run(_run_stdio())


if __name__ == "__main__":
    main()

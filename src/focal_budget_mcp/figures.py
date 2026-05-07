"""Curated figure generators.

Four replication-focused plots using the project's navy (#000080) / pink
(#FF1493) palette. All plots are rendered with matplotlib and saved to
the MCP session's figure cache; the path is returned so the MCP server
can surface the file to the client.

All public functions return a ``{"path": "...", "caption": "..."}`` dict
so the server can ship both the file and a descriptive caption back.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from . import data as _data
from . import regression as _reg
from . import summary as _summary

# Project palette (mirrors .claude/rules/figure-style.md)
PALETTE = {
    "navy": "#000080",
    "pink": "#FF1493",
    "teal": "#2A9D8F",
    "orange": "#D4780A",
    "purple": "#6A3D9A",
    "slate": "#708090",
}


# ---------------------------------------------------------------------------
# Figure cache
# ---------------------------------------------------------------------------

_DEFAULT_CACHE = Path(tempfile.gettempdir()) / "focal_budget_mcp_figs"


def figure_cache_dir() -> Path:
    p = Path(os.environ.get("FOCAL_BUDGET_FIG_DIR") or _DEFAULT_CACHE)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _new_fig_path(name: str, ext: str = "png") -> Path:
    import uuid
    return figure_cache_dir() / f"{name}_{uuid.uuid4().hex[:8]}.{ext}"


# ---------------------------------------------------------------------------
# Shared theme
# ---------------------------------------------------------------------------

def _apply_clean_theme(ax):
    """Approximate the project's theme_clean for matplotlib.

    Mirrors the R ggplot2 theme in .claude/rules/figure-style.md:
    white background, no grid, visible axis lines, no top/right spines.
    """
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("black")
        ax.spines[side].set_linewidth(0.4)
    ax.grid(False)
    ax.tick_params(colors="black")


# ---------------------------------------------------------------------------
# Figure 1: Forest plot of treatment effects
# ---------------------------------------------------------------------------

def forest_plot_treatment_effects(
    samples: Sequence[str] = ("practitioners", "mturk", "ai_gss2024"),
    outcome: str = "y",
    with_controls: bool = True,
    title: Optional[str] = "Treatment effects on focal budget allocation",
    path: Optional[str] = None,
) -> dict:
    """Forest plot: point estimate + 95% CI for priority and perform across samples.

    Runs the main focal-budget regression for each sample, extracts the
    priority and perform coefficients, and draws a two-column forest plot.
    """
    import matplotlib.pyplot as plt

    rows = []
    for sample in samples:
        spec = _reg.RegSpec(
            sample=sample,
            outcome=outcome,
            treatments=("priority", "perform"),
            controls=tuple(
                _data.load(sample).columns.intersection(
                    ["Female", "masters", "city", "deptOther", "deptBudget",
                     "age", "education", "primaryjob", "tenure",
                     "age_35_44", "age_45_54", "age_55_64", "age_65plus",
                     "educ_hs", "educ_some_college", "educ_ba", "educ_grad"]
                )
            ) if with_controls else (),
            fixed_effects=("Focal",),
            subset="Lebronpresident == 0" if sample == "mturk" else None,
            se="HC1",
        )
        res = _reg.run(spec)
        coef_map = {c["term"]: c for c in res.coefficients}
        for term in ("priority", "perform"):
            if term not in coef_map:
                continue
            c = coef_map[term]
            rows.append({
                "sample": sample,
                "term": term,
                "estimate": c["estimate"],
                "lo": c["ci_low"],
                "hi": c["ci_high"],
            })
    tidy = pd.DataFrame(rows)

    # Layout: samples on y, two columns (priority, perform)
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.8 + 0.6 * len(samples)),
                             sharey=True)
    for ax, term, colour in zip(axes, ("priority", "perform"),
                                (PALETTE["navy"], PALETTE["pink"])):
        sub = tidy[tidy["term"] == term].reset_index(drop=True)
        ys = np.arange(len(sub))[::-1]
        ax.errorbar(
            sub["estimate"], ys,
            xerr=[sub["estimate"] - sub["lo"], sub["hi"] - sub["estimate"]],
            fmt="o", color=colour, ecolor=colour,
            elinewidth=1.2, capsize=3, markersize=6,
        )
        ax.axvline(0, color="black", linewidth=0.4, linestyle="-")
        ax.set_yticks(ys)
        ax.set_yticklabels(sub["sample"])
        ax.set_xlabel(f"Coefficient on {term}")
        ax.set_title(term.capitalize(), color=colour)
        _apply_clean_theme(ax)

    if title:
        fig.suptitle(title, y=0.99)
    fig.tight_layout()

    out = Path(path) if path else _new_fig_path("forest_te")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {
        "path": str(out),
        "caption": (
            f"Forest plot of priority and perform coefficients on {outcome} "
            f"across {', '.join(samples)}"
            + (" (with controls)." if with_controls else " (no controls).")
        ),
    }


# ---------------------------------------------------------------------------
# Figure 2: Allocation distribution by treatment arm
# ---------------------------------------------------------------------------

def allocation_distribution(
    sample: str,
    outcome: str = "y",
    subset: Optional[str] = None,
    title: Optional[str] = None,
    path: Optional[str] = None,
) -> dict:
    """Density overlay of allocation outcome by treatment arm (Control / Perform / Priority)."""
    import matplotlib.pyplot as plt

    df = _data.load_subset(sample, subset).copy()
    df = df.dropna(subset=[outcome, "priority", "perform"]).copy()
    df["_arm"] = np.where(df["perform"] == 1, "Perform",
                   np.where(df["priority"] == 1, "Priority", "Control"))

    fig, ax = plt.subplots(figsize=(8, 5))
    arm_colours = {
        "Control": PALETTE["slate"],
        "Perform": PALETTE["pink"],
        "Priority": PALETTE["navy"],
    }
    for arm, colour in arm_colours.items():
        s = df.loc[df["_arm"] == arm, outcome].astype(float)
        if s.empty:
            continue
        # Histogram for distributional shape; density for comparability
        ax.hist(s, bins=20, density=True, alpha=0.35, color=colour, label=arm)
        # Overlay mean as a vertical tick labelled in its own colour
        m = float(s.mean())
        ax.axvline(m, color=colour, linewidth=1.2)
        ax.text(m, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 1,
                f" {arm}\n mean={m:,.0f}",
                color=colour, va="top", ha="left", fontsize=9)

    ax.set_xlabel(outcome)
    ax.set_ylabel("density")
    if title is None:
        title = f"{outcome} by treatment arm ({sample})"
    ax.set_title(title)
    _apply_clean_theme(ax)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()

    out = Path(path) if path else _new_fig_path("allocation_dist")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {
        "path": str(out),
        "caption": (
            f"Distribution of {outcome} by treatment arm in {sample} "
            "with means marked."
        ),
    }


# ---------------------------------------------------------------------------
# Figure 3: Treatment means by Focal × Arm (9 cells)
# ---------------------------------------------------------------------------

def treatment_means_by_focal(
    sample: str,
    outcome: str = "y",
    subset: Optional[str] = None,
    title: Optional[str] = None,
    path: Optional[str] = None,
) -> dict:
    """Bar chart of mean(outcome) within each Focal × Arm cell (9 bars)."""
    import matplotlib.pyplot as plt

    df = _data.load_subset(sample, subset).copy()
    df = df.dropna(subset=[outcome, "priority", "perform", "Focal"]).copy()
    df["_arm"] = np.where(df["perform"] == 1, "Perform",
                   np.where(df["priority"] == 1, "Priority", "Control"))

    arms = ["Control", "Perform", "Priority"]
    focals = sorted(df["Focal"].dropna().unique().tolist(), key=str)
    means = (
        df.groupby(["Focal", "_arm"])[outcome].mean().unstack("_arm")
        .reindex(index=focals, columns=arms)
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(focals))
    width = 0.25
    arm_colours = {
        "Control": PALETTE["slate"],
        "Perform": PALETTE["pink"],
        "Priority": PALETTE["navy"],
    }
    for i, arm in enumerate(arms):
        ax.bar(
            x + (i - 1) * width, means[arm].values,
            width=width, color=arm_colours[arm], label=arm, edgecolor="black",
            linewidth=0.4,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([str(f) for f in focals])
    ax.set_xlabel("Focal department")
    ax.set_ylabel(f"Mean {outcome}")
    if title is None:
        title = f"Mean {outcome} by Focal × Arm ({sample})"
    ax.set_title(title)
    _apply_clean_theme(ax)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()

    out = Path(path) if path else _new_fig_path("means_focal_arm")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {
        "path": str(out),
        "caption": (
            f"Mean {outcome} for each Focal × Treatment-arm cell in {sample}."
        ),
    }


# ---------------------------------------------------------------------------
# Figure 4: Balance visualization (means + p-values)
# ---------------------------------------------------------------------------

def balance_plot(
    sample: str,
    variables: Optional[Sequence[str]] = None,
    subset: Optional[str] = None,
    title: Optional[str] = None,
    path: Optional[str] = None,
) -> dict:
    """Horizontal bar chart of each balance variable's mean by arm,
    annotated with the joint-Wald p-value.
    """
    import matplotlib.pyplot as plt

    result = _summary.balance_test(sample, variables=variables, subset=subset)
    rows = [r for r in result["rows"] if r.get("means")]
    if not rows:
        raise ValueError("No numeric balance variables produced a result.")

    arms = result["arms"]
    var_names = [r["variable"] for r in rows]
    arm_colours = {
        "Control": PALETTE["slate"],
        "Perform": PALETTE["pink"],
        "Priority": PALETTE["navy"],
    }
    values = np.array([[r["means"].get(a, np.nan) for a in arms] for r in rows])

    y = np.arange(len(var_names))
    height = 0.25
    fig, ax = plt.subplots(figsize=(8, 0.6 + 0.55 * len(var_names)))
    for i, arm in enumerate(arms):
        ax.barh(
            y + (i - 1) * height, values[:, i],
            height=height, color=arm_colours[arm], label=arm, edgecolor="black",
            linewidth=0.4,
        )

    for j, r in enumerate(rows):
        p = r.get("p_value_joint")
        if p is not None:
            ax.text(
                ax.get_xlim()[1] if ax.get_xlim()[1] else 1.0,
                y[j], f"  p={p:.3f}",
                va="center", ha="left", fontsize=9,
            )

    ax.set_yticks(y)
    ax.set_yticklabels(var_names)
    ax.set_xlabel("Mean (numeric variables)")
    if title is None:
        title = f"Balance across arms ({sample})"
    ax.set_title(title)
    _apply_clean_theme(ax)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()

    out = Path(path) if path else _new_fig_path("balance_plot")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {
        "path": str(out),
        "caption": (
            f"Covariate balance across arms in {sample}; p-values from a joint "
            "Wald test of priority = perform = 0 with Focal fixed effects and "
            "HC1 SEs."
        ),
    }


__all__ = [
    "PALETTE",
    "allocation_distribution",
    "balance_plot",
    "figure_cache_dir",
    "forest_plot_treatment_effects",
    "treatment_means_by_focal",
]

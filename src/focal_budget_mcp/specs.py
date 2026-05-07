"""Paper-replication spec registry.

Every entry reproduces a result reported in the manuscript. Labels match
the LaTeX ``\\label{tab:...}`` values in ``manuscript/`` where applicable.

Calling ``replicate_table(label)`` or ``replicate_validation(sample, outcome)``
looks up an entry here, constructs a :class:`~focal_budget_mcp.regression.RegSpec`,
and dispatches to the regression engine.

If the paper ever adds new specs (e.g., new columns in Table 1), append
them here and add a matching row to ``tests/test_replication.py``.
"""

from __future__ import annotations

from typing import Optional

from .regression import RegSpec


# ---------------------------------------------------------------------------
# Control variable rosters (match Analysis/code/Tables_FEOLS.R and CLAUDE.md)
# ---------------------------------------------------------------------------

CONTROLS: dict[str, list[str]] = {
    "practitioners": ["Female", "masters", "city", "deptOther", "deptBudget"],
    "mturk": ["Female", "age", "education", "primaryjob", "tenure"],
    "ai_gss2024": [
        "Female",
        "age_35_44",
        "age_45_54",
        "age_55_64",
        "age_65plus",
        "educ_hs",
        "educ_some_college",
        "educ_ba",
        "educ_grad",
    ],
}

# Subsets. mTurk analyses exclude respondents who failed the LeBron check.
PAPER_SUBSETS: dict[str, str] = {
    "mturk": "Lebronpresident == 0",
}


# ---------------------------------------------------------------------------
# Main table: Table tab:base_vs_wz (6 columns)
#   (1) Practitioners, base
#   (2) Practitioners, with controls
#   (3) mTurk, base
#   (4) mTurk, with controls
#   (5) AI GSS2024, base
#   (6) AI GSS2024, with controls
# ---------------------------------------------------------------------------

def _main_spec(sample: str, with_controls: bool) -> RegSpec:
    controls = CONTROLS[sample] if with_controls else []
    return RegSpec(
        sample=sample,
        outcome="y",
        treatments=("priority", "perform"),
        controls=tuple(controls),
        fixed_effects=("Focal",),
        subset=PAPER_SUBSETS.get(sample),
        se="HC1",
        label="tab:base_vs_wz",
        notes=(
            "Main focal-budget FEOLS regression: y ~ priority + perform | Focal "
            "with HC1 SEs. "
            + ("With demographic controls." if with_controls else "Base specification.")
        ),
    )


# ---------------------------------------------------------------------------
# Validation table: tab:iv_val_combined
#
# The "instrument-validation" regressions share the RHS (priority + perform |
# Focal, same sample controls) but swap the outcome. The outcomes available
# per sample differ; see CLAUDE.md:
#
#   Practitioners : performQ, align
#   mTurk         : post_performance, qualityofperfindicator,
#                   post_priority, qualityofpriorityindicator
#   AI GSS2024    : rating_perform, rating_prior
# ---------------------------------------------------------------------------

VALIDATION_OUTCOMES: dict[str, list[str]] = {
    "practitioners": ["performQ", "align", "correct"],
    "mturk": [
        "post_performance",
        "qualityofperfindicator",
        "post_priority",
        "qualityofpriorityindicator",
    ],
    "ai_gss2024": ["rating_perform", "rating_prior"],
}


def _validation_spec(sample: str, outcome: str, with_controls: bool) -> RegSpec:
    if outcome not in VALIDATION_OUTCOMES.get(sample, []):
        raise ValueError(
            f"Validation outcome {outcome!r} is not defined for sample "
            f"{sample!r}. Valid choices: {VALIDATION_OUTCOMES.get(sample, [])}."
        )
    controls = CONTROLS[sample] if with_controls else []
    return RegSpec(
        sample=sample,
        outcome=outcome,
        treatments=("priority", "perform"),
        controls=tuple(controls),
        fixed_effects=("Focal",),
        subset=PAPER_SUBSETS.get(sample),
        se="HC1",
        label=f"tab:iv_val_combined/{sample}/{outcome}",
        notes=(
            f"Instrument-validation regression for {sample}: "
            f"{outcome} ~ priority + perform | Focal with HC1 SEs. "
            + ("With demographic controls." if with_controls else "Base specification.")
        ),
    )


# ---------------------------------------------------------------------------
# Round-difference table (practitioners only)
#
# Practitioners completed the exercise twice (round 1 and round 2). We expose
# three outcome variants so readers can explore what happened between rounds:
#   y     : round-1 focal allocation
#   y_2   : round-2 focal allocation
#   ydiff : y_2 - y
# ---------------------------------------------------------------------------

PRACTITIONER_ROUND_OUTCOMES = ["y", "y_2", "ydiff"]


def _round_spec(outcome: str, with_controls: bool) -> RegSpec:
    if outcome not in PRACTITIONER_ROUND_OUTCOMES:
        raise ValueError(
            f"Round outcome {outcome!r} not available. "
            f"Choose from {PRACTITIONER_ROUND_OUTCOMES}."
        )
    controls = CONTROLS["practitioners"] if with_controls else []
    return RegSpec(
        sample="practitioners",
        outcome=outcome,
        treatments=("priority", "perform"),
        controls=tuple(controls),
        fixed_effects=("Focal",),
        se="HC1",
        label=f"tab:practitioner_rounds/{outcome}",
        notes=(
            "Practitioner round-over-round regression. "
            + ("With demographic controls." if with_controls else "Base specification.")
        ),
    )


# ---------------------------------------------------------------------------
# Registry entry points
# ---------------------------------------------------------------------------

def list_replication_labels() -> list[str]:
    """Return all paper-spec labels available for replication."""
    labels = []
    # Main table (6 columns)
    for sample in ("practitioners", "mturk", "ai_gss2024"):
        for wc in (False, True):
            suffix = "wz" if wc else "base"
            labels.append(f"tab:base_vs_wz/{sample}/{suffix}")
    # Validation table
    for sample, outcomes in VALIDATION_OUTCOMES.items():
        for outcome in outcomes:
            for wc in (False, True):
                suffix = "wz" if wc else "base"
                labels.append(f"tab:iv_val_combined/{sample}/{outcome}/{suffix}")
    # Practitioner rounds
    for outcome in PRACTITIONER_ROUND_OUTCOMES:
        for wc in (False, True):
            suffix = "wz" if wc else "base"
            labels.append(f"tab:practitioner_rounds/{outcome}/{suffix}")
    return labels


def get_spec(label: str) -> RegSpec:
    """Resolve a label like ``tab:base_vs_wz/mturk/wz`` to a RegSpec."""
    parts = label.split("/")
    head = parts[0]

    if head == "tab:base_vs_wz":
        if len(parts) != 3:
            raise ValueError(
                f"Expected label form 'tab:base_vs_wz/<sample>/<base|wz>', got {label!r}"
            )
        _, sample, kind = parts
        if sample not in CONTROLS:
            raise ValueError(f"Unknown sample: {sample}")
        if kind not in ("base", "wz"):
            raise ValueError(f"Unknown spec kind {kind!r}")
        return _main_spec(sample, with_controls=(kind == "wz"))

    if head == "tab:iv_val_combined":
        if len(parts) != 4:
            raise ValueError(
                f"Expected 'tab:iv_val_combined/<sample>/<outcome>/<base|wz>', got {label!r}"
            )
        _, sample, outcome, kind = parts
        return _validation_spec(sample, outcome, with_controls=(kind == "wz"))

    if head == "tab:practitioner_rounds":
        if len(parts) != 3:
            raise ValueError(
                f"Expected 'tab:practitioner_rounds/<outcome>/<base|wz>', got {label!r}"
            )
        _, outcome, kind = parts
        return _round_spec(outcome, with_controls=(kind == "wz"))

    raise ValueError(
        f"Unknown replication label: {label!r}. "
        f"Call list_replication_labels() to see all available."
    )


# Convenience dispatchers used by server tools ------------------------------

def spec_main_table(sample: str, with_controls: bool = True) -> RegSpec:
    return _main_spec(sample, with_controls)


def spec_validation(sample: str, outcome: str, with_controls: bool = True) -> RegSpec:
    return _validation_spec(sample, outcome, with_controls)


def spec_practitioner_round(outcome: str, with_controls: bool = True) -> RegSpec:
    return _round_spec(outcome, with_controls)


__all__ = [
    "CONTROLS",
    "PAPER_SUBSETS",
    "PRACTITIONER_ROUND_OUTCOMES",
    "VALIDATION_OUTCOMES",
    "get_spec",
    "list_replication_labels",
    "spec_main_table",
    "spec_practitioner_round",
    "spec_validation",
]

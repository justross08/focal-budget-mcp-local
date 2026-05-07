"""Instrument-validation regressions.

The paper reports a separate table (``tab:iv_val_combined``) that checks whether
respondents perceived the Performance and Priority treatments as intended. For
each sample there is a whitelisted set of validation outcomes — see
:data:`~focal_budget_mcp.specs.VALIDATION_OUTCOMES`.

Two public entry points:

* :func:`validation_regression` — flexible spec. Accepts any outcome in the
  sample's whitelist and lets the caller add controls / fixed effects /
  clustering on top of the ``priority + perform`` treatment indicators.
* :func:`replicate_validation` — paper-exact spec for a named outcome.
"""

from __future__ import annotations

from typing import Optional, Sequence

from . import specs as _specs
from .regression import RegResult, RegSpec, run


def _check_outcome(sample: str, outcome: str) -> None:
    allowed = _specs.VALIDATION_OUTCOMES.get(sample, [])
    if not allowed:
        raise ValueError(
            f"Sample {sample!r} has no validation outcomes defined."
        )
    if outcome not in allowed:
        raise ValueError(
            f"Validation outcome {outcome!r} is not defined for sample "
            f"{sample!r}. Valid choices: {allowed}."
        )


def validation_regression(
    sample: str,
    outcome: str,
    controls: Optional[Sequence[str]] = None,
    fixed_effects: Sequence[str] = ("Focal",),
    cluster: Optional[Sequence[str]] = None,
    subset: Optional[str] = None,
    se: str = "HC1",
) -> RegResult:
    """General instrument-validation regression.

    Regresses ``outcome`` on the two treatment indicators (``priority``,
    ``perform``) absorbing ``fixed_effects`` (default: ``Focal``) with the
    caller's choice of controls, clusters, and SE type. ``outcome`` must be in
    the sample's :data:`VALIDATION_OUTCOMES` whitelist.
    """
    _check_outcome(sample, outcome)
    spec = RegSpec(
        sample=sample,
        outcome=outcome,
        treatments=("priority", "perform"),
        controls=tuple(controls or ()),
        fixed_effects=tuple(fixed_effects),
        cluster=tuple(cluster) if cluster else None,
        subset=subset if subset is not None else _specs.PAPER_SUBSETS.get(sample),
        se=se,
        label=f"validation/{sample}/{outcome}",
        notes=(
            f"Instrument-validation regression: {outcome} ~ "
            "priority + perform | " + ",".join(fixed_effects)
        ),
    )
    return run(spec)


def replicate_validation(
    sample: str,
    outcome: str,
    with_controls: bool = True,
) -> RegResult:
    """Run the exact paper specification for a named validation outcome."""
    _check_outcome(sample, outcome)
    spec = _specs.spec_validation(sample, outcome, with_controls=with_controls)
    return run(spec)


__all__ = [
    "replicate_validation",
    "validation_regression",
]

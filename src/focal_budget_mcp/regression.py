"""Regression engine.

Wraps ``statsmodels`` and ``linearmodels`` so that the MCP server can expose
a single ``run_feols`` tool whose semantics match the paper's ``feols``
specifications as closely as practical:

* Default: HC1 heteroskedasticity-robust SEs, one or more fixed-effect
  dimensions absorbed, and arbitrary controls on the RHS.
* Clustered SEs: pass ``cluster`` (column name or list of column names).
* Multi-way FE: pass a list of column names to ``fixed_effects``.
* Interactions: include ``"a:b"`` or ``"a*b"`` tokens in ``treatments`` or
  ``controls``. They are expanded via a small local formula builder that
  creates the explicit product columns. This keeps us off of patsy for
  the hot path and keeps the JSON-serialisable spec honest.

The single-FE / HC1 path uses ``statsmodels.OLS.fit(cov_type='HC1')`` to
match the default ``feols(... |, vcov='hetero')`` behaviour. Multi-way FE
and clustering use ``linearmodels.PanelOLS`` with entity-effects. Users
should expect close but not bit-identical agreement with ``fixest`` —
small-sample adjustments differ. See README for engine notes.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from . import data as _data


# ---------------------------------------------------------------------------
# Spec dataclass — this is what replicate_table and run_feols share
# ---------------------------------------------------------------------------

@dataclass
class RegSpec:
    sample: str
    outcome: str
    treatments: Sequence[str] = ()
    controls: Sequence[str] = ()
    fixed_effects: Sequence[str] = ("Focal",)
    cluster: Optional[Sequence[str]] = None
    subset: Optional[str] = None
    se: str = "HC1"  # HC0, HC1, HC3, cluster (implied if cluster != None)
    label: Optional[str] = None  # paper table label, optional
    notes: Optional[str] = None

    def as_formula(self) -> str:
        rhs_parts = list(self.treatments) + list(self.controls)
        rhs = " + ".join(rhs_parts) if rhs_parts else "1"
        fe = " | ".join(self.fixed_effects) if self.fixed_effects else ""
        if fe:
            return f"{self.outcome} ~ {rhs} | {fe}"
        return f"{self.outcome} ~ {rhs}"


# ---------------------------------------------------------------------------
# Formula helpers — expand "a:b" and "a*b" into explicit product columns
# ---------------------------------------------------------------------------

def _expand_terms(
    terms: Iterable[str],
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """Return (augmented_df, expanded_term_names).

    ``a:b`` → adds column ``a:b`` (product).
    ``a*b`` → adds main effects ``a``, ``b`` and interaction ``a:b``.
    Anything else is treated as a bare column reference.
    """
    out = df
    names: list[str] = []
    for t in terms:
        if "*" in t:
            lhs, rhs = [s.strip() for s in t.split("*", 1)]
            _require_cols(df, [lhs, rhs], context=f"term {t!r}")
            inter = f"{lhs}:{rhs}"
            if inter not in out.columns:
                out = out.copy()
                out[inter] = _as_numeric(out[lhs]) * _as_numeric(out[rhs])
            for name in (lhs, rhs, inter):
                if name not in names:
                    names.append(name)
        elif ":" in t:
            lhs, rhs = [s.strip() for s in t.split(":", 1)]
            _require_cols(df, [lhs, rhs], context=f"term {t!r}")
            inter = f"{lhs}:{rhs}"
            if inter not in out.columns:
                out = out.copy()
                out[inter] = _as_numeric(out[lhs]) * _as_numeric(out[rhs])
            if inter not in names:
                names.append(inter)
        else:
            _require_cols(df, [t], context=f"term {t!r}")
            if t not in names:
                names.append(t)
    return out, names


def _require_cols(df: pd.DataFrame, cols: Iterable[str], context: str = "") -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        ctx = f" ({context})" if context else ""
        raise ValueError(
            f"Columns not found in dataset{ctx}: {missing}. "
            f"Use describe_dataset to list available columns."
        )


def _as_numeric(s: pd.Series) -> pd.Series:
    """Coerce a column to numeric for multiplication.

    Booleans → 0/1. Categorical/string columns raise — interactions on
    unordered strings don't have a well-defined product without the caller
    choosing a level.
    """
    if pd.api.types.is_bool_dtype(s):
        return s.astype("int64")
    if pd.api.types.is_numeric_dtype(s):
        return s
    raise ValueError(
        f"Cannot form interaction on non-numeric column {s.name!r} "
        f"(dtype={s.dtype}). Dummy-code it first or use fixed effects."
    )


# ---------------------------------------------------------------------------
# Factor expansion for controls that are categorical factors
# ---------------------------------------------------------------------------

def _factor_dummies(
    df: pd.DataFrame,
    cols: Sequence[str],
) -> tuple[pd.DataFrame, list[str]]:
    """For any factor/string column in ``cols``, expand to k-1 dummies
    (dropping the first level alphabetically). Returns the augmented frame
    and the list of post-expansion column names to use in the RHS.

    Numeric and boolean columns pass through unchanged.
    """
    out = df
    resolved: list[str] = []
    for c in cols:
        if c not in out.columns:
            resolved.append(c)
            continue
        s = out[c]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            resolved.append(c)
            continue
        # Factor / object / string — drop-first dummies
        levels = pd.Series(s.dropna().unique()).sort_values().tolist()
        if len(levels) <= 1:
            # Degenerate: skip
            continue
        ref = levels[0]
        for lev in levels[1:]:
            dum_name = f"{c}__{lev}"
            out = out.copy()
            out[dum_name] = (s == lev).astype("int64")
            resolved.append(dum_name)
        # Stash the reference level for reporting
        out.attrs.setdefault("_factor_ref", {})[c] = ref
    return out, resolved


# ---------------------------------------------------------------------------
# Core estimation
# ---------------------------------------------------------------------------

@dataclass
class RegResult:
    formula: str
    sample: str
    n_obs: int
    r_squared: float
    adj_r_squared: float
    coefficients: list[dict]
    fixed_effects: list[str]
    se_type: str
    cluster_vars: list[str] = field(default_factory=list)
    factor_reference_levels: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    engine: str = ""
    label: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "formula": self.formula,
            "sample": self.sample,
            "label": self.label,
            "n_obs": self.n_obs,
            "r_squared": self.r_squared,
            "adj_r_squared": self.adj_r_squared,
            "coefficients": self.coefficients,
            "fixed_effects": self.fixed_effects,
            "se_type": self.se_type,
            "cluster_vars": self.cluster_vars,
            "factor_reference_levels": self.factor_reference_levels,
            "engine": self.engine,
            "warnings": self.warnings,
        }


def run(spec: RegSpec) -> RegResult:
    df = _data.load_subset(spec.sample, spec.subset)

    # Expand a*b / a:b terms on the RHS (treatments + controls).
    df, treatment_names = _expand_terms(spec.treatments, df)
    df, control_names = _expand_terms(spec.controls, df)

    # Expand factor controls to drop-first dummies.
    df, control_names = _factor_dummies(df, control_names)

    rhs = list(treatment_names) + list(control_names)

    fe_cols = list(spec.fixed_effects) if spec.fixed_effects else []
    cluster_cols = list(spec.cluster) if spec.cluster else []

    required = [spec.outcome] + rhs + fe_cols + cluster_cols
    _require_cols(df, [c for c in required if c], context="regression spec")

    # Drop rows with missing values on any variable in the spec
    keep_mask = df[[spec.outcome] + rhs + fe_cols + cluster_cols].notna().all(axis=1)
    n_drop = int((~keep_mask).sum())
    df_fit = df.loc[keep_mask].copy()

    warnings: list[str] = []
    if n_drop:
        warnings.append(f"Dropped {n_drop} rows with missing values in spec columns.")

    # Pick an engine
    use_linearmodels = len(fe_cols) > 1 or bool(cluster_cols)
    if use_linearmodels:
        result = _fit_linearmodels(df_fit, spec, rhs, fe_cols, cluster_cols)
    else:
        result = _fit_statsmodels(df_fit, spec, rhs, fe_cols)

    result.warnings.extend(warnings)
    if df.attrs.get("_factor_ref"):
        result.factor_reference_levels.update(df.attrs["_factor_ref"])
    return result


def _fit_statsmodels(
    df: pd.DataFrame,
    spec: RegSpec,
    rhs: list[str],
    fe_cols: list[str],
) -> RegResult:
    import statsmodels.api as sm

    # Absorb single-FE via dummies (drop-first).
    X_parts: list[pd.DataFrame] = []
    if rhs:
        X_parts.append(df[rhs].astype(float))
    if fe_cols:
        fe_col = fe_cols[0]
        fe_series = df[fe_col].astype("category")
        dummies = pd.get_dummies(fe_series, prefix=fe_col, drop_first=True).astype(float)
        X_parts.append(dummies)
    X = pd.concat(X_parts, axis=1) if X_parts else pd.DataFrame(index=df.index)
    X = sm.add_constant(X, has_constant="add")
    y = df[spec.outcome].astype(float)

    cov_type = spec.se.upper()
    if cov_type not in ("HC0", "HC1", "HC2", "HC3", "NONROBUST"):
        raise ValueError(
            f"Unsupported se type {spec.se!r}. Use HC0/HC1/HC2/HC3 "
            f"or pass a cluster= argument."
        )
    model = sm.OLS(y, X, missing="drop")
    fit = model.fit(cov_type="nonrobust" if cov_type == "NONROBUST" else cov_type)

    coefs = _format_coefs(fit, keep_names=["const"] + rhs)
    return RegResult(
        formula=spec.as_formula(),
        sample=spec.sample,
        n_obs=int(fit.nobs),
        r_squared=float(fit.rsquared),
        adj_r_squared=float(fit.rsquared_adj),
        coefficients=coefs,
        fixed_effects=fe_cols,
        se_type=cov_type,
        engine="statsmodels.OLS",
        label=spec.label,
    )


def _fit_linearmodels(
    df: pd.DataFrame,
    spec: RegSpec,
    rhs: list[str],
    fe_cols: list[str],
    cluster_cols: list[str],
) -> RegResult:
    from linearmodels.panel import PanelOLS

    # linearmodels.PanelOLS wants a MultiIndex (entity, time) and absorbs
    # entity effects. For multi-way FE, pass time_effects=True with a
    # second FE dimension — or use ``other_effects`` for three-way etc.
    if len(fe_cols) == 1:
        df = df.set_index([fe_cols[0], df.index]).copy()
        entity_effects = True
        time_effects = False
        other_effects = None
    elif len(fe_cols) == 2:
        df = df.set_index([fe_cols[0], fe_cols[1]]).copy()
        entity_effects = True
        time_effects = True
        other_effects = None
    else:
        primary, secondary, *rest = fe_cols
        df = df.set_index([primary, secondary]).copy()
        entity_effects = True
        time_effects = True
        other_effects = df.reset_index()[rest]

    y = df[spec.outcome].astype(float)
    X = df[rhs].astype(float) if rhs else pd.DataFrame(index=df.index)
    # Intercept is absorbed by FE — do not add a constant.

    model = PanelOLS(
        y,
        X,
        entity_effects=entity_effects,
        time_effects=time_effects,
        other_effects=other_effects,
    )

    cov_type = spec.se.upper()
    if cluster_cols:
        # Clustered SEs
        clusters = df.reset_index()[cluster_cols]
        fit = model.fit(cov_type="clustered", clusters=clusters)
        se_type = f"cluster({','.join(cluster_cols)})"
    elif cov_type in ("HC0", "HC1", "HC2", "HC3"):
        fit = model.fit(cov_type="robust")
        se_type = "robust"
    else:
        fit = model.fit()
        se_type = cov_type.lower()

    coefs = []
    params = fit.params
    std_errs = fit.std_errors
    tvals = fit.tstats
    pvals = fit.pvalues
    cis = fit.conf_int()
    for name in params.index:
        coefs.append(
            {
                "term": name,
                "estimate": float(params[name]),
                "std_error": float(std_errs[name]),
                "t": float(tvals[name]),
                "p_value": float(pvals[name]),
                "ci_low": float(cis.loc[name, "lower"]),
                "ci_high": float(cis.loc[name, "upper"]),
            }
        )

    return RegResult(
        formula=spec.as_formula(),
        sample=spec.sample,
        n_obs=int(fit.nobs),
        r_squared=float(fit.rsquared),
        adj_r_squared=float(getattr(fit, "rsquared_within", fit.rsquared)),
        coefficients=coefs,
        fixed_effects=fe_cols,
        se_type=se_type,
        cluster_vars=cluster_cols,
        engine="linearmodels.PanelOLS",
        label=spec.label,
    )


def _format_coefs(fit, keep_names: list[str]) -> list[dict]:
    """Pull a tidy coef table out of a statsmodels fit, retaining only the
    rows we want the reader to see (treatments + controls + const). FE
    dummies are suppressed.
    """
    params = fit.params
    std_errs = fit.bse
    tvals = fit.tvalues
    pvals = fit.pvalues
    ci = fit.conf_int()
    ci.columns = ["ci_low", "ci_high"]

    out = []
    for name in params.index:
        if name not in keep_names and name != "const":
            continue
        out.append(
            {
                "term": name,
                "estimate": float(params[name]),
                "std_error": float(std_errs[name]),
                "t": float(tvals[name]),
                "p_value": float(pvals[name]),
                "ci_low": float(ci.loc[name, "ci_low"]),
                "ci_high": float(ci.loc[name, "ci_high"]),
            }
        )
    # Move const to the bottom, treatments at the top
    non_const = [c for c in out if c["term"] != "const"]
    const = [c for c in out if c["term"] == "const"]
    return non_const + const


# ---------------------------------------------------------------------------
# Public API called by the MCP server
# ---------------------------------------------------------------------------

def run_feols(
    sample: str,
    outcome: str,
    treatments: Sequence[str] = (),
    controls: Sequence[str] = (),
    fixed_effects: Sequence[str] = ("Focal",),
    cluster: Optional[Sequence[str]] = None,
    subset: Optional[str] = None,
    se: str = "HC1",
) -> dict:
    spec = RegSpec(
        sample=sample,
        outcome=outcome,
        treatments=tuple(treatments),
        controls=tuple(controls),
        fixed_effects=tuple(fixed_effects),
        cluster=tuple(cluster) if cluster else None,
        subset=subset,
        se=se,
    )
    return run(spec).to_dict()


def compare_samples(
    outcome: str,
    treatments: Sequence[str],
    controls: Sequence[str] = (),
    fixed_effects: Sequence[str] = ("Focal",),
    samples: Sequence[str] = ("practitioners", "mturk", "ai_gss2024"),
    subsets: Optional[dict[str, str]] = None,
) -> dict:
    """Run the same spec across multiple samples. Returns a tidy
    side-by-side result.
    """
    subsets = subsets or {}
    out = []
    for s in samples:
        try:
            spec = RegSpec(
                sample=s,
                outcome=outcome,
                treatments=tuple(treatments),
                controls=tuple(controls),
                fixed_effects=tuple(fixed_effects),
                subset=subsets.get(s),
            )
            res = run(spec).to_dict()
            out.append(res)
        except Exception as e:  # noqa: BLE001 — surface per-sample failure
            out.append(
                {
                    "sample": s,
                    "error": f"{type(e).__name__}: {e}",
                    "formula": RegSpec(
                        sample=s,
                        outcome=outcome,
                        treatments=tuple(treatments),
                        controls=tuple(controls),
                        fixed_effects=tuple(fixed_effects),
                    ).as_formula(),
                }
            )
    return {
        "outcome": outcome,
        "treatments": list(treatments),
        "controls": list(controls),
        "fixed_effects": list(fixed_effects),
        "results": out,
    }


__all__ = [
    "RegResult",
    "RegSpec",
    "compare_samples",
    "run",
    "run_feols",
]

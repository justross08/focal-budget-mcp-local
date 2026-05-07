"""Summary statistics, crosstabs, and balance tests.

Mirrors ``Analysis/code/balance_helpers.R`` for the balance logic:
    * Proportions / means for each variable by the nine cells of
      Focal × treatment, or collapsed to three treatment columns.
    * Joint Wald test of treatment indicators in an OLS with focal
      fixed effects, using HC1-robust covariance.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from . import data as _data


# ---------------------------------------------------------------------------
# summary_stats
# ---------------------------------------------------------------------------

def summary_stats(
    sample: str,
    variables: Sequence[str],
    group_by: Optional[Sequence[str]] = None,
    subset: Optional[str] = None,
) -> dict:
    df = _data.load_subset(sample, subset)
    _require(df, list(variables) + list(group_by or []))

    def _describe(block: pd.DataFrame) -> dict:
        out: dict = {}
        for v in variables:
            s = block[v]
            if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
                s_num = s.astype(float)
                out[v] = {
                    "n": int(s_num.notna().sum()),
                    "n_missing": int(s_num.isna().sum()),
                    "mean": float(np.nanmean(s_num)) if s_num.notna().any() else None,
                    "std": float(np.nanstd(s_num, ddof=1)) if s_num.notna().sum() > 1 else None,
                    "min": float(np.nanmin(s_num)) if s_num.notna().any() else None,
                    "q25": float(np.nanpercentile(s_num, 25)) if s_num.notna().any() else None,
                    "median": float(np.nanmedian(s_num)) if s_num.notna().any() else None,
                    "q75": float(np.nanpercentile(s_num, 75)) if s_num.notna().any() else None,
                    "max": float(np.nanmax(s_num)) if s_num.notna().any() else None,
                }
            else:
                counts = s.value_counts(dropna=False).to_dict()
                out[v] = {
                    "n": int(s.notna().sum()),
                    "n_missing": int(s.isna().sum()),
                    "levels": {str(k): int(v) for k, v in counts.items()},
                }
        return out

    if not group_by:
        return {"sample": sample, "subset": subset, "stats": _describe(df)}

    groups = []
    for key, block in df.groupby(list(group_by), dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        groups.append(
            {
                "group": dict(zip(group_by, [_json_safe(k) for k in key])),
                "n_obs": int(len(block)),
                "stats": _describe(block),
            }
        )
    return {
        "sample": sample,
        "subset": subset,
        "group_by": list(group_by),
        "groups": groups,
    }


# ---------------------------------------------------------------------------
# crosstab
# ---------------------------------------------------------------------------

def crosstab(
    sample: str,
    row_var: str,
    col_var: str,
    subset: Optional[str] = None,
    proportions: bool = False,
) -> dict:
    df = _data.load_subset(sample, subset)
    _require(df, [row_var, col_var])
    tab = pd.crosstab(df[row_var], df[col_var], dropna=False)
    if proportions:
        tab = tab.div(tab.sum(axis=1), axis=0)
    return {
        "sample": sample,
        "subset": subset,
        "row_var": row_var,
        "col_var": col_var,
        "proportions": proportions,
        "rows": [str(r) for r in tab.index.tolist()],
        "columns": [str(c) for c in tab.columns.tolist()],
        "values": [[_json_safe(v) for v in row] for row in tab.values.tolist()],
    }


# ---------------------------------------------------------------------------
# balance_test — replicates Analysis/code/balance_helpers.R::run_balance
# ---------------------------------------------------------------------------

# Default balance variables per sample (matches Results_*.R)
DEFAULT_BALANCE_VARS: dict[str, list[str]] = {
    "practitioners": ["Female", "masters", "city", "deptOther", "deptBudget"],
    "mturk": ["Female", "primaryjob"],  # age/education/tenure need factor expansion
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


def balance_test(
    sample: str,
    variables: Optional[Sequence[str]] = None,
    subset: Optional[str] = None,
) -> dict:
    """For each variable, report the proportion (or mean) in each of the three
    treatment arms (Control / Perform / Priority) and a p-value from a joint
    Wald test of the treatment indicators in an OLS with focal FE.
    """
    import statsmodels.api as sm

    if variables is None:
        variables = DEFAULT_BALANCE_VARS.get(sample, [])

    df = _data.load_subset(sample, subset).copy()
    _require(df, list(variables) + ["perform", "priority", "Focal"])

    # Build treatment-arm label
    df["_arm"] = np.where(df["perform"] == 1, "Perform",
                  np.where(df["priority"] == 1, "Priority", "Control"))

    rows = []
    arms = ["Control", "Perform", "Priority"]
    for v in variables:
        if not (pd.api.types.is_numeric_dtype(df[v]) or pd.api.types.is_bool_dtype(df[v])):
            # For non-numeric vars, skip the regression p-value but still report level counts
            levels = df[v].value_counts(dropna=False).to_dict()
            rows.append(
                {
                    "variable": v,
                    "means": {},
                    "levels": {str(k): int(vv) for k, vv in levels.items()},
                    "p_value_joint": None,
                    "note": "non-numeric variable; p-value skipped",
                }
            )
            continue
        means = {arm: float(df.loc[df["_arm"] == arm, v].astype(float).mean()) for arm in arms}
        # Joint Wald test: v ~ priority + perform | Focal  (test priority=perform=0)
        fe_dummies = pd.get_dummies(df["Focal"], drop_first=True).astype(float)
        X = pd.concat([df[["priority", "perform"]].astype(float), fe_dummies], axis=1)
        X = sm.add_constant(X, has_constant="add")
        y = df[v].astype(float)
        fit = sm.OLS(y, X, missing="drop").fit(cov_type="HC1")
        test = fit.wald_test("priority = 0, perform = 0", scalar=True)
        p = float(test.pvalue)
        rows.append(
            {
                "variable": v,
                "means": means,
                "n": {arm: int((df["_arm"] == arm).sum()) for arm in arms},
                "p_value_joint": p,
            }
        )

    return {
        "sample": sample,
        "subset": subset,
        "arms": arms,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _require(df: pd.DataFrame, cols: Iterable[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Columns not in dataset: {missing}")


def _json_safe(v):
    if v is None:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        f = float(v)
        return f if np.isfinite(f) else None
    if isinstance(v, (np.bool_,)):
        return bool(v)
    try:
        import pandas as pd

        if pd.isna(v):
            return None
    except Exception:  # noqa: BLE001
        pass
    return v if isinstance(v, (str, int, float, bool)) else str(v)


__all__ = [
    "DEFAULT_BALANCE_VARS",
    "balance_test",
    "crosstab",
    "summary_stats",
]

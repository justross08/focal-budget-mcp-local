# focal-budget-mcp

An **MCP (Model Context Protocol) server** that lets readers of Ross et al.
(2026), *Does Budget Narrative Framing Shape Budget Allocations?*, explore the
underlying data — running FEOLS regressions, building summary tables, checking
balance across treatment arms, replicating paper specs, and producing curated
figures — from any MCP-aware client (Claude Desktop, Cowork, the `mcp` CLI,
etc.).

The server ships three samples as parquet files:

| Sample          | Description                                                  |
| --------------- | ------------------------------------------------------------ |
| `practitioners` | Local-government budget officers, 2019                       |
| `mturk`         | Amazon mTurk workers, November 2019                          |
| `ai_gss2024`    | LLM-generated personas from 2024 General Social Survey respondents |

## Install

Assume you save this folder as `MCP`, you need to navigate to this folder and then install:

**Mac/Linux:**

```bash
cd MCP
pip install -e '.[dev]'
```

**Windows (PowerShell or Command Prompt):**

```powershell
cd MCP
pip install -e .[dev]
```

If pip warns that the `focal-budget-mcp` script is not on PATH, add the
reported directory permanently:
```powershell
setx PATH "$env:PATH;<directory from warning>"
```
Close and reopen your terminal after `setx` for the PATH change to take effect.

The first time you run the server, you must materialize the parquet files
from the cleaned RDS files that live in `Analysis/input/`. This requires R,
and **must be run from the project root** (not from inside `MCP/`) so that
`here()` resolves paths correctly:

```bash
Rscript MCP/build/export_to_parquet.R
```

You can override the data directory with `FOCAL_BUDGET_DATA_DIR`.

## Run

```bash
focal-budget-mcp
```

The command speaks MCP over stdio. Point your MCP client at it — for
example, Claude Desktop's `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "focal-budget": {
      "command": "focal-budget-mcp"
    }
  }
}
```

## Tool surface

### Discovery

| Tool                       | What it does                                           |
|----------------------------|--------------------------------------------------------|
| `list_samples`             | Enumerate samples with labels and descriptions         |
| `list_variables`           | List columns with dtype and missing counts             |
| `describe_dataset`         | Full codebook metadata (label, description, summary)   |
| `list_replication_labels`  | Every paper-replication label available                |

### Summary

| Tool            | What it does                                                     |
|-----------------|------------------------------------------------------------------|
| `summary_stats` | Per-variable stats, optionally grouped                           |
| `crosstab`      | Two-way table with optional row proportions                      |
| `balance_test`  | Means by arm + joint-Wald p-value with Focal FE and HC1 SEs      |

### Regression

| Tool                    | What it does                                              |
|-------------------------|-----------------------------------------------------------|
| `run_feols`             | Flexible FEOLS with HC1 / cluster / multi-FE / interactions |
| `compare_samples`       | Same spec across samples, returned side-by-side           |
| `replicate_table`       | Paper-exact spec for a named label                        |
| `validation_regression` | Instrument-validation with custom controls                |
| `replicate_validation`  | Paper-exact instrument-validation spec                    |

### Figures

| Tool     | Kinds                                                           |
|----------|-----------------------------------------------------------------|
| `figure` | `forest`, `allocation_dist`, `means_focal_arm`, `balance`       |

Figures are rendered to PNG (honouring the project's navy / pink palette and
`theme_clean` style in `.claude/rules/figure-style.md`) and the path is
returned; the MCP client can inline or open the file.

## Example queries

The natural-language queries below will route to the tools shown:

> *"What's the mean budget allocation by treatment arm in the practitioners sample?"*
→ `summary_stats(sample="practitioners", variables=["y"], group_by=["priority","perform"])`

> *"Replicate column 4 of Table 1 (mTurk with controls)."*
→ `replicate_table(label="tab:base_vs_wz/mturk/wz")`

> *"Does the performance treatment predict post_performance for mTurk respondents?"*
→ `replicate_validation(sample="mturk", outcome="post_performance")`

> *"Run the main spec on ai_gss2024 but add a Female × priority interaction."*
→ `run_feols(sample="ai_gss2024", outcome="y", treatments=["priority","perform","Female*priority"], fixed_effects=["Focal"])`

> *"Show me a forest plot of treatment effects across all three samples."*
→ `figure(kind="forest")`

## Replication labels

`list_replication_labels` returns labels of the form:

* `tab:base_vs_wz/<sample>/<base|wz>` — the six columns of the main table
* `tab:iv_val_combined/<sample>/<outcome>/<base|wz>` — the validation table
* `tab:practitioner_rounds/<outcome>/<base|wz>` — round-over-round outcomes

## Subset expressions

Any tool accepting `subset` takes a whitelisted pandas-style expression:

```
Lebronpresident == 0
Female == 1 and age in (1, 2)
priority == 1 or perform == 1
not masters
```

Allowed: column names, numeric / string literals, comparisons, boolean
combinators, tuples/lists. **Disallowed**: function calls, attribute access,
assignments. Any violation raises a `SubsetError`.

## Engine notes

* Single-FE + HC0/1/2/3 is handled by `statsmodels.OLS.fit(cov_type=...)`.
* Multi-way FE and clustered SEs use `linearmodels.PanelOLS`.
* Coefficients should agree with R `fixest::feols(..., vcov = "hetero")`
  to within small-sample-adjustment noise. Precise agreement with
  `fixest::feols` SEs requires the same DoF correction, which differs
  across libraries — if you need bit-identical numbers, run the R
  equivalent and report it.

## Codebook

Hand-edited codebook YAML files live in `codebook/`:

* `ai_gss2024.yaml` — exhaustive coverage per the AI GSS design
* `practitioners.yaml` / `mturk.yaml` — paper-used variables documented;
  all others auto-flagged with `status: auto`

Regenerate the auto block (preserving hand-written descriptions) via:

```python
from focal_budget_mcp.codebook import write_skeleton
write_skeleton("practitioners")
```

## Development

```bash
pytest -q
ruff check src/ tests/
```

All tests auto-skip when the parquet files are absent — run
`Rscript build/export_to_parquet.R` first.

## Provenance

* Paper: Ross, J. et al. (2026). *Does Budget Narrative Framing Shape Budget
  Allocations?* Indiana University working paper.
* Code lives in `MCP/`; the canonical analysis repository is the parent
  project's `Analysis/code/` (R + `fixest`). This server is a Python
  replication / extension layer built for reader exploration, not a
  substitute for the paper's original pipeline.

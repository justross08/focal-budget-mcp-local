# =============================================================================
# Project : Budget AI Game — MCP Server
# Script  : MCP/build/export_to_parquet.R
# Purpose : Convert the three cleaned RDS datasets used in the paper into
#           parquet files consumed by the MCP server. Run once; rerun whenever
#           the cleaned data in Analysis/input/ changes.
#
# Inputs  : Analysis/input/Practitioners_cleaned.RDS
#           Analysis/input/budgetgamedata_cleaned.RDS   (human mTurk)
#           Analysis/input/AI_GSS2024_cleaned.RDS
# Outputs : MCP/data/practitioners.parquet
#           MCP/data/mturk.parquet
#           MCP/data/ai_gss2024.parquet
# =============================================================================

# --- Packages ----------------------------------------------------------------

if (!requireNamespace("pacman", quietly = TRUE)) install.packages("pacman")
pacman::p_load(here, arrow, data.table)

# --- Paths -------------------------------------------------------------------

in_dir  <- here("Analysis", "input")
out_dir <- here("MCP", "data")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# --- Helper: write a cleaned RDS to parquet ----------------------------------

export_one <- function(rds_name, out_name) {
  path_in  <- file.path(in_dir, rds_name)
  path_out <- file.path(out_dir, out_name)
  if (!file.exists(path_in)) {
    stop("Missing input: ", path_in)
  }
  df <- readRDS(path_in)

  # Arrow handles factors as dictionary types. Force character for labelled /
  # haven_labelled columns if any have survived cleaning.
  for (col in names(df)) {
    if (inherits(df[[col]], "haven_labelled")) {
      df[[col]] <- as.character(df[[col]])
    }
  }

  arrow::write_parquet(df, path_out, compression = "snappy")
  message(sprintf(
    "Wrote %s  (%d rows, %d cols)",
    path_out, nrow(df), ncol(df)
  ))
}

# --- Export ------------------------------------------------------------------

export_one("Practitioners_cleaned.RDS", "practitioners.parquet")
export_one("budgetgamedata_cleaned.RDS", "mturk.parquet")
export_one("AI_GSS2024_cleaned.RDS",     "ai_gss2024.parquet")

message("export_to_parquet.R complete")

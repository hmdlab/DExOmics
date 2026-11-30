library(tidyverse)
library(ggpubr)
library(broom)

# -------------------------------------------------------------------------
# Arguments and paths
# -------------------------------------------------------------------------
args <- commandArgs(trailingOnly = TRUE)

if (length(args) < 1) {
  stop("Usage: Rscript calc_performance.R <project> [workspace]")
}

project <- args[1]

data_root <- Sys.getenv(
  "DEXOMICS_DATA",
  unset = file.path(path.expand("~"), "DExOmics_data")
)

workspace <- if (length(args) >= 2) {
  path.expand(args[2])
} else {
  Sys.getenv(
    "PANCANCER_WORKSPACE",
    unset = file.path(data_root, "pancancer")
  )
}

model_dir <- file.path(
  workspace,
  paste0(project, "_model"),
  "reg0.001"
)

metrics_dir <- file.path(
  workspace,
  paste0("test_metrics_", project)
)

cat("Project:   ", project, "\n")
cat("Workspace: ", workspace, "\n")
cat("Model:     ", model_dir, "\n")
cat("Metrics:   ", metrics_dir, "\n")

# -------------------------------------------------------------------------
# Input files
# -------------------------------------------------------------------------
feature_stats_file <- file.path(
  model_dir,
  "feature_norm_stats.txt"
)

geneid_file <- file.path(
  metrics_dir,
  "geneid.txt.gz"
)

actual_file <- file.path(
  metrics_dir,
  "actual.txt.gz"
)

prediction_file <- file.path(
  metrics_dir,
  "prediction.txt.gz"
)

required_files <- c(
  feature_stats_file,
  geneid_file,
  actual_file,
  prediction_file
)

missing_files <- required_files[!file.exists(required_files)]

if (length(missing_files) > 0) {
  stop(
    paste(
      "Missing required file(s):",
      paste(missing_files, collapse = "\n"),
      sep = "\n"
    )
  )
}

# -------------------------------------------------------------------------
# Load data
# -------------------------------------------------------------------------
sample_names <- read_delim(
  feature_stats_file,
  delim = ",",
  col_names = TRUE,
  show_col_types = FALSE
) %>%
  filter(feature_type == "deg_stat") %>%
  pull(feature_name)

geneids <- read_delim(
  geneid_file,
  delim = "\t",
  col_names = FALSE,
  show_col_types = FALSE
) %>%
  pull(X1)

actual <- read_delim(
  actual_file,
  delim = "\t",
  col_names = FALSE,
  show_col_types = FALSE
)

colnames(actual) <- sample_names

prediction <- read_delim(
  prediction_file,
  delim = "\t",
  col_names = FALSE,
  show_col_types = FALSE
)

colnames(prediction) <- sample_names

# -------------------------------------------------------------------------
# Spearman correlations
# -------------------------------------------------------------------------
actual %>%
  as.data.frame() %>%
  mutate(geneid = geneids) %>%
  gather(sample, actual, -geneid) %>%
  inner_join(
    prediction %>%
      as.data.frame() %>%
      mutate(geneid = geneids) %>%
      gather(sample, prediction, -geneid),
    by = c("geneid", "sample")
  ) %>%
  group_by(sample) %>%
  do(
    cor.test(
      .$actual,
      .$prediction,
      method = "spearman"
    ) %>%
      broom::tidy()
  ) -> cor_tbl

# -------------------------------------------------------------------------
# Output
# -------------------------------------------------------------------------
output_file <- file.path(
  metrics_dir,
  "cor_tbl.txt"
)

write.table(
  cor_tbl,
  file = output_file,
  append = FALSE,
  quote = FALSE,
  sep = "\t",
  row.names = FALSE,
  col.names = TRUE
)

cat("Written: ", output_file, "\n")
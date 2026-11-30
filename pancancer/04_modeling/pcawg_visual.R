library(tidyverse)
library(purrr)
library(dplyr)
library(stringr)
library(readr)
library(data.table)
library(ggplot2)
library(reshape2)
library(ggpubr)
library(patchwork)
library(pheatmap)

# -------------------------------------------------------------------------
# Arguments and paths
# -------------------------------------------------------------------------
args <- commandArgs(trailingOnly = TRUE)

if (length(args) < 1) {
  stop("Usage: Rscript pcawg_visual.R <project> [workspace]")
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

metrics_dir <- file.path(
  workspace,
  paste0("test_metrics_", project)
)

model_dir <- file.path(
  workspace,
  paste0(project, "_model"),
  "reg0.001"
)

plots_dir <- file.path(
  workspace,
  "plots"
)

dir.create(
  plots_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

cat("Project:   ", project, "\n")
cat("Workspace: ", workspace, "\n")
cat("Metrics:   ", metrics_dir, "\n")
cat("Model:     ", model_dir, "\n")
cat("Plots:     ", plots_dir, "\n")

# -------------------------------------------------------------------------
# Data loading
# -------------------------------------------------------------------------
cor_tbl <- read.delim(
  file.path(metrics_dir, "cor_tbl.txt")
)

sample_names <- read_delim(
  file.path(model_dir, "feature_norm_stats.txt"),
  delim = ",",
  col_names = TRUE,
  show_col_types = FALSE
) %>%
  filter(feature_type == "deg_stat") %>%
  pull(feature_name)

actual <- read_delim(
  file.path(metrics_dir, "actual.txt.gz"),
  delim = "\t",
  col_names = FALSE,
  show_col_types = FALSE
)

colnames(actual) <- sample_names

pred <- read_delim(
  file.path(metrics_dir, "prediction.txt.gz"),
  delim = "\t",
  col_names = FALSE,
  show_col_types = FALSE
)

colnames(pred) <- sample_names

print(colnames(pred))

# Spearman correlation barplot
barplot1 <- ggplot(cor_tbl, aes(x = reorder(sample, estimate), y = estimate)) +
  geom_bar(stat = "identity", fill = "skyblue") +
  coord_flip() +
  labs(title = "", x = "Cancer Type", y = "Spearman's Rho") +
  theme_minimal() +
  theme(
    axis.text.x = element_text(size = 10),  
    axis.text.y = element_text(size = 6),
    axis.title.x = element_text(size = 10), 
    axis.title.y = element_text(size = 10) 
  )
ggsave(file.path(plots_dir, paste0(project, "_spearman.pdf")), plot = barplot1, width = 8, height = 4, dpi = 300)
print("Mean Spearman correlation coefficient:")
print(mean(cor_tbl$estimate))


# Regression plots
plot_list <- list()
for (i in 1:(length(sample_names)-1)){
  col_data <- as.data.frame(cbind(pred[,i], actual[,i]))
  colnames(col_data) <- c("pred_exp", "actual_exp")

  reg_plot <- ggplot(col_data, aes(x = pred_exp, y = actual_exp)) +
    geom_hex() +
    scale_fill_gradient(low = "skyblue", high = "salmon") +
    stat_cor(method = "spearman", size = 2) +
    labs(title = sample_names[i], x = "", y = "") +  
    theme_minimal() +
    theme(text = element_text(size = 8),  # 调整字体大小
          panel.grid.major = element_blank())

  # Combine the plots
  plot_list[[i]] <- reg_plot
}
combined_plot <- wrap_plots(plot_list, ncol = 5) + 
  plot_layout(guides = "collect") &  
  theme(legend.position = "none")  
ggsave(file.path(plots_dir, paste0(project, "_combined_actual_pred.pdf")), plot = combined_plot, width = 12, height = 12, dpi = 300)

MedianExp_data <- as.data.frame(cbind(pred$MedianExp, actual$MedianExp))
colnames(MedianExp_data) <- c("pred_exp", "actual_exp")
reg_plot1 <- ggplot(MedianExp_data, aes(x = pred_exp, y = actual_exp)) +
  geom_hex() +  
  scale_fill_gradient(low = "skyblue", high = "salmon") + 
  stat_cor(method = "spearman", label.x = 2, label.y = 6, size = 8) +
  labs(title = "", x = "Predicted expression", y = "Actual expression", fill = "Count") +  
  theme_minimal() +  
  theme(legend.position = "right",
        panel.grid.major = element_blank(), 
        panel.grid.minor = element_blank(),  
        panel.background = element_blank(),  
        legend.text = element_text(size = 18),
        legend.title = element_text(size = 18),
        axis.text = element_text(size = 20),
        axis.title = element_text(size = 24))
ggsave(file.path(plots_dir, paste0(project, "_MedianExp_actual_pred.pdf")), plot = reg_plot1, width = 8, height = 6, dpi = 300)
  

# Heatmap after clustering
correlations <- cor(pred[,-ncol(pred)], actual[,-ncol(actual)]) # not include medianExp
output_file <- file.path(plots_dir, paste0(project, "_pairwise_heatmap_clustering.png"))
png(filename = output_file, width = 10, height = 10, units = "in", res = 300)
pheatmap(
  correlations,
  clustering_distance_rows = "euclidean",
  clustering_distance_cols = "euclidean",
  clustering_method = "average",
  display_numbers = FALSE,
  fontsize = 18,
  fontsize_row = 20,  
  fontsize_col = 20,
  angle_col = 270
)
dev.off()
 
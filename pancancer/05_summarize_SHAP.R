# Descriptions of outputs
# RNA_importance_mean.txt: Average GradSHAP score for each RNA regulator in each gene class.
# promoter_importance_mean.txt: Average GradSHAP score for each promoter regulator in each gene class.

library(tidyverse)
library(ggpubr)
library(broom)

args <- commandArgs(trailingOnly = TRUE)

if (length(args) < 3) {
  stop(
    "Usage: Rscript summarize_SHAP.R <l2_reg> <project> <outloc> [workspace]"
  )
}

l2_reg <- args[1]
project <- args[2]
outloc <- path.expand(args[3])

data_root <- Sys.getenv(
  "DEXOMICS_DATA",
  unset = file.path(path.expand("~"), "DExOmics_data")
)

workspace <- if (length(args) >= 4) {
  path.expand(args[4])
} else {
  Sys.getenv(
    "PANCANCER_WORKSPACE",
    unset = file.path(data_root, "pancancer")
  )
}

model_dir <- file.path(
  workspace,
  paste0(project, "_model"),
  paste0("reg", l2_reg)
)

feature_stats_file <- file.path(
  model_dir,
  "feature_norm_stats.txt"
)

if (!file.exists(feature_stats_file)) {
  stop(
    paste0(
      "feature_norm_stats.txt not found: ",
      feature_stats_file
    )
  )
}

cat("Project:   ", project, "\n")
cat("Workspace: ", workspace, "\n")
cat("Model:     ", model_dir, "\n")
cat("SHAP dir:  ", outloc, "\n")

feature_names <- read_delim(
  feature_stats_file,
  delim = ",",
  col_names = TRUE,
  show_col_types = FALSE
)

# TF importance ####
feature_names%>%
  filter(feature_type=="promoter_range")%>%
  .$feature_name%>%
  gsub("promoter_annot_|_GTRD.rds|.rds","",.)-> col_name
feature_names%>%
  filter(feature_type=="deg_stat")%>%
  arrange(row_indx) -> deg_stat

lapply(0:(nrow(deg_stat)-1), function(sample_indx){
  read_delim(paste0(outloc, "/DNA_",sample_indx,".txt.gz"),
             delim = "\t",col_names = F) -> EG_ds
  
  EG_mat=matrix(0,nrow=nrow(EG_ds),ncol = length(col_name))
  rownames(EG_mat)=EG_ds$X2
  colnames(EG_mat)=col_name
  
  for (i in 1:nrow(EG_ds)){
    EG_mat[i,]=EG_ds%>%.$X3%>%.[i]%>%
      str_split(.,pattern = ",")%>%.[[1]]%>%as.numeric()
  }
  
  EG_mat%>%as.data.frame()%>%
    mutate(Gene=rownames(EG_mat))%>%
    gather(feat_name,EG,-Gene)%>%
    mutate(sample_name=deg_stat$feature_name[sample_indx+1])%>%
    ungroup%>%
    group_by(feat_name,sample_name)%>%
    summarise(EG_mean=mean(EG))%>%
    dplyr::select(sample_name,feat_name,EG_mean)%>%
    return()
}) %>%
  bind_rows() %>%
  spread(feat_name,EG_mean)->promoter_importance_mean
write.table(promoter_importance_mean, file = paste0(outloc, "/promoter_importance_mean.txt"),
            append = F,quote = F,sep = "\t",row.names = F,col.names = T)



# RNA importance ####
feature_names%>%
  filter(feature_type=="mRNA_range")%>%
  .$feature_name-> col_name

lapply(0:(nrow(deg_stat)-1), function(sample_indx){
  read_delim(paste0(outloc, "/RNA_",sample_indx,".txt.gz"),
             delim = "\t",col_names = F) -> EG_ds
  
  EG_mat=matrix(0,nrow=nrow(EG_ds),ncol = length(col_name))
  rownames(EG_mat)=EG_ds$X2
  colnames(EG_mat)=col_name
  
  for (i in 1:nrow(EG_ds)){
    EG_mat[i,]=EG_ds%>%.$X3%>%.[i]%>%
      str_split(.,pattern = ",")%>%.[[1]]%>%as.numeric()
  }
  
  EG_mat%>%as.data.frame()%>%
    mutate(Gene=rownames(EG_mat))%>%
    gather(feat_name,EG,-Gene)%>%
    mutate(sample_name=deg_stat$feature_name[sample_indx+1])%>%
    ungroup%>%
    group_by(feat_name,sample_name)%>%
    summarise(EG_mean=mean(EG))%>%
    dplyr::select(sample_name,feat_name,EG_mean)%>%
    return()
})%>%bind_rows()%>%
  spread(feat_name,EG_mean)->RNA_importance_mean
write.table(RNA_importance_mean,file = paste0(outloc, "/RNA_importance_mean.txt"),
            append = F,quote = F,sep = "\t",row.names = F,col.names = T)
# DExOmics pan-cancer study

This directory contains the pan-cancer component of **“An Interpretable Multi-Omics Integration Framework for Explaining Differential Expression in Cancer”**.

The workflow uses PanCanAtlas and PCAWG expression data together with positional TF, RBP, and miRNA binding features. An interactome CNN predicts cancer-type-specific expression patterns, followed by model evaluation, visualization, and attribution analysis.

The pan-cancer workflow is computationally independent of the revised cancer-specific analysis in `../cancer_specific/`.

## 1. Workflow layout

```text
pancancer/
├── 00_train.py
├── 01_eval.py
├── 02_calc_performance.R
├── 03a_pancanatlas_visual.R
├── 03b_pcawg_visual.R
├── 04_compute_shap.py
├── 05_summarize_SHAP.R
├── 06_shap_plot.R
│
├── network.py
├── path_config.py
├── utils/
│   ├── data_tool.py
│   └── model_utils.py
│
├── archival_preprocessing/
├── config/
│   ├── pancanatlas_params.json
│   ├── pcawg_params.json
│   └── gene_split/
├── setup_workspace.sh
├── run_all.sh
├── environment.yml
├── R_requirements.txt
└── README.md
```

The supported processed-data workflow is:

```text
processed input bundle
        ↓
00_train.py
        ↓
01_eval.py
        ↓
02_calc_performance.R
        ├──────────────→ 03a/03b visualization
        │
        └──────────────→ 04_compute_shap.py
                              ↓
                        05_summarize_SHAP.R
                              ↓
                        06_shap_plot.R
```

PanCanAtlas and PCAWG are two alternative project branches, selected with `-p pancanatlas` or `-p pcawg`; they are not sequential stages.

## 2. Environment

The recovered workflow uses Python 3.8 and PyTorch 1.13.

```bash
conda env create -f pancancer/environment.yml
conda activate dexomics
```

The environment includes the main versions used by the recovered project:

```text
Python 3.8
PyTorch 1.13
SHAP 0.44.1
NumPy 1.24
pandas 2.0
scikit-learn 1.3
SciPy 1.10
```

R dependencies are listed in `R_requirements.txt` and are also included in `environment.yml`.

## 3. Data root and runtime workspace

Large processed inputs, checkpoints, intermediate outputs, metrics, and figures are intentionally stored outside the Git repository.

Two locations are used:

- **data root**: shared processed input data
- **workspace**: pan-cancer runtime configuration, models, metrics, SHAP outputs, and figures

Paths can be provided explicitly with `--data-root` and `--workspace`, or through:

```bash
export DEXOMICS_DATA=/path/to/DExOmics_data
export PANCANCER_WORKSPACE=/path/to/DExOmics_data/pancancer
```

If the environment variables are unset, the current defaults are:

```text
data root:  ~/DExOmics_data
workspace:  ~/DExOmics_data/pancancer
```

Initialize the runtime workspace with:

```bash
bash pancancer/setup_workspace.sh /path/to/pancancer_workspace
```

The setup script does **not** create symlinks inside the repository. It creates the runtime directories, copies the tracked parameter templates and fixed train/validation/test splits, and reports whether the required processed inputs are present.

A typical workspace is:

```text
<pancancer workspace>/
├── data/modeling/
│   ├── pancanatlas_{train,val,test}.csv
│   ├── pcawg_{train,val,test}.csv
│   ├── pancanatlas_params.json
│   └── pcawg_params.json
├── pancanatlas_model/
├── pcawg_model/
├── test_metrics_pancanatlas/
├── test_metrics_pcawg/
├── results/shap/
└── plots/
```

## 4. Supported processed inputs

The primary supported entry point is the processed input bundle under:

```text
<DEXOMICS_DATA>/data/pancan_data/
```

Required files include:

```text
transcriptome/
├── pancanatlas_expid.txt
└── pcawg_expid.txt

rna_features/
├── output_postar_rna.pkl
├── output_postar_rna_feature_name.txt.gz
├── output_targetscan_rna.pkl
└── output_targetscan_rna_feature_name.txt.gz

promoter_features/
├── output_gtrd_promoter.pkl
└── output_gtrd_promoter_feature_name.txt.gz
```

Fixed gene splits and parameter templates are version controlled under `pancancer/config/` and copied into the workspace by `setup_workspace.sh`.

The expression files contain a `Name` column followed by cancer-type expression targets and a `MedianExp` target.

## 5. Running the modeling workflow

The examples below assume:

```bash
export DEXOMICS_DATA=/path/to/DExOmics_data
export PANCANCER_WORKSPACE=/path/to/DExOmics_data/pancancer

bash pancancer/setup_workspace.sh "$PANCANCER_WORKSPACE"
```

### Recommended workflow driver

For routine execution, the recommended entry point is `run_all.sh`, which calls the numbered scripts in dependency order.

For PanCanAtlas:

```bash
bash pancancer/run_all.sh \
  --data-root "$DEXOMICS_DATA" \
  --workspace "$PANCANCER_WORKSPACE" \
  --cpu \
  pancanatlas all
```

For PCAWG:

```bash
bash pancancer/run_all.sh \
  --data-root "$DEXOMICS_DATA" \
  --workspace "$PANCANCER_WORKSPACE" \
  --cpu \
  pcawg all
```

The `all` stage runs:

```text
train
  ↓
eval
  ↓
performance
  ↓
figures
```

Individual stages can also be run separately, for example:

```bash
bash pancancer/run_all.sh \
  --data-root "$DEXOMICS_DATA" \
  --workspace "$PANCANCER_WORKSPACE" \
  --cpu \
  pancanatlas eval performance figures
```

Available stages are:

```text
train
eval
performance
figures
attribution
all
```

The `attribution` stage is intentionally kept separate from `all` because it is a computationally intensive interpretation step and is validated separately from the main modeling workflow.

The commands in the following sections show the equivalent individual script calls.

### 5.1 Train

PanCanAtlas:

```bash
python pancancer/00_train.py \
  -p pancanatlas \
  --data-root "$DEXOMICS_DATA" \
  --workspace "$PANCANCER_WORKSPACE" \
  -bs 50 \
  -n 100 \
  -lr 0.001 \
  -step 30 \
  -reg 0.001
```

PCAWG:

```bash
python pancancer/00_train.py \
  -p pcawg \
  --data-root "$DEXOMICS_DATA" \
  --workspace "$PANCANCER_WORKSPACE" \
  -bs 50 \
  -n 100 \
  -lr 0.001 \
  -step 30 \
  -reg 0.001
```

Training writes model checkpoints and feature normalization metadata under:

```text
<workspace>/<project>_model/reg0.001/
```

including:

```text
best_model.pth
epoch1.pth ... epoch100.pth
feature_norm_stats.txt
```

### 5.2 Evaluate

```bash
python pancancer/01_eval.py \
  -p pancanatlas \
  --data-root "$DEXOMICS_DATA" \
  --workspace "$PANCANCER_WORKSPACE" \
  -n 100 \
  -reg 0.001
```

Replace `pancanatlas` with `pcawg` for PCAWG.

Evaluation writes:

```text
<workspace>/test_metrics_<project>/
├── evaluation.csv
├── actual.txt.gz
├── prediction.txt.gz
└── geneid.txt.gz
```

### 5.3 Calculate per-target performance

```bash
Rscript pancancer/02_calc_performance.R \
  pancanatlas \
  "$PANCANCER_WORKSPACE"
```

Replace `pancanatlas` with `pcawg` for PCAWG.

This adds:

```text
<workspace>/test_metrics_<project>/cor_tbl.txt
```

### 5.4 Generate performance figures

PanCanAtlas:

```bash
Rscript pancancer/03a_pancanatlas_visual.R \
  pancanatlas \
  "$PANCANCER_WORKSPACE"
```

PCAWG:

```bash
Rscript pancancer/03b_pcawg_visual.R \
  pcawg \
  "$PANCANCER_WORKSPACE"
```

Figures are written under:

```text
<workspace>/plots/
```

## 6. Attribution workflow

The pan-cancer attribution analysis uses SHAP `DeepExplainer`, matching the implementation that was active in the original published pan-cancer repository.

In the historical project, this analysis and its output files were referred to as **DeepLIFT**. More precisely, the current implementation uses SHAP `DeepExplainer`, which is based on ideas from DeepLIFT. The historical `DeepLIFT` naming is retained for compatibility with the original workflow and figure names.

### 6.1 Compute attributions

```bash
python pancancer/04_compute_shap.py \
  -p pancanatlas \
  --data-root "$DEXOMICS_DATA" \
  --workspace "$PANCANCER_WORKSPACE" \
  -reg 0.001
```

Replace `pancanatlas` with `pcawg` for PCAWG.

Outputs are written automatically to:

```text
<workspace>/results/shap/DeepLIFT_<project>/
```

and include one compressed RNA and promoter attribution table per model output:

```text
RNA_0.txt.gz ... RNA_N.txt.gz
DNA_0.txt.gz ... DNA_N.txt.gz
```

### 6.2 Summarize attributions

```bash
Rscript pancancer/05_summarize_SHAP.R \
  0.001 \
  pancanatlas \
  "$PANCANCER_WORKSPACE/results/shap/DeepLIFT_pancanatlas" \
  "$PANCANCER_WORKSPACE"
```

This creates:

```text
RNA_importance_mean.txt
promoter_importance_mean.txt
```

inside the attribution directory.

### 6.3 Plot attribution summaries

```bash
Rscript pancancer/06_shap_plot.R \
  pancanatlas \
  "$PANCANCER_WORKSPACE/results/shap/DeepLIFT_pancanatlas" \
  "$PANCANCER_WORKSPACE/plots/"
```

The plotting scripts retain the historical `DeepLIFT` naming used by the original pan-cancer workflow.

## 7. Archival preprocessing

The scripts in:

```text
pancancer/archival_preprocessing/
```

retain the historical upstream preprocessing code used to construct the processed pan-cancer features and expression matrices.

These scripts depend on external resources and historical intermediate objects that are not fully reproduced by the current repository. They are therefore retained for provenance and reference, but are **not** the supported starting point for the reproducible workflow described above.

The exact repository state before the 2026 restructuring is preserved in the Git tag:

```bash
git checkout pre-restructure-2026
```

Historical files can also be inspected without changing branches, for example:

```bash
git show pre-restructure-2026:scripts/pan_cancer/compute_shap.py
```

## 8. Reproducibility status

The reorganized pan-cancer workflow has been runtime-tested for both PanCanAtlas and PCAWG using the existing processed inputs and trained checkpoints.

The validated post-training workflow includes:

```text
01_eval.py
→ 02_calc_performance.R
→ 03a/03b visualization
→ 04_compute_shap.py
→ 05_summarize_SHAP.R
→ 06_shap_plot.R
```

For the attribution workflow, the expected number of output files was successfully generated for both projects: 33 RNA and 33 promoter attribution files for PanCanAtlas, and 30 RNA and 30 promoter attribution files for PCAWG. The corresponding attribution summary tables and figures were also generated successfully.

The attribution workflow was validated using SHAP `DeepExplainer`, consistent with the active implementation in the original published pan-cancer repository.

The supported path model is:

```text
tracked code/config in Git
        +
processed inputs under DEXOMICS_DATA
        +
runtime outputs under PANCANCER_WORKSPACE
```

The repository does not track large datasets, trained checkpoints, generated metrics, SHAP values, or figures.

## 9. Attribution provenance note

Two attribution implementations were found during reconstruction of the historical pan-cancer project.

In the pre-restructuring published repository, the active implementation was:

```text
shap.DeepExplainer
```

while the `GradientExplainer` implementation was present in the same script but commented out.

A recovered server-side version later had the opposite configuration, with:

```text
shap.GradientExplainer
```

active and the `DeepExplainer` block disabled.

Because the goal of the current `pancancer/` workflow is to reproduce the original published pan-cancer analysis, the reorganized workflow uses **SHAP `DeepExplainer`** as the default attribution method.

The historical project referred to these outputs and figures as **DeepLIFT**. This naming is retained in output directories and figure filenames for compatibility, although the actual software implementation is SHAP `DeepExplainer`.

### Attribution plotting caveat

The historical attribution plotting scripts apply `scale_y_log10()` directly to signed contribution scores. Consequently, non-positive values are omitted during these visualizations. This historical behavior is retained for compatibility and was not altered during the repository restructuring.

## 10. Technical caveat: CUDA device handling

The recovered Python implementation retains historical device-handling behavior. Some tensors are moved to CUDA when available, while model placement and NumPy conversion are not handled consistently.

For reproducibility checks on CUDA-enabled systems, the currently validated approach is to force CPU execution:

```bash
export CUDA_VISIBLE_DEVICES=""
```

GPU handling should be corrected in a separate code change rather than mixed into repository restructuring.

## 11. Basic checks

Python syntax and CLI checks:

```bash
python -m py_compile \
  pancancer/00_train.py \
  pancancer/01_eval.py \
  pancancer/04_compute_shap.py \
  pancancer/network.py \
  pancancer/path_config.py \
  pancancer/utils/data_tool.py \
  pancancer/utils/model_utils.py

python pancancer/00_train.py --help >/dev/null
python pancancer/01_eval.py --help >/dev/null
python pancancer/04_compute_shap.py --help >/dev/null
```

R syntax check:

```bash
Rscript -e 'for (f in list.files("pancancer", pattern="[.]R$", recursive=TRUE, full.names=TRUE)) invisible(parse(file=f))'
```

With processed inputs and checkpoints available, a practical evaluation smoke test is:

```text
01_eval.py
→ 02_calc_performance.R
→ compare test_metrics_<project>/cor_tbl.txt with the expected metrics
```
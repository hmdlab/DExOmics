# DExOmics

Code associated with **“An Interpretable Multi-Omics Integration Framework for Explaining Differential Expression in Cancer”**.

This repository contains two computationally independent analysis workflows:

| Directory | Study | Environment | Main entry point |
|---|---|---|---|
| [`pancancer/`](pancancer/README.md) | Pan-cancer analysis using PanCanAtlas and PCAWG expression data with positional TF, RBP, and miRNA binding features. Includes interactome-CNN training, evaluation, visualization, and attribution analysis. | Python 3.8, PyTorch 1.13, R | See [`pancancer/README.md`](pancancer/README.md) |
| [`cancer_specific/`](cancer_specific/README.md) | Revised cancer-specific analysis using TCGA-LIHC, external validation in ICGC LIRI-JP, and frozen confirmation in TCGA-CESC. Includes chromosome-blocked validation, XGBoost and position-aware CNN models, pretraining, ensemble evaluation, and interpretation. | Python 3.12, PyTorch 2.x, R | `bash cancer_specific/run_all.sh --data-root /path/to/data all` |

The two workflows use separate environments and runtime conventions. Large datasets, model checkpoints, intermediate results, and generated figures are intentionally kept outside the Git repository.

## Repository structure

```text
DExOmics/
├── README.md
├── LICENSE
│
├── pancancer/
│   ├── 00_train.py
│   ├── 01_eval.py
│   ├── 02_calc_performance.R
│   ├── 03a_pancanatlas_visual.R
│   ├── 03b_pcawg_visual.R
│   ├── 04_compute_shap.py
│   ├── 05_summarize_SHAP.R
│   ├── 06_shap_plot.R
│   ├── network.py
│   ├── path_config.py
│   ├── utils/
│   ├── config/
│   ├── archival_preprocessing/
│   ├── setup_workspace.sh
│   ├── environment.yml
│   └── README.md
│
└── cancer_specific/
    ├── 00_gene_annotation.py
    ├── 01_de_tcga_only.py
    ├── ...
    ├── 34_cesc_interp_fig.py
    ├── dexo_paths.py
    ├── run_all.sh
    ├── smoke_test.sh
    ├── gdc/
    ├── environment.yml
    ├── requirements.txt
    ├── requirements-lock.txt
    └── README.md
```

## Pan-cancer workflow

The supported pan-cancer workflow starts from the processed input bundle and follows:

```text
processed inputs
      ↓
training
      ↓
evaluation
      ↓
performance analysis
      ├── visualization
      └── attribution analysis
```

Runtime data and outputs are stored outside the repository through a configurable data root and workspace.

See [`pancancer/README.md`](pancancer/README.md) for:

- required processed inputs;
- environment setup;
- workspace initialization;
- PanCanAtlas and PCAWG commands;
- model and metric output locations;
- attribution-analysis notes;
- preprocessing and provenance information.

## Cancer-specific revision workflow

The revised cancer-specific workflow provides a staged driver:

```bash
bash cancer_specific/run_all.sh --data-root /path/to/data data
bash cancer_specific/run_all.sh --data-root /path/to/data all
```

A reduced smoke-test configuration is also available:

```bash
bash cancer_specific/run_all.sh \
  --quick \
  --data-root /path/to/data \
  all
```

The workflow covers data preparation, differential-expression analysis, chromosome-blocked validation, external validation, positional deep-learning models, pretraining, ensemble evaluation, interpretation, and manuscript figures.

See [`cancer_specific/README.md`](cancer_specific/README.md) for the full stage-by-stage input/output specification.

## Data and generated outputs

Large files are not tracked in Git, including:

- downloaded genomic and transcriptomic datasets;
- processed feature matrices;
- PyTorch checkpoints;
- intermediate model outputs;
- SHAP / expected-gradient arrays;
- generated metrics and figures.

Small files required to define the analyses, such as fixed pan-cancer gene splits and model parameter templates, are version controlled.

## Reproducibility

The cancer-specific revision provides an ordered end-to-end driver and an isolated smoke test.

The reorganized pan-cancer evaluation path has been runtime-tested for both PanCanAtlas and PCAWG using the processed input bundle and existing checkpoints. The attribution implementation has separate provenance considerations documented in [`pancancer/README.md`](pancancer/README.md).

## Citation

If you use this repository, please cite the associated paper. Citation information will be updated when the revised article is published.

## License

See [`LICENSE`](LICENSE).
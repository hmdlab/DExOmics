#!/usr/bin/env bash
# Ordered driver for the DExOmics pan-cancer workflow.
#
# Usage:
#   bash pancancer/run_all.sh [options] <project> <stage> [stage ...]
#
# Projects:
#   pancanatlas | pcawg
#
# Stages:
#   train | eval | performance | figures | attribution | all
#
# `all` runs the validated modeling workflow:
#   train -> eval -> performance -> figures
#
# Attribution is kept as a separate explicit stage because its historical
# provenance is documented separately in pancancer/README.md.
#
# Options:
#   --data-root DIR    processed-data root
#   --workspace DIR    pan-cancer runtime workspace
#   --python BIN       Python interpreter
#   --cpu              force CPU execution
#   -h, --help         show this help

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"

DATA_ROOT="${DEXOMICS_DATA:-$HOME/DExOmics_data}"
WORKSPACE="${PANCANCER_WORKSPACE:-}"
PYTHON_BIN="python"
FORCE_CPU=0

usage() {
    sed -n '2,25p' "$0"
}

# -------------------------------------------------------------------------
# Parse options
# -------------------------------------------------------------------------

while [[ $# -gt 0 ]]; do
    case "$1" in
        --data-root)
            DATA_ROOT="$2"
            shift 2
            ;;
        --workspace)
            WORKSPACE="$2"
            shift 2
            ;;
        --python)
            PYTHON_BIN="$2"
            shift 2
            ;;
        --cpu)
            FORCE_CPU=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            break
            ;;
    esac
done

if [[ $# -lt 2 ]]; then
    usage
    exit 1
fi

PROJECT="$1"
shift

STAGES=("$@")

case "$PROJECT" in
    pancanatlas|pcawg)
        ;;
    *)
        echo "ERROR: project must be 'pancanatlas' or 'pcawg'." >&2
        exit 1
        ;;
esac

DATA_ROOT="$(cd "$DATA_ROOT" && pwd -P)"

if [[ -z "$WORKSPACE" ]]; then
    WORKSPACE="$DATA_ROOT/pancancer"
fi

mkdir -p "$WORKSPACE"
WORKSPACE="$(cd "$WORKSPACE" && pwd -P)"

export DEXOMICS_DATA="$DATA_ROOT"
export PANCANCER_WORKSPACE="$WORKSPACE"

if [[ "$FORCE_CPU" -eq 1 ]]; then
    export CUDA_VISIBLE_DEVICES=""
fi

# -------------------------------------------------------------------------
# Initialize/check workspace
# -------------------------------------------------------------------------

bash "$HERE/setup_workspace.sh" "$WORKSPACE"

echo
echo "============================================================"
echo "DExOmics pan-cancer workflow"
echo "============================================================"
echo "Project    : $PROJECT"
echo "Data root  : $DATA_ROOT"
echo "Workspace  : $WORKSPACE"
echo "Python     : $PYTHON_BIN"
echo "Force CPU  : $FORCE_CPU"
echo "Stages     : ${STAGES[*]}"
echo

# -------------------------------------------------------------------------
# Workflow stages
# -------------------------------------------------------------------------

stage_train() {
    "$PYTHON_BIN" "$HERE/00_train.py" \
        -p "$PROJECT" \
        --data-root "$DATA_ROOT" \
        --workspace "$WORKSPACE" \
        -bs 50 \
        -n 100 \
        -lr 0.001 \
        -step 30 \
        -reg 0.001
}

stage_eval() {
    "$PYTHON_BIN" "$HERE/01_eval.py" \
        -p "$PROJECT" \
        --data-root "$DATA_ROOT" \
        --workspace "$WORKSPACE" \
        -n 100 \
        -reg 0.001
}

stage_performance() {
    command -v Rscript >/dev/null || {
        echo "ERROR: Rscript is not available." >&2
        exit 1
    }

    Rscript "$HERE/02_calc_performance.R" \
        "$PROJECT" \
        "$WORKSPACE"
}

stage_figures() {
    command -v Rscript >/dev/null || {
        echo "ERROR: Rscript is not available." >&2
        exit 1
    }

    if [[ "$PROJECT" == "pancanatlas" ]]; then
        Rscript "$HERE/03a_pancanatlas_visual.R" \
            "$PROJECT" \
            "$WORKSPACE"
    else
        Rscript "$HERE/03b_pcawg_visual.R" \
            "$PROJECT" \
            "$WORKSPACE"
    fi
}

stage_attribution() {
    command -v Rscript >/dev/null || {
        echo "ERROR: Rscript is not available." >&2
        exit 1
    }

    "$PYTHON_BIN" "$HERE/04_compute_shap.py" \
        -p "$PROJECT" \
        --data-root "$DATA_ROOT" \
        --workspace "$WORKSPACE" \
        -reg 0.001

    SHAP_DIR="$WORKSPACE/results/shap/ExpectedGrad_${PROJECT}"

    Rscript "$HERE/05_summarize_SHAP.R" \
        0.001 \
        "$PROJECT" \
        "$SHAP_DIR" \
        "$WORKSPACE"

    Rscript "$HERE/06_shap_plot.R" \
        "$PROJECT" \
        "$SHAP_DIR" \
        "$WORKSPACE/plots/"
}

# -------------------------------------------------------------------------
# Execute requested stages
# -------------------------------------------------------------------------

for stage in "${STAGES[@]}"; do
    echo
    echo "=== Running stage: $stage ==="

    case "$stage" in
        train)
            stage_train
            ;;
        eval)
            stage_eval
            ;;
        performance)
            stage_performance
            ;;
        figures)
            stage_figures
            ;;
        attribution)
            stage_attribution
            ;;
        all)
            stage_train
            stage_eval
            stage_performance
            stage_figures
            ;;
        *)
            echo "ERROR: unknown stage '$stage'." >&2
            exit 1
            ;;
    esac
done

echo
echo "All requested stages completed."

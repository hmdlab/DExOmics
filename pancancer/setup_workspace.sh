#!/usr/bin/env bash
# Initialize the external workspace for the DExOmics pan-cancer workflow.
#
# This script does NOT create symlinks inside the Git repository.
#
# Input data are expected under:
#   $DEXOMICS_DATA/data/pancan_data/
#
# Runtime files are stored under:
#   $PANCANCER_WORKSPACE
#
# Usage:
#   bash pancancer/setup_workspace.sh [WORKSPACE]
#
# Defaults:
#   DATA_ROOT = $DEXOMICS_DATA
#               or ~/DExOmics_data
#
#   WORKSPACE = command-line argument
#               or $PANCANCER_WORKSPACE
#               or <DATA_ROOT>/pancancer
#
# Example:
#   bash pancancer/setup_workspace.sh ~/DExOmics_data/pancancer

set -euo pipefail

# -------------------------------------------------------------------------
# Resolve paths
# -------------------------------------------------------------------------

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO="$(dirname "$HERE")"

DATA_ROOT="${DEXOMICS_DATA:-$HOME/DExOmics_data}"

if [ ! -d "$DATA_ROOT" ]; then
    echo "ERROR: data root does not exist: $DATA_ROOT" >&2
    echo "Set DEXOMICS_DATA or create/provide the processed data first." >&2
    exit 1
fi

DATA_ROOT="$(cd "$DATA_ROOT" && pwd -P)"

WORKSPACE="${1:-${PANCANCER_WORKSPACE:-$DATA_ROOT/pancancer}}"

mkdir -p "$WORKSPACE"
WORKSPACE="$(cd "$WORKSPACE" && pwd -P)"

# Do not allow runtime outputs inside the Git repository.
case "$WORKSPACE/" in
    "$REPO/"*)
        echo "ERROR: workspace must be outside the Git repository." >&2
        echo "Repository: $REPO" >&2
        echo "Workspace:  $WORKSPACE" >&2
        exit 1
        ;;
esac

# -------------------------------------------------------------------------
# Create runtime directories
# -------------------------------------------------------------------------

mkdir -p \
    "$WORKSPACE/data/modeling" \
    "$WORKSPACE/results/shap" \
    "$WORKSPACE/plots" \
    "$WORKSPACE/pancanatlas_model" \
    "$WORKSPACE/pcawg_model" \
    "$WORKSPACE/test_metrics_pancanatlas" \
    "$WORKSPACE/test_metrics_pcawg"

echo "Workspace directories prepared."

# -------------------------------------------------------------------------
# Copy tracked runtime configuration
#
# Parameter JSON files are copied rather than linked because train.py
# updates n_feature_mRNA, n_feature_promoter, and n_out in place.
#
# Existing runtime files are never overwritten.
# -------------------------------------------------------------------------

copy_if_missing() {
    local src="$1"
    local dst="$2"

    if [ -e "$dst" ]; then
        if cmp -s "$src" "$dst"; then
            echo "OK    $dst"
        else
            echo "KEEP  $dst"
            echo "      existing runtime file differs from tracked template"
        fi
    else
        cp "$src" "$dst"
        echo "COPY  $dst"
    fi
}

for project in pancanatlas pcawg; do

    for split in train val test; do
        copy_if_missing \
            "$HERE/config/gene_split/${project}_${split}.csv" \
            "$WORKSPACE/data/modeling/${project}_${split}.csv"
    done

    copy_if_missing \
        "$HERE/config/${project}_params.json" \
        "$WORKSPACE/data/modeling/${project}_params.json"

done

# -------------------------------------------------------------------------
# Check processed input bundle
#
# Missing inputs are reported but do not prevent workspace initialization.
# -------------------------------------------------------------------------

PANCAN_DATA="$DATA_ROOT/data/pancan_data"

required_inputs=(
    "$PANCAN_DATA/transcriptome/pancanatlas_expid.txt"
    "$PANCAN_DATA/transcriptome/pcawg_expid.txt"

    "$PANCAN_DATA/rna_features/output_postar_rna.pkl"
    "$PANCAN_DATA/rna_features/output_postar_rna_feature_name.txt.gz"
    "$PANCAN_DATA/rna_features/output_targetscan_rna.pkl"
    "$PANCAN_DATA/rna_features/output_targetscan_rna_feature_name.txt.gz"

    "$PANCAN_DATA/promoter_features/output_gtrd_promoter.pkl"
    "$PANCAN_DATA/promoter_features/output_gtrd_promoter_feature_name.txt.gz"
)

missing=0

echo
echo "Checking processed inputs:"

for file in "${required_inputs[@]}"; do
    if [ -e "$file" ]; then
        echo "OK    $file"
    else
        echo "MISS  $file"
        missing=1
    fi
done

# -------------------------------------------------------------------------
# Summary
# -------------------------------------------------------------------------

echo
echo "============================================================"
echo "Pan-cancer workspace initialized"
echo "============================================================"
echo "Repository : $REPO"
echo "Data root  : $DATA_ROOT"
echo "Workspace  : $WORKSPACE"
echo
echo "Runtime configuration:"
echo "  $WORKSPACE/data/modeling/"
echo
echo "Models:"
echo "  $WORKSPACE/pancanatlas_model/"
echo "  $WORKSPACE/pcawg_model/"
echo
echo "Outputs:"
echo "  $WORKSPACE/test_metrics_pancanatlas/"
echo "  $WORKSPACE/test_metrics_pcawg/"
echo "  $WORKSPACE/results/"
echo "  $WORKSPACE/plots/"

if [ "$missing" -eq 0 ]; then
    echo
    echo "Processed input check: OK"
else
    echo
    echo "Processed input check: some files are missing."
    echo "Workspace initialization itself completed successfully."
fi
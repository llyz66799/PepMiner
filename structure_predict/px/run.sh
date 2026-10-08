#!/bin/bash

# =========================================================================
# Protenix Pipeline Execution Script
# =========================================================================
#   Step 1: Generate Protenix input JSON from CSV and template
#   Step 2: Parallel prediction on multiple GPUs
# =========================================================================

set -euo pipefail

# ==========================================
# 1. Configuration
# ==========================================

TARGET_COUNT=30
GPU_IDS="1" 

# --- Input Paths ---
CSV_INPUT_DIR="/path/to/run/apj_run/round1/backbone_pdb_mpnn_outputs_log_likehood_score"

# [Step 1 Input] Template JSON with MSA information
TEMPLATE_JSON="/path/to/run/apj_run/Protein_msa/px_out/apj_af3_px_ft-add-msa.json"

# --- Output Paths ---
JSON_OUTPUT_DIR="/path/to/run/apj_run/round1/backbone_pdb_mpnn_outputs_log_likehood_score_top${TARGET_COUNT}_json"

# [Step 2 Output] Protenix prediction results (.cif)
PREDICT_OUTPUT_DIR="/path/to/run/apj_run/round1/backbone_pdb_mpnn_outputs_log_likehood_score_top${TARGET_COUNT}_json_cifs"

# ==========================================
# 2. Scripts and Environment
# ==========================================

GEN_JSON_SCRIPT="./src/gen_px_json_from_csv.py"
BATCH_RUNNER_SCRIPT="./src/batch_px_ft_structure_conda.sh"

CONDA_ACTIVATE_SCRIPT="/path/to/miniconda3/bin/activate"
CONDA_ENV_NAME="pm_px"

# ==========================================
# Step 1: Generate Protenix JSON
# ==========================================
echo "------------------------------------------------"
echo "Step 1: Generating Protenix JSONs from CSVs..."
echo "Input Dir: $CSV_INPUT_DIR"
echo "Template : $TEMPLATE_JSON"
echo "Output   : $JSON_OUTPUT_DIR"
echo "Target   : $TARGET_COUNT"
echo "Note     : MSA paths rely on the template JSON configuration."
echo "------------------------------------------------"

if [ ! -f "$GEN_JSON_SCRIPT" ]; then
    echo "[Error] Python generation script not found at: $GEN_JSON_SCRIPT"
    exit 1
fi

source "$CONDA_ACTIVATE_SCRIPT" "$CONDA_ENV_NAME"

# Run JSON generation
python3 "$GEN_JSON_SCRIPT" \
    --input_dir "$CSV_INPUT_DIR" \
    --template "$TEMPLATE_JSON" \
    --output_dir "$JSON_OUTPUT_DIR" \
    --count "$TARGET_COUNT"

echo "Step 1 Completed. JSONs ready in $JSON_OUTPUT_DIR"

# ==========================================
# Step 2: Parallel Protenix Prediction
# ==========================================
echo "------------------------------------------------"
echo "Step 2: Running Protenix Prediction..."
echo "JSON Input: $JSON_OUTPUT_DIR"
echo "Result Dir: $PREDICT_OUTPUT_DIR"
echo "GPUs      : $GPU_IDS"
echo "------------------------------------------------"

if [ ! -f "$BATCH_RUNNER_SCRIPT" ]; then
    echo "[Error] Batch runner script not found at: $BATCH_RUNNER_SCRIPT"
    exit 1
fi

chmod +x "$BATCH_RUNNER_SCRIPT"

# Run parallel prediction
bash "$BATCH_RUNNER_SCRIPT" \
    "$JSON_OUTPUT_DIR" \
    "$PREDICT_OUTPUT_DIR" \
    "$GPU_IDS" \
    "$CONDA_ACTIVATE_SCRIPT" \
    "$CONDA_ENV_NAME"

echo "------------------------------------------------"
echo "All Protenix Tasks Completed Successfully."
echo "Results are in: $PREDICT_OUTPUT_DIR"
echo "------------------------------------------------"


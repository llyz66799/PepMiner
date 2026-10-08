#!/bin/bash

set -euo pipefail

source /path/to/miniconda3/bin/activate pm_af3

# ==========================================
# 1. Configuration
# ==========================================
TARGET_COUNT=10
GPU_IDS="2 3"

# [Step 1 Input] Root directory for CSVs
CSV_INPUT_DIR="../../example/output/round1/backbone_pdb_mpnn_outputs_log_likehood_score/log_likehood_score_seq"
# [Step 1 Input] Template JSON
TEMPLATE_JSON="../../example/output/Protein_msa/APJ_msa.json"
PROTEIN_MSA_DIR="../../example/output/Protein_msa/msas"

# [Step 1 Output] Generated JSON directory
JSON_OUTPUT_DIR="../../example/output/round1/backbone_pdb_mpnn_outputs_log_likehood_score_top${TARGET_COUNT}_json"

# [Step 4 Output] CIF output directory
CIF_OUTPUT_DIR="../../example/output/round1/backbone_pdb_mpnn_outputs_log_likehood_score_top${TARGET_COUNT}_json_cifs"

# ==========================================
# 2. Scripts and Environment
# ==========================================
GEN_JSON_SCRIPT="./src/gen_af3_json_from_csv.py" 
BATCH_STRUCTURE_SHELL="./src/batch_af3_structure_conda.sh"

AF3_MODEL_DIR="/path/to/af3/Parameters"
AF3_DB_DIR="/path/to/af3/databases"
AF3_RUN_SCRIPT="../../tools/af3/run_alphafold.py"
CONDA_ACTIVATE_SCRIPT="/path/to/miniconda3/bin/activate"
CONDA_ENV_NAME="pm_af3"

# ==========================================
# Step 1: Generate AF3 JSON
# ==========================================
echo "------------------------------------------------"
echo "Step 1: Generating JSONs from CSVs..."
echo "Input Dir: $CSV_INPUT_DIR"
echo "Template : $TEMPLATE_JSON"
echo "Output   : $JSON_OUTPUT_DIR"
echo "Target   : $TARGET_COUNT"
echo "------------------------------------------------"

if [ ! -f "$GEN_JSON_SCRIPT" ]; then
    echo "Error: Python script not found at $GEN_JSON_SCRIPT"
    exit 1
fi

python3 "$GEN_JSON_SCRIPT" \
    --input_dir "$CSV_INPUT_DIR" \
    --template "$TEMPLATE_JSON" \
    --output_dir "$JSON_OUTPUT_DIR" \
    --count $TARGET_COUNT

echo "Step 1 Completed. JSONs ready in $JSON_OUTPUT_DIR"

cp -r $PROTEIN_MSA_DIR $JSON_OUTPUT_DIR

# ==========================================
# Step 2: Parallel AF3 Prediction
# ==========================================
echo "------------------------------------------------"
echo "Step 4: Running AF3 Structure Prediction..."
echo "JSON Input: $JSON_OUTPUT_DIR"
echo "CIF Output: $CIF_OUTPUT_DIR"
echo "GPUs      : $GPU_IDS"
echo "------------------------------------------------"

if [ ! -f "$BATCH_STRUCTURE_SHELL" ]; then
    echo "Error: Batch script not found at $BATCH_STRUCTURE_SHELL"
    exit 1
fi

chmod +x "$BATCH_STRUCTURE_SHELL"

bash "$BATCH_STRUCTURE_SHELL" \
    "$JSON_OUTPUT_DIR" \
    "$CIF_OUTPUT_DIR" \
    "$AF3_MODEL_DIR" \
    "$AF3_DB_DIR" \
    "$GPU_IDS" \
    "$AF3_RUN_SCRIPT" \
    "$CONDA_ACTIVATE_SCRIPT" \
    "$CONDA_ENV_NAME"

echo "------------------------------------------------"
echo "All Pipeline Steps Completed Successfully."
echo "------------------------------------------------"

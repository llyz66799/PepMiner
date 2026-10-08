#!/bin/bash

set -e

# ==========================================
# Arguments received from the main script
# ==========================================
MSA_OUTPUT_DIR="$1"       # Directory containing input JSONs / AF3 output
PROTEIN_ID="$2"           # Protein Identifier
MSA_FINAL_SAVE_DIR="$3"   # Directory to save final .a3m files
AF3_RUN_SCRIPT="$4"       # Path to run_alphafold.py
EXTRACT_MSA_SCRIPT="$5"   # Path to extract_af3_msa.py
AF3_MODEL_DIR="$6"        # Path to AF3 models
AF3_DB_DIR="$7"           # Path to AF3 database
CONDA_ACTIVATE_SCRIPT="$8" # Path to conda activate script
CONDA_ENV_NAME="$9"       # Name of the conda environment
GPU_ID="${10}"            # GPU device ID

# ==========================================
# Execution Logic
# ==========================================
echo ">>> [Sub-script] Starting batch_af3_msa.sh"
echo ">>> [Sub-script] Target Protein: $PROTEIN_ID"
echo ">>> [Sub-script] GPU Device: $GPU_ID"

# 1. Activate Conda environment
source "$CONDA_ACTIVATE_SCRIPT" "$CONDA_ENV_NAME"
# --- AF3/JAX GPU memory: allocate on demand (no fixed preallocation), so
# --- nvidia-smi shows real usage. Set AF3_PREALLOCATE=true to restore JAX's
# --- default preallocation behavior.
export XLA_PYTHON_CLIENT_PREALLOCATE="${AF3_PREALLOCATE:-false}"
unset XLA_PYTHON_CLIENT_MEM_FRACTION

# 2. Set up directory variables
AF3_JSON_DIR="$MSA_OUTPUT_DIR"
AF3_OUTPUT_DIR="$MSA_OUTPUT_DIR"

# Ensure the final save directory exists
mkdir -p "$MSA_FINAL_SAVE_DIR"

# Check for input JSON files
count_json=$(find "$AF3_JSON_DIR" -maxdepth 1 -name "*.json" | wc -l)

if [ "$count_json" -eq 0 ]; then
    echo "No JSON files found in $AF3_JSON_DIR. Skipping AF3 execution."
else
    for json_file in "$AF3_JSON_DIR"/*.json; do
        json_filename=$(basename "$json_file" .json)
        
        # Define the expected path for the AF3 output data file
        af3_result_json="$AF3_OUTPUT_DIR/$PROTEIN_ID/${PROTEIN_ID}_data.json"
        
        # --- 2.1 Run AF3 (skip if output already exists) ---
        if [ -f "$af3_result_json" ]; then
            echo "[Check] Output file already exists: $af3_result_json. Skipping AF3 run."
        else
            echo "[Running] Processing AF3 for: $json_filename (GPU: $GPU_ID)"
            
            # 使用传入的 GPU_ID
            CUDA_VISIBLE_DEVICES="$GPU_ID" python "$AF3_RUN_SCRIPT" \
                --json_path="$json_file" \
                --model_dir="$AF3_MODEL_DIR" \
                --db_dir="$AF3_DB_DIR" \
                --output_dir="$AF3_OUTPUT_DIR" \
                --norun_inference
        fi
        
        # --- 2.2 Extract MSA using the standalone script ---
        if [ -f "$af3_result_json" ]; then
            echo "[Extracting] Extracting MSA from $af3_result_json ..."
            
            python "$EXTRACT_MSA_SCRIPT" \
                --input_json "$af3_result_json" \
                --output_dir "$MSA_FINAL_SAVE_DIR" \
                --protein_name "$PROTEIN_ID"
            
            if [ $? -eq 0 ]; then
                echo "Success: MSA extracted for $json_filename"
            else
                echo "Error: MSA extraction script failed for $json_filename"
            fi
        else
            echo "Warning: Expected data file $af3_result_json not found. Cannot extract MSA."
        fi
        
        echo "Finished processing $json_filename"
    done
fi

# 3. Deactivate environment
conda deactivate
echo ">>> [Sub-script] batch_af3_msa.sh completed."
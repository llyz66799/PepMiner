#!/bin/bash
set -e

# ================= Arguments =================
# Received from Python subprocess
GPU_CSV=$1           # e.g., "0,1,2,3"
JSON_DIR=$2          # Directory containing input_gpu_X.json
OUT_ROOT=$3          # Root output directory
CKPT_PATH=$4
N_BATCHES=$5
BATCH_SIZE=$6
CONDA_PATH=$7        # Path to conda script (e.g., activate.sh)
ENV_NAME=$8          # Environment name (e.g., rfd3_env)
# =============================================

# Convert CSV to array
IFS=',' read -r -a GPU_ARRAY <<< "$GPU_CSV"

# Prepare lists for parallel execution
INPUT_FILES=()
OUTPUT_DIRS=()

for gpu in "${GPU_ARRAY[@]}"; do
    # Verify input file existence
    json_file="${JSON_DIR}/input_gpu_${gpu}.json"
    if [ ! -f "$json_file" ]; then
        echo "Error: Input file $json_file missing."
        exit 1
    fi
    INPUT_FILES+=("$json_file")
    
    # Prepare output subdir
    sub_out="${OUT_ROOT}/gpu_${gpu}"
    mkdir -p "$sub_out"
    OUTPUT_DIRS+=("$sub_out")
done

# --- Worker Function ---
run_task() {
    local gpu=$1
    local inp=$2
    local out=$3
    local ckpt=$4
    local nb=$5
    local bs=$6
    local conda_path=$7
    local env_name=$8

    # 1. Activate Environment (Exact same method as Python)
    source "$conda_path" "$env_name"

    if python -c "import sys, json; sys.exit(0 if json.load(open('$inp')) == {} else 1)"; then
        echo ">>> [GPU $gpu] SKIP: $(basename "$inp") is empty {}"
        exit 0
    fi

    echo ">>> [GPU $gpu] Start: $(basename "$inp")"

    # 2. Run RFdiffusion
    # Using 'exec' to replace shell process for better signal handling
    exec env CUDA_VISIBLE_DEVICES="$gpu" rfd3 design \
        out_dir="$out" \
        ckpt_path="$ckpt" \
        inputs="$inp" \
        n_batches="$nb" \
        diffusion_batch_size="$bs"
}
export -f run_task

# --- Execute Parallel ---
# --halt now,fail=1: If ANY job fails, kill all running jobs immediately and exit 1
# --line-buffer: Keep log output clean
# -j: Number of jobs equals number of GPUs

num_jobs=${#GPU_ARRAY[@]}

echo ">>> [RFD3 Parallel] Launching $num_jobs tasks..."

parallel --halt now,fail=1 --line-buffer -j "$num_jobs" \
    run_task {1} {2} {3} "$CKPT_PATH" "$N_BATCHES" "$BATCH_SIZE" "$CONDA_PATH" "$ENV_NAME" \
    ::: "${GPU_ARRAY[@]}" \
    :::+ "${INPUT_FILES[@]}" \
    :::+ "${OUTPUT_DIRS[@]}"

echo ">>> [RFD3 Parallel] All tasks completed successfully."
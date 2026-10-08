#!/bin/bash

# =========================================================================
# Protenix Multi-GPU Parallel Execution Script (Auto-Generate Seeds Version)
# =========================================================================
#
# Usage:
#   bash run_protenix.sh <INPUT_DIR> <OUTPUT_DIR> <GPU_IDS> <CONDA_PATH> <ENV_NAME> <NUM_SEEDS>
#
# Example:
#   bash run_protenix.sh ./inputs ./outputs "0 1" ~/anaconda3/etc/profile.d/conda.sh protenix_env 5
#   (This will generate 5 random seeds and run them for each task)
# =========================================================================

# --- 1. Arguments & Configuration ---
JSON_DIR="$1"         # Input directory
OUTPUT_DIR="$2"       # Output directory
GPU_IDS_STRING="$3"   # GPU IDs (e.g., "0 1 2 3")
CONDA_ACTIVATE="$4"   # Path to conda activate
CONDA_ENV="$5"        # Conda environment name
NUM_SEEDS="$6"        # [NEW] Integer: Number of seeds to generate (e.g., 3)
CLEANUP_PRUNER="${7:-}"     # scripts/cleanup.py (empty = cleanup disabled)
CLEANUP_TIER="${8:-standard}"
CLEANUP_REPORT="${9:-}"
CLEANUP_PROJECT="${10:-}"

# 1.1 Validation for Seed Count
if ! [[ "$NUM_SEEDS" =~ ^[0-9]+$ ]] || [ "$NUM_SEEDS" -le 0 ]; then
    echo "[Error] Please provide a valid integer for NUM_SEEDS (6th argument)."
    exit 1
fi

# 1.2 Generate Random Seeds List
SEED_ARRAY=()
echo ">>> Generating $NUM_SEEDS random seeds..."
for ((i=0; i<NUM_SEEDS; i++)); do
    r_seed=$RANDOM
    SEED_ARRAY+=($r_seed)
done

SEED_LIST=$(IFS=','; echo "${SEED_ARRAY[*]}")

echo ">>> Seeds generated: $SEED_LIST"

# Convert GPU string to array
IFS=' ' read -r -a GPU_IDS <<< "$GPU_IDS_STRING"
NUM_GPUS=${#GPU_IDS[@]}

set -e

# --- 2. Validation & Setup ---
if [ "$NUM_GPUS" -eq 0 ]; then echo "[Error] No GPU IDs provided."; exit 1; fi
if [[ ! -d "$JSON_DIR" ]]; then echo "[Error] Input directory not found: $JSON_DIR"; exit 1; fi

# Activate Environment
source "$CONDA_ACTIVATE" "$CONDA_ENV"

if ! command -v protenix &> /dev/null; then echo "[Error] 'protenix' command not found."; exit 1; fi
if ! command -v parallel &> /dev/null; then echo "[Error] 'parallel' command not found."; exit 1; fi

mkdir -p "$OUTPUT_DIR"

echo ">>> Configuration Loaded:"
echo "  - GPUs: ${GPU_IDS[*]}"
echo "  - Input: $JSON_DIR"
echo "  - Output: $OUTPUT_DIR"
echo "  - Seeds Count: $NUM_SEEDS (Values: $SEED_LIST)"
echo "----------------------------------------"

# --- 3. Core Worker Function ---
process_task() {
    local json_file="$1"
    local gpu_id="$2"
    local filename=$(basename "$json_file" .json)
    local job_out_dir="$OUTPUT_DIR/$filename"

    echo ">> [GPU $gpu_id] Starting: $filename (Seeds: $SEED_LIST)"

    CUDA_VISIBLE_DEVICES="$gpu_id" protenix predict \
        --input "$json_file" \
        --out_dir "$OUTPUT_DIR" \
        --seeds "$SEED_LIST" \
        --model_name "protenix_base_constraint_v0.5.0" \
        > /dev/null 2>&1

    # Verify output
    local has_cif=$(find "$job_out_dir" -name "*.cif" -print -quit 2>/dev/null)

    if [ -n "$has_cif" ]; then
        echo "<< [GPU $gpu_id] Completed: $filename"
    else
        echo "!! [GPU $gpu_id] Failed: $filename (No .cif files generated)"
    fi

    # --- tiered cleanup hook (never fails the job) ---
    if [ -n "$CLEANUP_PRUNER" ]; then
        python3 "$CLEANUP_PRUNER" --project-out-dir "$CLEANUP_PROJECT" --stage px_job --tool px \
            --job-dir "$job_out_dir" --tier "$CLEANUP_TIER" \
            --report "$CLEANUP_REPORT" --apply --quiet || true
    fi
}

# Export for GNU Parallel
export -f process_task
export CLEANUP_PRUNER CLEANUP_TIER CLEANUP_REPORT CLEANUP_PROJECT
export OUTPUT_DIR
export SEED_LIST

# --- 4. Task Scheduling ---
echo ">>> Scanning tasks..."

task_list=$(mktemp)
trap 'rm -f "$task_list"' EXIT

count=0
find "$JSON_DIR" -maxdepth 1 -name "*.json" | sort | while read -r json_file; do
    filename=$(basename "$json_file" .json)
    job_out_dir="$OUTPUT_DIR/$filename"
    
    # Skip logic
    should_skip=false
    if [ -d "$job_out_dir" ]; then
        cif_exists=$(find "$job_out_dir" -name "*.cif" -print -quit 2>/dev/null)
        if [ -n "$cif_exists" ]; then
            should_skip=true
        fi
    fi

    if [ "$should_skip" = true ]; then
        echo "  - [Skip] Output valid (cif found): $filename"
        continue
    else
        if [ -d "$job_out_dir" ]; then
            echo "  - [Resume] Retrying: $filename"
        fi
    fi

    # GPU Assignment
    gpu_index=$(( count % NUM_GPUS ))
    assigned_gpu=${GPU_IDS[$gpu_index]}

    printf "%s\t%s\n" "$json_file" "$assigned_gpu" >> "$task_list"
    count=$((count + 1))
done

total_tasks=$(wc -l < "$task_list")

if [ "$total_tasks" -eq 0 ]; then
    echo ">>> No new tasks to process."
    exit 0
fi

# --- 5. Execution ---
echo "----------------------------------------"
echo ">>> Starting execution of $total_tasks tasks..."

parallel \
    --colsep '\t' \
    --jobs "$NUM_GPUS" \
    --joblog "$OUTPUT_DIR/run_log.txt" \
    --bar \
    'process_task {1} {2}' < "$task_list"

echo "----------------------------------------"
echo ">>> All tasks finished."

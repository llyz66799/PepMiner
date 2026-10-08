#!/bin/bash

# =========================================================================
# Protenix Multi-GPU Parallel Execution Script (CIF Check Version)
# =========================================================================
#
# Description:
#   Distributes .json inference tasks across multiple GPUs using GNU Parallel.
#   Skips tasks only if valid .cif output files already exist.
#
# Usage:
#   bash run_protenix.sh <INPUT_DIR> <OUTPUT_DIR> <GPU_IDS> <CONDA_PATH> <ENV_NAME>
# =========================================================================

# --- 1. Arguments & Configuration ---
JSON_DIR="$1"         # Directory containing input .json files
OUTPUT_DIR="$2"       # Directory for output results
GPU_IDS_STRING="$3"   # GPU IDs (e.g., "0 1 2 3")
CONDA_ACTIVATE="$4"   # Path to conda activate script
CONDA_ENV="$5"        # Conda environment name
CLEANUP_PRUNER="${6:-}"     # scripts/cleanup.py (empty = cleanup disabled)
CLEANUP_TIER="${7:-standard}"
CLEANUP_REPORT="${8:-}"
CLEANUP_PROJECT="${9:-}"

# Convert GPU string to array
IFS=' ' read -r -a GPU_IDS <<< "$GPU_IDS_STRING"
NUM_GPUS=${#GPU_IDS[@]}

set -e # Exit immediately if a command exits with a non-zero status

# --- 2. Validation & Setup ---
if [ "$NUM_GPUS" -eq 0 ]; then
    echo "[Error] No GPU IDs provided."
    exit 1
fi

if [[ ! -d "$JSON_DIR" ]]; then
    echo "[Error] Input directory not found: $JSON_DIR"
    exit 1
fi

# Activate Environment
source "$CONDA_ACTIVATE" "$CONDA_ENV"

# Check if Protenix and GNU Parallel are installed
if ! command -v protenix &> /dev/null; then
    echo "[Error] 'protenix' command not found. Check environment."
    exit 1
fi
if ! command -v parallel &> /dev/null; then
    echo "[Error] 'parallel' command not found. Please install GNU Parallel."
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

echo ">>> Configuration Loaded:"
echo "  - GPUs: ${GPU_IDS[*]}"
echo "  - Input: $JSON_DIR"
echo "  - Output: $OUTPUT_DIR"
echo "----------------------------------------"

# --- 3. Core Worker Function ---
process_task() {
    local json_file="$1"
    local gpu_id="$2"
    local filename=$(basename "$json_file" .json)
    
    # Define job output path
    local job_out_dir="$OUTPUT_DIR/$filename"

    echo ">> [GPU $gpu_id] Starting: $filename"

    # Run Protenix
    CUDA_VISIBLE_DEVICES="$gpu_id" protenix predict \
        --input "$json_file" \
        --out_dir "$OUTPUT_DIR" \
        > /dev/null 2>&1

    # Verify Output (Modified to check for .cif files)
    # limit search to avoid hanging on massive dirs, -print -quit returns on first match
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

export -f process_task
export CLEANUP_PRUNER CLEANUP_TIER CLEANUP_REPORT CLEANUP_PROJECT
export OUTPUT_DIR

# --- 4. Task Scheduling ---
echo ">>> Scanning tasks..."

task_list=$(mktemp)
trap 'rm -f "$task_list"' EXIT

count=0
# Find all json files
find "$JSON_DIR" -maxdepth 1 -name "*.json" | sort | while read -r json_file; do
    filename=$(basename "$json_file" .json)
    job_out_dir="$OUTPUT_DIR/$filename"
    
    # Skip if valid .cif already exists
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
            echo "  - [Resume] Incomplete output (no cif): $filename -> Retrying"
        fi
    fi

    # Round-Robin GPU Assignment
    gpu_index=$(( count % NUM_GPUS ))
    assigned_gpu=${GPU_IDS[$gpu_index]}

    # Append to task list: input_file <tab> gpu_id
    printf "%s\t%s\n" "$json_file" "$assigned_gpu" >> "$task_list"
    
    count=$((count + 1))
done

total_tasks=$(wc -l < "$task_list")

if [ "$total_tasks" -eq 0 ]; then
    echo ">>> No new tasks to process (All results contain .cif files)."
    exit 0
fi

# --- 5. Execution ---
echo "----------------------------------------"
echo ">>> Starting execution of $total_tasks tasks..."

# Run with GNU Parallel
parallel \
    --colsep '\t' \
    --jobs "$NUM_GPUS" \
    --joblog "$OUTPUT_DIR/run_log.txt" \
    --bar \
    'process_task {1} {2}' < "$task_list"

echo "----------------------------------------"
echo ">>> All tasks finished."

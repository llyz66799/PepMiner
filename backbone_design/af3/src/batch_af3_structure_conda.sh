#!/bin/bash

# =========================================================================
# Arguments received from the main script
# =========================================================================
JSON_DIR="$1"         # Input directory containing .json files
OUTPUT_DIR="$2"       # Output directory for results
MODELS_DIR="$3"       # Path to AF3 models
DATABASES_DIR="$4"    # Path to AF3 databases
GPU_IDS_STRING="$5"   # GPU IDs (e.g., "0 2 3")
AF3_RUN_SCRIPT="$6"   # Path to run_alphafold.py (Host path)
CONDA_ACTIVATE="$7"   # Path to conda activate script
CONDA_ENV="$8"        # Conda environment name
CLEANUP_PRUNER="${9:-}"     # scripts/cleanup.py (empty = cleanup disabled)
CLEANUP_TIER="${10:-standard}"
CLEANUP_REPORT="${11:-}"
CLEANUP_PROJECT="${12:-}"

# Convert the GPU string back into an array
IFS=' ' read -r -a GPU_IDS <<< "$GPU_IDS_STRING"

# =========================================================================
# Main Logic
# =========================================================================

set -e

# --- 1. Initialization and Environment Checks ---
NUM_GPUS=${#GPU_IDS[@]}

if [ "$NUM_GPUS" -eq 0 ]; then
    echo "Error: No GPU IDs provided!"
    exit 1
fi

if [[ ! -d "$JSON_DIR" ]]; then
    echo "Error: Input JSON directory not found: $JSON_DIR"
    exit 1
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Activate Conda Environment
echo ">>> [Sub-script] Activating Conda environment: $CONDA_ENV"
source "$CONDA_ACTIVATE" "$CONDA_ENV"
# --- AF3/JAX GPU memory: allocate on demand (no fixed preallocation), so
# --- nvidia-smi shows real usage. Set AF3_PREALLOCATE=true to restore JAX's
# --- default preallocation behavior.
export XLA_PYTHON_CLIENT_PREALLOCATE="${AF3_PREALLOCATE:-false}"
unset XLA_PYTHON_CLIENT_MEM_FRACTION

echo ">>> [Sub-script] Configuration Loaded:"
echo "  - GPU IDs: ${GPU_IDS[*]}"
echo "  - Input JSON Dir: $JSON_DIR"
echo "  - Output Dir: $OUTPUT_DIR"
echo "  - AF3 Script: $AF3_RUN_SCRIPT"
echo "----------------------------------------"

# --- 2. Define Core Processing Function ---
# This function handles a single JSON file and is called by GNU Parallel.
process_single_json() {
    local json_file="$1"
    local gpu_id="$2"
    local json_filename=$(basename "$json_file" .json)
    
    # Define the expected data file path
    # Standard AF3 output: output_dir/job_name/job_name_data.json
    local output_data_file="$OUTPUT_DIR/$json_filename/${json_filename}_data.json"

    echo ">> [GPU $gpu_id] Processing: $json_filename"

    # Execute AlphaFold 3 using the Conda environment
    # We set CUDA_VISIBLE_DEVICES to the specific GPU assigned to this task
    CUDA_VISIBLE_DEVICES="$gpu_id" python "$AF3_RUN_SCRIPT" \
        --json_path="$json_file" \
        --model_dir="$MODELS_DIR" \
        --db_dir="$DATABASES_DIR" \
        --output_dir="$OUTPUT_DIR" > /dev/null 2>&1

    # Check if the run was successful (file existence check)
    if [ -f "$output_data_file" ]; then
        echo "<< [GPU $gpu_id] Finished successfully: $json_filename"
    else
        echo "!! [GPU $gpu_id] Failed (Output not found): $json_filename"
    fi

    # --- tiered cleanup hook (minimal/standard per config; never fails the job) ---
    if [ -n "$CLEANUP_PRUNER" ]; then
        python3 "$CLEANUP_PRUNER" --project-out-dir "$CLEANUP_PROJECT" --stage af3_job \
            --job-dir "$OUTPUT_DIR/$json_filename" --tier "$CLEANUP_TIER" \
            --report "$CLEANUP_REPORT" --apply --quiet || true
    fi
}

# Export function and variables so GNU Parallel sub-shells can access them
export -f process_single_json
export CLEANUP_PRUNER CLEANUP_TIER CLEANUP_REPORT CLEANUP_PROJECT
export JSON_DIR OUTPUT_DIR MODELS_DIR DATABASES_DIR AF3_RUN_SCRIPT

# --- 3. Find and Filter Tasks ---
echo "Finding .json files and filtering completed tasks..."

# Find all JSON files
all_json_files=()
while IFS= read -r file; do
    all_json_files+=("$file")
done < <(find "$JSON_DIR" -maxdepth 1 -type f -name '*.json' | sort)

# Filter out tasks that are already done
files_to_process=()
for json_file in "${all_json_files[@]}"; do
    base_filename=$(basename "$json_file" .json)
    check_output_file="$OUTPUT_DIR/$base_filename/${base_filename}_model.cif"
    check_output_dir="$OUTPUT_DIR/$base_filename"

    # Check if the output file already exists
    if [ -f "$check_output_file" ]; then
        echo "  - [Skip] Already exists: $base_filename"
        continue
    
    # Check for incomplete directories
    elif [[ -d "$check_output_dir" ]]; then
        echo "  - [Rerun] Found incomplete directory: $base_filename"
        echo "      => Cleaning directory..."
        rm -rf "$check_output_dir"
    fi
    
    files_to_process+=("$json_file")
done

if [ ${#files_to_process[@]} -eq 0 ]; then
    echo "All JSON files have been processed or no files found."
    exit 0
fi

# --- 4. Create Static Task List ---
tasklist=$(mktemp)
trap 'rm -f "$tasklist"' EXIT

echo "Assigning GPUs to tasks..."
count=0
for json_file in "${files_to_process[@]}"; do
    # Round-robin GPU assignment
    gpu_index=$(( count % NUM_GPUS ))
    gpu_id=${GPU_IDS[$gpu_index]}
    
    # Write "filepath [tab] gpu_id" to the task list
    printf "%s\t%s\n" "$json_file" "$gpu_id" >> "$tasklist"
    count=$((count + 1))
done

# --- 5. Execute Parallel Processing ---
echo "----------------------------------------"
echo "Starting parallel execution... (Logging to af3_parallel_conda.log)"

# Run tasks using GNU Parallel
parallel \
    --colsep '\t' \
    --jobs "$NUM_GPUS" \
    --progress \
    --eta \
    --joblog $OUTPUT_DIR/af3_parallel_conda.log \
    'process_single_json {1} {2}' < "$tasklist"

# Deactivate conda at the end (optional in sub-shell but good practice)
conda deactivate
echo ">>> [Sub-script] All tasks completed."
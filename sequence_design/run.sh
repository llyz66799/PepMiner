#!/bin/bash
set -e
set -o pipefail

# ================= Configuration =================

source /path/to/miniconda3/bin/activate pm_mlfold

# 1. Paths
INPUT_DIR="../example/output/round1/backbone_pdb"
OUTPUT_DIR="../example/output/round1/backbone_pdb_mpnn_outputs"
MPNN_BASE="../tools/mpnn"
SCRIPT_PATH="./src/batch_run_mpnn.py"

# 2. ProteinMPNN Parameters
CHAIN="A"
NUM_SEQS=10
TEMP=1
BATCH_SIZE=10

# 3. Resources
GPU_IDS="1"
TASKS_PER_GPU=2

# ==========================================

echo "---------------------------------------"
echo "Starting ProteinMPNN Batch Design"
echo "Time: $(date)"
echo "---------------------------------------"

mkdir -p "$OUTPUT_DIR"

python "$SCRIPT_PATH" \
    --input_dir "$INPUT_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --mpnn_base "$MPNN_BASE" \
    --chain "$CHAIN" \
    --num_seqs "$NUM_SEQS" \
    --temp "$TEMP" \
    --batch_size "$BATCH_SIZE" \
    --gpus "$GPU_IDS" \
    --tasks_per_gpu "$TASKS_PER_GPU"

echo "---------------------------------------"
echo "Task Completed Successfully!"

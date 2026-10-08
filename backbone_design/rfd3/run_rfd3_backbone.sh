#!/bin/bash
set -e

# [新增] 安全机制：按 Ctrl+C 时自动杀死后台 GPU 任务
trap 'echo "Pipeline interrupted. Killing background GPU jobs..."; kill $(jobs -p) 2>/dev/null; exit 1' SIGINT

# =================================================================
#                         USER CONFIGURATION
# =================================================================

# --- 1. Environment ---
CONDA_PATH="/path/to/miniconda3/bin/activate"
RDF3_ENV_NAME="pm_rfd3"
BASE_ENV_NAME="pm_base"

# GPU 设置
GPU_IDS=("2" "3")

# --- 2. File Paths ---
INPUT_JSON="../../example/input/rfd3/rfd3_example.json"
CKPT_PATH="../../tools/rdf3/checkpoint/rfd3_latest.ckpt"

# --- 3. Output Settings ---
RFD3_OUT_DIR="../../example/output/round1/rdf3_backbone"
FINAL_PDB_DIR="../../example/output/round1/backbone_pdb"
TEMP_JSON_DIR="${RFD3_OUT_DIR}/temp_jsons"

# --- 4. Generation Parameters ---
# 这里定义变量，下面引用
N_BATCHES=1      #seed数
BATCH_SIZE=6     #1个seed对应样本数

# --- 5. Script Locations ---
SCRIPT_SPLIT_JSON="./src/split_json.py"
SCRIPT_RFD3="./src/run_rfd3.sh"
SCRIPT_PROCESS="./src/get_rfd3_pdb.py"

# =================================================================
#                        EXECUTION FLOW
# =================================================================

echo "=========================================="
echo " Pipeline Started: $(date)"
echo "=========================================="

# Step 0: Split JSON
echo -e "\n--- Step 0: Splitting Input JSON ---"
source "$CONDA_PATH" "$BASE_ENV_NAME"
python "$SCRIPT_SPLIT_JSON" \
    --input "$INPUT_JSON" \
    --out_dir "$TEMP_JSON_DIR" \
    --gpu_ids "${GPU_IDS[@]}"

# Step 1: RFdiffusion
echo -e "\n--- Step 1: Running RFdiffusion on GPUs ---"
source "$CONDA_PATH" "$RDF3_ENV_NAME"
mkdir -p "$RFD3_OUT_DIR"

for gpu in "${GPU_IDS[@]}"; do
    GPU_INPUT="${TEMP_JSON_DIR}/input_gpu_${gpu}.json"
    SUB_DIR="${RFD3_OUT_DIR}/gpu_${gpu}"
    
    if [ ! -s "$GPU_INPUT" ] || grep -q "{}" "$GPU_INPUT"; then
        continue
    fi

    echo " > Launching GPU $gpu..."
    mkdir -p "$SUB_DIR"

    bash "$SCRIPT_RFD3" \
        "$gpu" \
        "$GPU_INPUT" \
        "$SUB_DIR" \
        "$CKPT_PATH" \
        "$N_BATCHES" \
        "$BATCH_SIZE" &
done

echo "Waiting for jobs to finish..."
wait # 等待所有后台任务

echo "All GPU jobs finished."

# Step 2: Merge Outputs
echo -e "\n--- Step 2: Merging Outputs ---"
ORIG_NAME=$(basename "$INPUT_JSON" .json)
for gpu in "${GPU_IDS[@]}"; do
    SUB_DIR="${RFD3_OUT_DIR}/gpu_${gpu}"
    
    # 定义 Python 脚本生成的临时文件名前缀（需要被去除的部分）
    # 例如: "input_gpu_2_"
    JUNK_PREFIX="input_gpu_${gpu}_"

    if [ -d "$SUB_DIR" ] && [ "$(ls -A "$SUB_DIR")" ]; then
         for file in "$SUB_DIR"/*; do
            if [ -f "$file" ]; then
                filename=$(basename "$file")

                clean_name="${filename//$JUNK_PREFIX/}"
                
                # 移动并重命名
                mv "$file" "${RFD3_OUT_DIR}/${ORIG_NAME}_${clean_name}"
            fi
        done
        rm -rf "$SUB_DIR"
    elif [ -d "$SUB_DIR" ]; then
        rm -rf "$SUB_DIR"
    fi
done

# Step 3: Processing
echo -e "\n--- Step 3: Post-processing PDBs ---"
source "$CONDA_PATH" "$BASE_ENV_NAME"
python "$SCRIPT_PROCESS" \
    --source "$RFD3_OUT_DIR" \
    --target "$FINAL_PDB_DIR"

echo "=========================================="
echo " Pipeline Complete."
echo " Output saved to: $FINAL_PDB_DIR"
echo "=========================================="
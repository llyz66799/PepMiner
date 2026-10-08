#!/bin/bash
# ==============================================================================
# Script 2: Backbone Design & AF3 Prediction
# 功能: 读取 Pattern -> 生成 JSON (复用 MSA) -> 批量 AF3 -> 转 PDB
# 前置条件: 必须先运行 01_run_msa.sh
# ==============================================================================

# ==========================================
# 1. 基础配置
# ==========================================
INPUT_FILE="../../example/input/af3/af3_example.json"
PATTERN_JSON_FILE="../../example/input/design_pep_X_patterns.json"
PROTEIN_ID="APJ"

# [输入] 这里必须指向 脚本1 生成的 MSA 目录
PREPARED_MSA_DIR="../../example/output/Protein_msa/msas"

# [输出] 统一输出目录
BASE_OUTPUT_DIR="../../example/output/round1/af3_backbone_json"
BASE_PDB_OUTPUT_DIR="../../example/output/round1/backbone_pdb"

FILE_COUNT=1
SEED_COUNT=1
GPU_IDS="1"

# ==========================================
# 2. 脚本路径 & 环境
# ==========================================
GEN_BACKBONE_SCRIPT="./src/gen_af3_backbone_json.py"
BATCH_STRUCTURE_SHELL="./src/batch_af3_structure_conda.sh"
CONVERT_PDB_SCRIPT="./src/get_pdb_backbone.py"
AF3_RUN_SCRIPT="../../tools/af3/run_alphafold.py" 

AF3_MODEL_DIR="/path/to/af3/Parameters"
AF3_DB_DIR="/path/to/af3/databases"
CONDA_ACTIVATE_SCRIPT="/path/to/miniconda3/bin/activate"
CONDA_ENV_NAME="pm_af3"

# ==========================================
# 3. 检查 MSA 是否存在
# ==========================================
if [ ! -d "$PREPARED_MSA_DIR" ]; then
    echo "Error: MSA directory not found at $PREPARED_MSA_DIR"
    echo "Please run 'run_msa.sh' first."
    exit 1
fi

# ==========================================
# 4. 解析 Pattern JSON
# ==========================================
if [ ! -f "$PATTERN_JSON_FILE" ]; then
    echo "Error: Pattern JSON file not found."
    exit 1
fi

# 解析 JSON 为 "ID|Pattern" 格式
CONFIG_LIST=$(python3 -c "import json; data = json.load(open('$PATTERN_JSON_FILE')); print(' '.join([f\"{item['id']}|{item['pattern']}\" for item in data]))")

if [ -z "$CONFIG_LIST" ]; then
    echo "Error: Failed to parse JSON or list is empty."
    exit 1
fi
CONFIG_ARRAY=($CONFIG_LIST)

echo "Loaded ${#CONFIG_ARRAY[@]} configurations."

# ==========================================
# 5. 准备工作目录
# ==========================================
mkdir -p "$BASE_OUTPUT_DIR"

# [关键] 将之前准备好的 MSA 复制到当前工作目录
# AF3 脚本通常会在 JSON 同级目录下找 "msas" 文件夹，或者 JSON 内部指定的相对路径
echo "Copying MSAs to base output directory..."
cp -r "$PREPARED_MSA_DIR" "$BASE_OUTPUT_DIR/"

# ==========================================
# Phase 1: 生成所有 Backbone JSON
# ==========================================
echo "------------------------------------------------"
echo "Phase 1: Generating Backbone JSONs..."
echo "------------------------------------------------"

for ITEM in "${CONFIG_ARRAY[@]}"; do
    CURRENT_ID="${ITEM%|*}"      
    CURRENT_PATTERN="${ITEM#*|}" 

    echo ">>> Task: $CURRENT_ID | Pattern: $CURRENT_PATTERN"

    # 使用 ${PROTEIN_ID}_${CURRENT_ID} 作为 identifier，防止文件名冲突
    python3 "$GEN_BACKBONE_SCRIPT" \
        --input "$INPUT_FILE" \
        --output "$BASE_OUTPUT_DIR" \
        --identifier "${PROTEIN_ID}_${CURRENT_ID}" \
        --pattern "$CURRENT_PATTERN" \
        --count $FILE_COUNT \
        --seed-count $SEED_COUNT \
        --msa-dir "./msas"

    if [ $? -ne 0 ]; then echo "Error generating JSON for $CURRENT_ID"; fi
done

# ==========================================
# Phase 2: 批量运行 AF3
# ==========================================
ALL_CIF_OUTPUT_DIR="${BASE_OUTPUT_DIR}_cifs"
mkdir -p "$ALL_CIF_OUTPUT_DIR"

echo "------------------------------------------------"
echo "Phase 2: Running AF3 prediction..."
echo "------------------------------------------------"

chmod +x "$BATCH_STRUCTURE_SHELL"
bash "$BATCH_STRUCTURE_SHELL" \
    "$BASE_OUTPUT_DIR" \
    "$ALL_CIF_OUTPUT_DIR" \
    "$AF3_MODEL_DIR" \
    "$AF3_DB_DIR" \
    "$GPU_IDS" \
    "$AF3_RUN_SCRIPT" \
    "$CONDA_ACTIVATE_SCRIPT" \
    "$CONDA_ENV_NAME"

if [ $? -ne 0 ]; then echo "Error: AF3 prediction failed."; exit 1; fi

# ==========================================
# Phase 3: 转换 PDB
# ==========================================
echo "------------------------------------------------"
echo "Phase 3: Converting to PDB..."
echo "------------------------------------------------"

mkdir -p "$BASE_PDB_OUTPUT_DIR"

source "$CONDA_ACTIVATE_SCRIPT" "pymol"

python "$CONVERT_PDB_SCRIPT" \
    --input_dir "$ALL_CIF_OUTPUT_DIR" \
    --output_dir "$BASE_PDB_OUTPUT_DIR"

conda deactivate

echo "################################################################"
echo "All tasks completed."
echo "Final PDBs: $BASE_PDB_OUTPUT_DIR"
echo "################################################################"
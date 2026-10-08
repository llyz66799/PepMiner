#!/bin/bash
# ==============================================================================
# Protenix Backbone Design Script
# 功能: 读取 Pattern -> 生成 Protenix JSON (自动生成配套MSA) -> 批量推理 -> 转 PDB
# ==============================================================================

# ==========================================
# 1. 基础配置
# ==========================================
# [输入] Protenix 格式的 JSON 模板
PROTEIN_ID="APJ"

INPUT_FILE="../../example/output/Protein_msa/${PROTEIN_ID}-add-msa.json"
# [输入] Pattern 定义文件
PATTERN_JSON_FILE="../../example/input/design_pep_X_patterns.json"

# [输出] 统一输出目录 (JSON 和 pep_msa 都会生成在这里)
BASE_OUTPUT_DIR="../../example/output/round1/px_backbone_json"
# [输出] PDB 结果目录
BASE_PDB_OUTPUT_DIR="../../example/output/round1/backbone_pdb"
    
FILE_COUNT=1
GPU_IDS="1" # 多个 GPU 用空格分隔，例如 "0 1 2 3"

# ==========================================
# 2. 脚本路径 & 环境
# ==========================================
GEN_BACKBONE_SCRIPT="./src/gen_px_backbone_json.py"
BATCH_STRUCTURE_SHELL="./src/batch_px_structure_conda.sh"
CONVERT_PDB_SCRIPT="./src/get_px_pdb.py"

CONDA_ACTIVATE_SCRIPT="/path/to/miniconda3/bin/activate"
CONDA_ENV_NAME="protenix063"
BASE_ENV_NAME="pm_base"

# ==========================================
# 3. 解析 Pattern JSON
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
# 4. 准备工作目录
# ==========================================
mkdir -p "$BASE_OUTPUT_DIR"

# ==========================================
# Phase 1: 生成 Protenix Backbone JSON & Peptide MSA
# ==========================================
echo "------------------------------------------------"
echo "Phase 1: Generating Protenix Backbone JSONs & MSAs..."
echo "------------------------------------------------"

for ITEM in "${CONFIG_ARRAY[@]}"; do
    CURRENT_ID="${ITEM%|*}"      
    CURRENT_PATTERN="${ITEM#*|}" 

    echo ">>> Task: $CURRENT_ID | Pattern: $CURRENT_PATTERN"

    # 修改点：移除了 --msa-dir，Python 脚本内部会自动处理 pep_msa
    python3 "$GEN_BACKBONE_SCRIPT" \
        --input "$INPUT_FILE" \
        --output "$BASE_OUTPUT_DIR" \
        --identifier "${PROTEIN_ID}_${CURRENT_ID}" \
        --pattern "$CURRENT_PATTERN" \
        --count $FILE_COUNT

    if [ $? -ne 0 ]; then echo "Error generating JSON for $CURRENT_ID"; fi
done

# 注意：之前的 Phase 1.5 (gen_px_msa.py) 已被移除
# 因为现在 gen_px_backbone_json.py 会自动在 BASE_OUTPUT_DIR/pep_msa 下生成所需文件

# ==========================================
# Phase 2: 批量运行 Protenix
# ==========================================
PX_OUTPUT_DIR="${BASE_OUTPUT_DIR}_outputs"
mkdir -p "$PX_OUTPUT_DIR"

echo "------------------------------------------------"
echo "Phase 2: Running Protenix prediction..."
echo "------------------------------------------------"

# 确保脚本有执行权限
chmod +x "$BATCH_STRUCTURE_SHELL"

# 调用批量推理脚本
bash "$BATCH_STRUCTURE_SHELL" \
    "$BASE_OUTPUT_DIR" \
    "$PX_OUTPUT_DIR" \
    "$GPU_IDS" \
    "$CONDA_ACTIVATE_SCRIPT" \
    "$CONDA_ENV_NAME"

if [ $? -ne 0 ]; then echo "Error: Protenix prediction failed."; exit 1; fi

# ==========================================
# Phase 3: 转换 PDB
# ==========================================
echo "------------------------------------------------"
echo "Phase 3: Converting to PDB..."
echo "------------------------------------------------"

mkdir -p "$BASE_PDB_OUTPUT_DIR"

# 切换到 PyMOL 环境 (假设你的转换脚本需要 PyMOL 或特定环境)
source "$CONDA_ACTIVATE_SCRIPT" "$BASE_ENV_NAME"

python "$CONVERT_PDB_SCRIPT" \
    --input_dir "$PX_OUTPUT_DIR" \
    --output_dir "$BASE_PDB_OUTPUT_DIR"

conda deactivate

echo "################################################################"
echo "All tasks completed."
echo "JSON inputs: $BASE_OUTPUT_DIR"
echo "Peptide MSAs: $BASE_OUTPUT_DIR/pep_msa"
echo "Final PDBs: $BASE_PDB_OUTPUT_DIR"
echo "################################################################"
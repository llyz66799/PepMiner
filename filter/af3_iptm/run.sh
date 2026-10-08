#!/bin/bash
set -euo pipefail

# ==========================================
# 0. 环境配置
# ==========================================
source /path/to/miniconda3/bin/activate pm_base


# ==========================================
# 1. 路径与参数定义
# ==========================================

# 生成数量配置
TARGET_COUNT=10

CHAIN_ID="A"
THRESHOLD=0.5

# >>>>> 在这里定义 Masking 的核心参数 <<<<<
MASK_RATIO=0.50       # 掩盖比例 (30%)
AVG_LIMIT=90.0        # 整条链平均 B-factor 阈值 (超过则丢弃)
SUB_POOL_LIMIT=85.0   # 仅在 B-factor 小于此值的残基中进行选择

# --- 步骤 1 (筛选 PDB) 参数 ---
STEP1_INPUT_DIR="../../example/output/round1/backbone_pdb_mpnn_outputs_log_likehood_score_top${TARGET_COUNT}_json_cifs"
STEP1_OUTPUT_CSV="../../example/output//round1backbone_pdb_mpnn_outputs_log_likehood_score_top${TARGET_COUNT}_json_cifs_iptm_results_chain_{$CHAIN_ID}.csv"
FILTER_SCRIPT="./src/get_iptm_pdb.py"

INTERMEDIATE_PDB_DIR="../../example/output/round1/pdb_iptm_0.8"

# --- 步骤 2 (生成 Mask JSON) 参数 ---
mkdir -p ../../example/output/round2
MASK_SCRIPT="./src/pdb_to_json_mask.py"
FINAL_JSON_OUTPUT="../../example/output/round2/design_pep_X_patterns.json"

# ==========================================
# 2. 执行步骤 1: 筛选 PDB
# ==========================================
echo "--------------------------------------------------------"
echo "Step 1: Starting data extraction and PDB filtering..."
echo "Input: $STEP1_INPUT_DIR"
echo "--------------------------------------------------------"

mkdir -p "$INTERMEDIATE_PDB_DIR"

python "$FILTER_SCRIPT" \
    --input "$STEP1_INPUT_DIR" \
    --output "$STEP1_OUTPUT_CSV" \
    --chain "$CHAIN_ID" \
    --pdb_out_dir "$INTERMEDIATE_PDB_DIR" \
    --threshold "$THRESHOLD"

if [ $? -ne 0 ]; then
    echo "!! Step 1 failed. Exiting."
    exit 1
fi

echo ">> Step 1 finished. PDBs saved in: $INTERMEDIATE_PDB_DIR"

# ==========================================
# 3. 执行步骤 2: 生成 Mask JSON
# ==========================================
echo ""
echo "--------------------------------------------------------"
echo "Step 2: Generating Mask JSON..."
echo "Parameters: Ratio=$MASK_RATIO, AvgLimit=$AVG_LIMIT, SubPoolLimit=$SUB_POOL_LIMIT"
echo "--------------------------------------------------------"

if [ ! -f "$MASK_SCRIPT" ]; then
    echo "Error: Masking script not found at $MASK_SCRIPT"
    exit 1
fi

# 传递新参数给 Python
python "$MASK_SCRIPT" \
    --input_dir "$INTERMEDIATE_PDB_DIR" \
    --output_file "$FINAL_JSON_OUTPUT" \
    --mask_ratio "$MASK_RATIO" \
    --avg_limit "$AVG_LIMIT" \
    --sub_pool_limit "$SUB_POOL_LIMIT" \
    --chain "$CHAIN_ID"


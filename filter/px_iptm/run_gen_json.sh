#!/bin/bash

# ==============================================================================
# 📝 用户配置区域
# ==============================================================================
# --- 1. Environment ---
CONDA_PATH="/path/to/miniconda3/bin/activate"
BASE_ENV_NAME="pm_base"

source "$CONDA_PATH" "$BASE_ENV_NAME"

PYTHON_SCRIPT="./src/batch_align_update.py"

# 1. 文件夹路径
# 这里使用的是步骤 1 筛选出的 Protenix PDB 目录
PX_PDB_DIR="../../example/output/round1/pdb_iptm_px"
CRYSTAL_DIR="../../example/input/rfd3/input_pdbs"

# 2. JSON 文件路径
# 包含 RFdiffusion 配置的模板
INPUT_JSON="../../example/input/rfd3/rfd3_example.json"
# 包含 Pattern 信息的 JSON (由步骤 2 生成)
PATTERN_JSON="../../example/output/round2/design_pep_X_patterns.json"
# 输出路径 (用于下一轮迭代)
OUTPUT_JSON="../../example/output/round2/rfd3_example_round2.json"

# 3. 链 (Chain) 配置
# Protenix 结构中，Receptor (受体) 所在的链
PX_RECEPTOR_CHAIN="B"

# Protenix 结构中，Binder (肽) 所在的链
PX_BINDER_CHAIN="A"

# ==============================================================================
# 🚀 执行逻辑
# ==============================================================================

echo "=========================================================="
echo "   🧬 Batch Protenix Design Preparation (Pattern + Align) 🧬"
echo "=========================================================="

if [ ! -f "$PYTHON_SCRIPT" ]; then
    echo "❌ 错误: 找不到 Python 脚本: $PYTHON_SCRIPT"
    exit 1
fi

echo "正在执行处理..."
echo "  -> Pattern JSON: $PATTERN_JSON"
echo "  -> Protenix Binder Chain: $PX_BINDER_CHAIN"
echo "  -> Protenix Receptor Chain: $PX_RECEPTOR_CHAIN"

python "$PYTHON_SCRIPT" \
    --af3_dir "$PX_PDB_DIR" \
    --crystal_dir "$CRYSTAL_DIR" \
    --input_json "$INPUT_JSON" \
    --output_json "$OUTPUT_JSON" \
    --pattern_json "$PATTERN_JSON" \
    --af3_receptor_chain "$PX_RECEPTOR_CHAIN" \
    --af3_binder_chain "$PX_BINDER_CHAIN"

EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    echo "=========================================================="
    echo "✅ 处理成功！"
    echo "新配置文件已保存: $OUTPUT_JSON"
    echo "=========================================================="
else
    echo "❌ 脚本执行失败 (Exit Code: $EXIT_CODE)"
    exit 1
fi

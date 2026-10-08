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
AF3_DIR="../../example/output/round1/pdb_iptm_0.8"
CRYSTAL_DIR="../../example/input/rfd3/input_pdbs"

# 2. JSON 文件路径
# 包含 RFdiffusion 配置的模板
INPUT_JSON="../../example/input/rfd3/rfd3_example.json"
# 包含 Pattern 信息的 JSON (你提供的那个新文件)
PATTERN_JSON="../../example/output/round2/design_pep_X_patterns.json"
# 输出路径
OUTPUT_JSON="../../example/output/round2/rfd3_example_round2.json"

# 3. 链 (Chain) 配置
# AF3 结构中，Receptor (受体) 所在的链 (用于比对和全长固定)
AF3_RECEPTOR_CHAIN="B"

# AF3 结构中，Binder (肽) 所在的链 (用于解析 Pattern 中的固定位点)
# 如果 Pattern 是 "XXXL...", 其中的 "L" 将被映射为该链上的残基
AF3_BINDER_CHAIN="A"

# ==============================================================================
# 🚀 执行逻辑
# ==============================================================================

echo "=========================================================="
echo "   🧬 Batch AF3 Design Preparation (Pattern + Align) 🧬"
echo "=========================================================="

if [ ! -f "$PYTHON_SCRIPT" ]; then
    echo "❌ 错误: 找不到 Python 脚本: $PYTHON_SCRIPT"
    exit 1
fi

echo "正在执行处理..."
echo "  -> Pattern JSON: $PATTERN_JSON"
echo "  -> AF3 Binder Chain: $AF3_BINDER_CHAIN"
echo "  -> AF3 Receptor Chain: $AF3_RECEPTOR_CHAIN"

python "$PYTHON_SCRIPT" \
    --af3_dir "$AF3_DIR" \
    --crystal_dir "$CRYSTAL_DIR" \
    --input_json "$INPUT_JSON" \
    --output_json "$OUTPUT_JSON" \
    --pattern_json "$PATTERN_JSON" \
    --af3_receptor_chain "$AF3_RECEPTOR_CHAIN" \
    --af3_binder_chain "$AF3_BINDER_CHAIN"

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
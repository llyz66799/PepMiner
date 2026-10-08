#!/bin/bash


TASK_NAME="APJ"

# ================= 绝对路径配置区域 =================

# 1. 您的 Python 脚本存放的绝对路径
PYTHON_SCRIPT_PATH="./src/gen_protein_json.py"

# 2. 原始模板文件绝对路径
TEMPLATE_PATH="../../example/input/px/example.json"

# 3. 生成的新 JSON 文件绝对路径
NEW_JSON_PATH="../../example/output/Protein_msa/${TASK_NAME}.json"

# 4. Protenix 输出目录绝对路径
OUTPUT_DIR_PATH="../../example/output/Protein_msa"

CONDA_ACTIVATE_SCRIPT="/path/to/miniconda3/bin/activate"
CONDA_ENV_NAME="protenix063"

source $CONDA_ACTIVATE_SCRIPT $CONDA_ENV_NAME

# ==================================================

# 步骤 1: 调用 Python 修改 JSON
echo "正在生成 JSON 文件..."
python3 "$PYTHON_SCRIPT_PATH" \
    --template "$TEMPLATE_PATH" \
    --name "$TASK_NAME" \
    --output "$NEW_JSON_PATH"

# 检查 Python 是否报错
if [ $? -ne 0 ]; then
    echo "错误: Python 脚本执行失败，请检查路径是否正确。"
    exit 1
fi

# 步骤 2: 创建输出目录
if [ ! -d "$OUTPUT_DIR_PATH" ]; then
    mkdir -p "$OUTPUT_DIR_PATH"
fi

# 步骤 3: 运行 Protenix 命令
echo "正在运行 Protenix MSA..."
protenix msa \
    --input "$NEW_JSON_PATH" \
    --out_dir "$OUTPUT_DIR_PATH"

echo "任务完成。结果路径: $OUTPUT_DIR_PATH"
#!/bin/bash
# ==============================================================================
# Script 1: MSA Generation
# 功能: 仅生成 MSA 数据 (耗时较长，通常只需运行一次)
# ==============================================================================

# 1. 基础配置
INPUT_FILE="/path/to/af3_msa_template.json"
MSA_OUTPUT_DIR="/path/to/run/Protein_msa"
PROTEIN_ID="APJ"
GPU_DEVICE="2"           # GPU device ID to use (e.g., "0", "1", "0,1")

# 2. 脚本路径
GET_JSON_SCRIPT="./src/msa/get_protein_json.py"
EXTRACT_MSA_SCRIPT="./src/msa/extract_af3_msa.py"
BATCH_MSA_SHELL="./src/msa/batch_af3_msa.sh"
AF3_RUN_SCRIPT="../../tools/af3/run_alphafold.py" 

# 3. 环境配置
AF3_MODEL_DIR="/path/to/af3/Parameters"
AF3_DB_DIR="/path/to/af3/databases"
CONDA_ACTIVATE_SCRIPT="/path/to/miniconda3/bin/activate"
CONDA_ENV_NAME="pm_af3"

echo "------------------------------------------------"
echo "Step 1: Preparing Protein JSON..."
echo "------------------------------------------------"

python3 "$GET_JSON_SCRIPT" \
    --input "$INPUT_FILE" \
    --name "$PROTEIN_ID" \
    --output "$MSA_OUTPUT_DIR"

if [ $? -ne 0 ]; then echo "Error: Failed to get protein JSON"; exit 1; fi

echo "------------------------------------------------"
echo "Step 2: Running MSA Generation..."
echo "------------------------------------------------"

# MSA 最终存储位置 (会自动在 output 下创建 msas 目录)
MSA_FINAL_SAVE_DIR="$MSA_OUTPUT_DIR/msas"

chmod +x "$BATCH_MSA_SHELL"
bash "$BATCH_MSA_SHELL" \
    "$MSA_OUTPUT_DIR" \
    "$PROTEIN_ID" \
    "$MSA_FINAL_SAVE_DIR" \
    "$AF3_RUN_SCRIPT" \
    "$EXTRACT_MSA_SCRIPT" \
    "$AF3_MODEL_DIR" \
    "$AF3_DB_DIR" \
    "$CONDA_ACTIVATE_SCRIPT" \
    "$CONDA_ENV_NAME" \
    "$GPU_DEVICE"

if [ $? -ne 0 ]; then 
    echo "Error: MSA generation failed."
    exit 1
fi

echo "################################################################"
echo "MSA Generation Completed Successfully."
echo "MSA Directory: $MSA_FINAL_SAVE_DIR"
echo "################################################################"
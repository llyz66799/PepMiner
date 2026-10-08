#!/bin/bash

# ================= 环境变量设置 =================
# 如果需要 conda 环境，取消下面注释
# source ~/miniconda3/etc/profile.d/conda.sh
# conda activate esm_env

# ================= 配置区域 =================
source /path/to/miniconda3/bin/activate pm_inverse


# 1. 核心路径
# PDB_ROOT: 存放 PDB 文件的根目录 (json_pdb)
PDB_ROOT="../../example/output/round1/backbone_pdb"

# FASTA_ROOT: 存放 MPNN 生成的序列文件夹的根目录 (mpnn_outputs)
FASTA_ROOT="../../example/output/round1/backbone_pdb_mpnn_outputs"

# OUT_DIR: 结果输出目录 (脚本会自动创建子文件夹 log_likehood_score 等)
OUT_DIR="../../example/output/round1/backbone_pdb_mpnn_outputs_log_likehood_score"

# ESM_DIR: ESM 代码库 examples/inverse_folding 的路径
ESM_DIR="../../tools/esm_if/examples/inverse_folding"

# PYTHON_SCRIPT: 上面那个 Python 脚本的路径
PYTHON_SCRIPT="./src/run_esm_scoring.py"

# 2. 运行参数
CHAIN="A"

# 3. 资源设置
# 可用 GPU 列表 (例如 "1" 或 "0,1,2")
GPUS="1"
# 每个 GPU 并发任务数 (ESM 模型较大，建议显存如果不大的话设小一点，例如 2 或 4)
TASKS_PER_GPU=2

# ==========================================

echo "---------------------------------------"
echo "开始执行 ESM-IF 批量评分任务"
echo "时间: $(date)"
echo "PDB 路径: $PDB_ROOT"
echo "Fasta 路径: $FASTA_ROOT"
echo "输出路径: $OUT_DIR"
echo "ESM 路径: $ESM_DIR"
echo "使用 GPU: $GPUS (每卡并行: $TASKS_PER_GPU)"
echo "---------------------------------------"

# 创建输出目录
mkdir -p "$OUT_DIR"

# 运行 Python 脚本
python "$PYTHON_SCRIPT" \
    --pdb_root "$PDB_ROOT" \
    --fasta_root "$FASTA_ROOT" \
    --esm_dir "$ESM_DIR" \
    --out_dir "$OUT_DIR" \
    --chain "$CHAIN" \
    --gpus "$GPUS" \
    --tasks_per_gpu "$TASKS_PER_GPU"

# 检查结果
if [ $? -eq 0 ]; then
    echo "---------------------------------------"
    echo "ESM 评分任务全部完成!"
else
    echo "---------------------------------------"
    echo "任务执行出错，请检查上方日志。"
fi
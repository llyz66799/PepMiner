#!/bin/bash

# ==========================================
# PepMiner Installer (design + screening)
# based on README.md
#
# Sections 1-6: design pipeline environments & third-party tools
# Sections 7-8: downstream screening environments (Rosetta + EHIGN-PLA)
#
# Optional flags reuse an existing AlphaFold3 / RFdiffusion installation and
# skip the corresponding large downloads; run `bash setup.sh --help`.
# ==========================================

set -e  # Exit immediately if a command exits with a non-zero status.

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# ==========================================
# Optional external data paths
# Reuse an existing AlphaFold3 / RFdiffusion installation instead of
# re-downloading large files. Given paths are linked (not copied) into tools/.
# ==========================================
AF3_DB_DIR=""
AF3_PARAMS_DIR=""
RFD3_CKPT_PATH=""

usage() {
    cat <<'EOF'
Usage: bash setup.sh [options]

All options are optional; without them everything is downloaded fresh.

  --af3-db DIR        existing AlphaFold3 databases directory (large: several
                      hundred GB when built from scratch); linked into
                      tools/af3/databases and skips the database download
  --af3-params DIR    existing AlphaFold3 model parameters directory; linked
                      into tools/af3/Parameters
  --rfd3-ckpt PATH    existing RFdiffusion checkpoint (the rfd3_latest.ckpt
                      file itself, or a directory containing it); linked into
                      tools/rfd3/checkpoint/ and skips the foundry download
  -h, --help          show this help and exit
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --af3-db)     [ $# -ge 2 ] || { echo "Missing value for $1"; usage; exit 1; }; AF3_DB_DIR="$2"; shift 2 ;;
        --af3-params) [ $# -ge 2 ] || { echo "Missing value for $1"; usage; exit 1; }; AF3_PARAMS_DIR="$2"; shift 2 ;;
        --rfd3-ckpt)  [ $# -ge 2 ] || { echo "Missing value for $1"; usage; exit 1; }; RFD3_CKPT_PATH="$2"; shift 2 ;;
        -h|--help)    usage; exit 0 ;;
        *) echo -e "${RED}Unknown option: $1${NC}"; usage; exit 1 ;;
    esac
done

if [ -n "$AF3_DB_DIR" ] && [ ! -d "$AF3_DB_DIR" ]; then
    echo -e "${RED}ERROR: --af3-db is not a directory: $AF3_DB_DIR${NC}"; exit 1
fi
if [ -n "$AF3_PARAMS_DIR" ] && [ ! -d "$AF3_PARAMS_DIR" ]; then
    echo -e "${RED}ERROR: --af3-params is not a directory: $AF3_PARAMS_DIR${NC}"; exit 1
fi
if [ -n "$RFD3_CKPT_PATH" ] && [ ! -e "$RFD3_CKPT_PATH" ]; then
    echo -e "${RED}ERROR: --rfd3-ckpt does not exist: $RFD3_CKPT_PATH${NC}"; exit 1
fi

echo -e "${BLUE}>>> Starting PepMiner installation (design + screening)...${NC}"

# Check for Conda
if ! command -v conda &> /dev/null; then
    echo -e "${RED}Conda could not be found. Please install Anaconda or Miniconda first.${NC}"
    exit 1
fi

# Initialize Conda for shell interaction
eval "$(conda shell.bash hook)"

CONDA_BASE="$(conda info --base)"

# Create tools directory if not exists
mkdir -p ./tools

# Function to check and create conda env (broken leftover envs are recreated)
create_env() {
    ENV_NAME=$1
    PYTHON_VER=$2
    ENV_DIR="${CONDA_BASE}/envs/${ENV_NAME}"
    if conda info --envs | grep -qw "$ENV_NAME"; then
        if [ -x "${ENV_DIR}/bin/python" ]; then
            echo -e "${BLUE}Environment $ENV_NAME already exists. Skipping creation.${NC}"
            return 0
        fi
        echo -e "${RED}Environment $ENV_NAME exists but has no python (broken/partially removed).${NC}"
        echo -e "${GREEN}Removing leftovers and recreating: $ENV_NAME${NC}"
        conda env remove -n "$ENV_NAME" --all -y || true
        rm -rf "$ENV_DIR"
    fi
    echo -e "${GREEN}Creating environment: $ENV_NAME (Python $PYTHON_VER)${NC}"
    conda create -n "$ENV_NAME" python="$PYTHON_VER" -y
}

# ==========================================
# 1. AlphaFold3 Installation
# ==========================================
echo -e "${BLUE}>>> [1/8] Installing AlphaFold3...${NC}"

# Git clone (pinned to the exact revision used in this work:
# AlphaFold3 v3.0.4+15, commit 97d20234c6eb89e8d05376e9eecc9321e60a559b)
if [ ! -d "./tools/af3" ]; then
    git clone https://github.com/google-deepmind/alphafold3 ./tools/af3
    git -C ./tools/af3 checkout 97d20234c6eb89e8d05376e9eecc9321e60a559b
else
    echo "AlphaFold3 repo already cloned."
    echo "  Note: this work uses commit 97d20234c (v3.0.4+15) - check 'git -C ./tools/af3 rev-parse HEAD'."
fi

# Required template behavior: drop_missing_sequence=False (the pinned revision
# already ships this; older checkouts may need the patch, so handle both).
AF3_FILE="./tools/af3/src/alphafold3/model/pipeline/pipeline.py"
if [ -f "$AF3_FILE" ]; then
    if grep -q "drop_missing_sequence=True" "$AF3_FILE"; then
        echo "Patching $AF3_FILE: drop_missing_sequence=True -> False"
        sed -i 's/drop_missing_sequence=True/drop_missing_sequence=False/g' "$AF3_FILE"
    fi
    if ! grep -q "drop_missing_sequence=False" "$AF3_FILE"; then
        echo -e "${RED}ERROR: $AF3_FILE does not contain 'drop_missing_sequence=False'.${NC}"
        exit 1
    fi
    echo "Verified: drop_missing_sequence=False"
else
    echo -e "${RED}Warning: AlphaFold3 pipeline.py not found at expected path!${NC}"
fi

# Optional: reuse existing AlphaFold3 data (links only, nothing is copied)
if [ -n "$AF3_PARAMS_DIR" ]; then
    if [ -e "./tools/af3/Parameters" ] || [ -L "./tools/af3/Parameters" ]; then
        echo "tools/af3/Parameters already present - leaving as-is."
    else
        ln -s "$(realpath "$AF3_PARAMS_DIR")" ./tools/af3/Parameters
        echo -e "${GREEN}Linked existing model parameters: $AF3_PARAMS_DIR -> tools/af3/Parameters${NC}"
    fi
fi
if [ -n "$AF3_DB_DIR" ]; then
    if [ -e "./tools/af3/databases" ] || [ -L "./tools/af3/databases" ]; then
        echo "tools/af3/databases already present - leaving as-is."
    else
        ln -s "$(realpath "$AF3_DB_DIR")" ./tools/af3/databases
        echo -e "${GREEN}Linked existing databases: $AF3_DB_DIR -> tools/af3/databases${NC}"
    fi
fi

# Setup Environment
create_env "pm_af3" "3.12"

echo "Installing AF3 dependencies..."
conda activate pm_af3
conda install -c bioconda hmmer -y
conda install -c conda-forge parallel -y
python -m pip install pandas uv
# Installing CUDA compiler (Optional as per readme, but included)
conda install -c nvidia cuda-nvcc -y

cd ./tools/af3
# Installing the package itself
uv pip install -e .

# Build intermediate data (CCD pickles) required at import time
build_data

# Sequence databases (~600 GB, ~45 min). Skipped when an existing copy was
# supplied via --af3-db.
if [ -n "$AF3_DB_DIR" ]; then
    echo -e "${GREEN}Using existing databases (--af3-db; download skipped).${NC}"
else
    echo -e "${BLUE}Fetching AlphaFold3 databases into tools/af3/databases (~600 GB, ~45 min)...${NC}"
    echo -e "${BLUE}(re-run with --af3-db <dir> on another machine to reuse this copy)${NC}"
    bash ./fetch_databases.sh "$PWD/databases"
fi
cd ../.. # Return to root
conda deactivate

# ==========================================
# 2. Protenix Installation
# ==========================================
echo -e "${BLUE}>>> [2/8] Installing Protenix...${NC}"
create_env "pm_px" "3.12"

conda activate pm_px
conda install -c conda-forge parallel -y
python -m pip install protenix==0.7.3
conda deactivate

# ==========================================
# 3. RFdiffusion Installation
# ==========================================
echo -e "${BLUE}>>> [3/8] Installing RFdiffusion...${NC}"
create_env "pm_rfd3" "3.12"

conda activate pm_rfd3
python -m pip install "rc-foundry[rfd3]"

# Ensure checkpoint dir exists
mkdir -p ./tools/rfd3/checkpoint/

if [ -n "$RFD3_CKPT_PATH" ]; then
    # Accept either the checkpoint file itself or a directory containing it
    if [ -d "$RFD3_CKPT_PATH" ]; then
        RFD3_CKPT_SRC="$RFD3_CKPT_PATH/rfd3_latest.ckpt"
    else
        RFD3_CKPT_SRC="$RFD3_CKPT_PATH"
    fi
    if [ ! -e "$RFD3_CKPT_SRC" ]; then
        echo -e "${RED}ERROR: rfd3_latest.ckpt not found under: $RFD3_CKPT_PATH${NC}"
        exit 1
    fi
    if [ -e "./tools/rfd3/checkpoint/rfd3_latest.ckpt" ] || [ -L "./tools/rfd3/checkpoint/rfd3_latest.ckpt" ]; then
        echo "tools/rfd3/checkpoint/rfd3_latest.ckpt already present - leaving as-is."
    else
        ln -s "$(realpath "$RFD3_CKPT_SRC")" ./tools/rfd3/checkpoint/rfd3_latest.ckpt
        echo -e "${GREEN}Linked existing RFdiffusion checkpoint (foundry download skipped).${NC}"
    fi
else
    echo "Installing RFdiffusion via foundry..."
    # Foundry might require interactivity or network, ensure connection is good
    foundry install rfd3 --checkpoint-dir ./tools/rfd3/checkpoint/
fi
conda deactivate

# ==========================================
# 4. ProteinMPNN Installation
# ==========================================

echo -e "${BLUE}>>> [4/8] Installing ProteinMPNN Environment...${NC}"

# Git clone
if [ ! -d "./tools/mpnn" ]; then
    git clone https://github.com/dauparas/ProteinMPNN ./tools/mpnn
else
    echo "ProteinMPNN repo already cloned."
fi

create_env "pm_mlfold" "3.8"

conda activate pm_mlfold
# Note: pytorch-cuda=11.7 might be hard to find in default channels depending on your OS/Arch.
# Adding -c nvidia to ensure availability.
conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 pytorch-cuda=11.7 -c pytorch -c nvidia -y
conda deactivate

# ==========================================
# 5. ESM-IF Installation
# ==========================================
echo -e "${BLUE}>>> [5/8] Installing ESM-IF...${NC}"

# Git clone
if [ ! -d "./tools/esm_if" ]; then
    git clone https://github.com/facebookresearch/esm ./tools/esm_if
else
    echo "ESM-IF repo already cloned."
fi

create_env "pm_inverse" "3.9"

conda activate pm_inverse
conda install pytorch==1.13.0 torchvision==0.14.0 torchaudio==0.13.0 pytorch-cuda=11.7 -c pytorch -c nvidia -y
conda install pyg -c pyg -c conda-forge -y
conda remove -n pm_inverse numpy numpy-base --force-remove -y 2>/dev/null || true
python -m pip install "biotite==0.38.0"
python -m pip install "numpy==1.24"
python -m pip install pandas
python -m pip install git+https://github.com/facebookresearch/esm.git
conda deactivate

# ==========================================
# 6. Base Environment Setup
# ==========================================
echo -e "${BLUE}>>> [6/8] Setting up Base Environment...${NC}"
create_env "pm_base" "3.11"

conda activate pm_base
python -m pip install pandas tqdm pyyaml biopython
# GNU parallel is required by the RFdiffusion launcher
# (backbone_design/rfd3/src/run_rfd3.sh). It must be in pm_base because the
# pipeline process runs there and invokes `parallel` before activating pm_rfd3.
conda install -c conda-forge parallel -y
conda install -c conda-forge pymol-open-source -y
conda deactivate

# ==========================================
# 7. Screening: EHIGN-PLA affinity environment
# ==========================================
# The downstream screening stage (screening/) predicts binding affinity with
# the EHIGN-PLA graph network (MIT, Weihe Zhong 2023). Its code and trained
# weights are already bundled in ./screening/tools/EHIGN_PLA - only the conda
# environment needs installing.

echo -e "${BLUE}>>> [7/8] Installing EHIGN screening environment...${NC}"
create_env "pm_ehign" "3.9.16"

conda activate pm_ehign
conda install pytorch=1.12.1 torchvision=0.13.1 torchaudio=0.12.1 cudatoolkit=11.6 \
    -c pytorch -c conda-forge -y
python -m pip install torch-scatter==2.1.0 torch-sparse==0.6.16 torch-cluster==1.6.0 torch-spline-conv==1.2.1 \
    -f https://data.pyg.org/whl/torch-1.12.1+cu116.html
conda install -c dglteam dgl-cuda11.3=0.9.1 -y
conda install -c conda-forge rdkit=2022.09.1 pandas=2.2.2 numpy=1.23.5 scipy=1.10.1 \
    scikit-learn=1.5.0 networkx=3.0 tqdm=4.64.1 pymol-open-source=2.5.0 openbabel=3.1.1 biopython=1.81 -y
conda deactivate

# ==========================================
# 8. Screening extras in pm_base (Rosetta + clustering)
# ==========================================
# In the integrated screening stage, pm_base doubles as the "rosetta", "pymol"
# and "base" environment. PyRosetta is free for non-commercial use; commercial
# use requires a license (see https://www.pyrosetta.org).

echo -e "${BLUE}>>> [8/8] Installing screening extras into pm_base...${NC}"
conda activate pm_base
python -m pip install matplotlib seaborn scikit-learn umap-learn
python -m pip install pyrosetta --find-links https://west.rosettacommons.org/pyrosetta/quarterly/release
conda deactivate

# ==========================================
# Summary
# ==========================================
echo -e "${GREEN}==============================================${NC}"
echo -e "${GREEN}Installation Pipeline Completed Successfully!${NC}"
echo -e "${GREEN}==============================================${NC}"
echo -e "Environments created:"
echo -e "  - pm_af3      (AlphaFold3)"
echo -e "  - pm_px       (Protenix)"
echo -e "  - pm_rfd3     (RFdiffusion)"
echo -e "  - pm_mlfold   (ProteinMPNN)"
echo -e "  - pm_inverse  (ESM-IF)"
echo -e "  - pm_base     (Orchestration; doubles as screening rosetta/pymol/base)"
echo -e "  - pm_ehign   (EHIGN-PLA screening affinity model)"
echo ""
echo -e "${RED}Important notes:${NC}"
echo -e "  1. The first EHIGN inference may spend several minutes compiling CUDA"
echo -e "     kernels for your GPU (one-off; cached in ~/.nv/ComputeCache)."
echo -e "  2. PyRosetta is free for non-commercial use only."
echo -e "  3. AlphaFold3 model parameters/databases and RFdiffusion weights must be"
echo -e "     obtained/checked separately (see README.md, section Installation)."
if [ -n "$AF3_DB_DIR" ] || [ -n "$AF3_PARAMS_DIR" ] || [ -n "$RFD3_CKPT_PATH" ]; then
    echo ""
    echo -e "  4. Linked existing data - use the same paths in your pipeline config:"
    if [ -n "$AF3_DB_DIR" ]; then
        echo -e "     tools.af3_db_dir    : $AF3_DB_DIR"
    fi
    if [ -n "$AF3_PARAMS_DIR" ]; then
        echo -e "     tools.af3_model_dir : $AF3_PARAMS_DIR"
    fi
    if [ -n "$RFD3_CKPT_PATH" ]; then
        if [ -d "$RFD3_CKPT_PATH" ]; then
            echo -e "     tools.rfd3_ckpt     : $RFD3_CKPT_PATH/rfd3_latest.ckpt"
        else
            echo -e "     tools.rfd3_ckpt     : $RFD3_CKPT_PATH"
        fi
    fi
fi
#!/bin/bash

# 1. Receive command line arguments
# $1 represents the first parameter, $2 the second, and so on.
data_dir=$1
csv_path=$2
result_path=$3

# 2. Check if parameters are complete
if [ -z "$data_dir" ] || [ -z "$csv_path" ] || [ -z "$result_path" ]; then
    echo "Error: Missing parameters!"
    echo "Usage: bash run_ehign.sh <data_dir> <csv_path> <result_path>"
    exit 1
fi

# 3. Enter working directory
cd ./tools/EHIGN_PLA || { echo "Directory ./EHIGN_PLA not found"; exit 1; }

echo "Processing Data Dir: $data_dir"
echo "CSV Path: $csv_path"
echo "Results will be saved to: $result_path"

# 4. Execute Python scripts
python preprocess_complex.py \
    --data_dir "$data_dir" \
    --csv_path "$csv_path"

python graph_constructor.py \
    --data_dir "$data_dir" \
    --csv_path "$csv_path"

python get_dgl_data.py \
    --input_csv "$csv_path" \
    --base_dir "$data_dir"

python ehign_predict.py \
    --data_dir "$data_dir" \
    --input_csv "$csv_path" \
    --model_path "./model/finetune_v2.pt" \
    --output_csv "$result_path"

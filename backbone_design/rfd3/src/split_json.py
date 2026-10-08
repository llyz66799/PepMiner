import json
import os
import math
import argparse

def split_json_workload(input_path, output_dir, gpu_ids):
    print(f"[Splitter] Reading input: {input_path}")
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    with open(input_path, 'r') as f:
        data = json.load(f)

    # Validate input format
    if not isinstance(data, dict):
        raise ValueError("Error: Input JSON must be a dictionary { 'task_name': {params}, ... }")

    all_keys = list(data.keys())
    total_tasks = len(all_keys)
    num_gpus = len(gpu_ids)

    print(f"[Splitter] Total tasks found: {total_tasks}")
    print(f"[Splitter] Distributing to {num_gpus} GPUs: {gpu_ids}")

    if total_tasks == 0:
        print("[Splitter] Warning: Input JSON is empty.")
        return

    os.makedirs(output_dir, exist_ok=True)

    # Calculate tasks per GPU
    chunk_size = math.ceil(total_tasks / num_gpus)

    # Split and save
    for i, gpu_id in enumerate(gpu_ids):
        start_idx = i * chunk_size
        end_idx = min((i + 1) * chunk_size, total_tasks)
        
        if start_idx >= total_tasks:
            subset_data = {}
        else:
            subset_keys = all_keys[start_idx:end_idx]
            subset_data = {k: data[k] for k in subset_keys}
        
        out_filename = f"input_gpu_{gpu_id}.json"
        out_path = os.path.join(output_dir, out_filename)
        
        with open(out_path, 'w') as f:
            json.dump(subset_data, f, indent=2)
            
        print(f"  > GPU {gpu_id}: Assigned {len(subset_data)} tasks.")
        if len(subset_data) > 0:
            first_task = list(subset_data.keys())[0]
            print(f"    Sample task: {first_task[:50]}...") 
        print(f"    Saved to: {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--gpu_ids", nargs='+', required=True)
    args = parser.parse_args()
    
    split_json_workload(args.input, args.out_dir, args.gpu_ids)
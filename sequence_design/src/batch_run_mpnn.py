import os
import subprocess
import multiprocessing
import sys
import argparse
import time
import json
import glob

_HERE = os.path.dirname(os.path.abspath(__file__))
for _ in range(8):
    if os.path.isdir(os.path.join(_HERE, "core")):
        if _HERE not in sys.path:
            sys.path.insert(0, _HERE)
        break
    _parent = os.path.dirname(_HERE)
    if _parent == _HERE:
        break
    _HERE = _parent

from core import manifest as mf  # noqa: E402

# Global variables (initialized in worker processes)
global_gpu_queue = None
global_config = None
global_design_map = None 

def init_worker(queue, config, design_map):
    """
    Worker initializer.
    """
    global global_gpu_queue
    global global_config
    global global_design_map
    
    global_gpu_queue = queue
    global_config = config
    global_design_map = design_map

def check_is_completed(folder_path, output_root_dir):
    """
    Checks if the design for the folder is completed.
    Criteria: Number of output FASTA files >= number of input PDB files.
    """
    folder_name = os.path.basename(folder_path)
    output_dir = os.path.join(output_root_dir, folder_name)
    
    if not os.path.exists(output_dir):
        return False
        
    pdb_files = glob.glob(os.path.join(folder_path, "*.pdb"))
    if not pdb_files: 
        return True 
    
    fa_files = glob.glob(os.path.join(output_dir, "**", "*.fa"), recursive=True)
    valid_fa = [f for f in fa_files if os.path.getsize(f) > 0]
    
    return len(valid_fa) >= len(pdb_files)

def _count_files(root, ext):
    """Non-empty files with the given extension under ``root`` (recursive)."""
    count = 0
    if not os.path.isdir(root):
        return count
    for walk_root, _dirs, files in os.walk(root):
        for name in files:
            if name.endswith(ext):
                try:
                    if os.path.getsize(os.path.join(walk_root, name)) > 0:
                        count += 1
                except OSError:
                    continue
    return count


def write_mpnn_manifest(input_dir, output_dir, design_map, round_no=None):
    """Per-folder completion manifest used by the pipeline resume check.

    ``designable`` mirrors design_map semantics: folders whose positions are
    empty are intentionally skipped by MPNN, so their expected .fa count is 0.
    """
    folders = {}
    for folder in sorted(design_map.keys()):
        in_path = os.path.join(input_dir, folder)
        out_path = os.path.join(output_dir, folder)
        folders[folder] = {
            "n_pdb": len(glob.glob(os.path.join(in_path, "*.pdb"))),
            "n_fa": _count_files(out_path, ".fa"),
            "designable": bool(str(design_map.get(folder, "")).strip()),
        }
    payload = {
        "format": "pepminer/mpnn-manifest-v1",
        "round": round_no,
        "input_dir": os.path.abspath(input_dir),
        "output_dir": os.path.abspath(output_dir),
        "folders": folders,
    }
    path = os.path.join(os.path.dirname(os.path.abspath(output_dir)), "mpnn_manifest.json")
    mf.write_json_atomic(path, payload)
    return path


def run_pipeline_for_folder(folder_path):
    """
    Executes the ProteinMPNN pipeline for a single target folder.
    """
    gpu_id = global_gpu_queue.get()
    
    try:
        cfg = global_config
        folder_name = os.path.basename(folder_path) # e.g., "0", "1"
        
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        # --- 1. Get design positions from JSON ---
        if folder_name not in global_design_map:
            return f"[SKIP] {folder_name}: Not in design_map.json"
        
        design_positions = global_design_map[folder_name]
        
        if not design_positions.strip():
             return f"[SKIP] {folder_name}: No design positions (fixed/clean)"

        # --- 2. Prepare output directories ---
        current_output_dir = os.path.join(cfg['output_dir'], folder_name)
        os.makedirs(current_output_dir, exist_ok=True)

        path_parsed = os.path.join(current_output_dir, "parsed_pdbs.jsonl")
        path_assigned = os.path.join(current_output_dir, "assigned_pdbs.jsonl")
        path_fixed = os.path.join(current_output_dir, "fixed_pdbs.jsonl")

        mpnn_base = cfg['mpnn_base']
        s_parse = os.path.join(mpnn_base, "helper_scripts/parse_multiple_chains.py")
        s_assign = os.path.join(mpnn_base, "helper_scripts/assign_fixed_chains.py")
        s_fixed = os.path.join(mpnn_base, "helper_scripts/make_fixed_positions_dict.py")
        s_run = os.path.join(mpnn_base, "protein_mpnn_run.py")

        # Step A: Parse PDB
        subprocess.run(["python", s_parse, 
                        f"--input_path={folder_path}", 
                        f"--output_path={path_parsed}"], 
                        check=True, env=env, capture_output=True)

        # Step B: Assign Chains
        subprocess.run(["python", s_assign, 
                        f"--input_path={path_parsed}", 
                        f"--output_path={path_assigned}", 
                        "--chain_list", cfg['chain']], 
                        check=True, env=env, capture_output=True)

        # Step C: Define Fixed Positions
        subprocess.run(["python", s_fixed, 
                        f"--input_path={path_parsed}", 
                        f"--output_path={path_fixed}", 
                        "--chain_list", cfg['chain'],
                        "--position_list", design_positions, 
                        "--specify_non_fixed"], 
                        check=True, env=env, capture_output=True)

        # Step D: Run ProteinMPNN
        subprocess.run(["python", s_run,
                        "--jsonl_path", path_parsed,
                        "--chain_id_jsonl", path_assigned,
                        "--fixed_positions_jsonl", path_fixed,
                        "--out_folder", current_output_dir,
                        "--num_seq_per_target", str(cfg['num_seqs']),
                        "--sampling_temp", str(cfg['temp']),
                        "--seed", "42",
                        "--batch_size", str(cfg['batch_size'])], 
                        check=True, env=env, capture_output=True)
        
        return f"[DONE] {folder_name} (GPU {gpu_id})"

    except subprocess.CalledProcessError as e:
        err_msg = e.stderr.decode('utf-8') if e.stderr else "No stderr"
        return f"[FAIL] {folder_name} Script Error: {err_msg[:200]}..."
    except Exception as e:
        return f"[FAIL] {folder_name} Unknown Error: {e}"
    finally:
        if global_gpu_queue is not None:
            global_gpu_queue.put(gpu_id)

def main():
    parser = argparse.ArgumentParser(description="Parallel MPNN (Reading design_map.json + Incremental)")
    parser.add_argument("--input_dir", required=True, help="Root directory containing numbered PDB folders")
    parser.add_argument("--output_dir", required=True, help="Output root directory")
    parser.add_argument("--mpnn_base", required=True, help="ProteinMPNN git path")
    
    parser.add_argument("--chain", default="A", help="Chain to design")
    parser.add_argument("--num_seqs", type=int, default=2)
    parser.add_argument("--temp", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=2)
    
    parser.add_argument("--gpus", type=str, default="0", help="e.g. '0,1,2'")
    parser.add_argument("--tasks_per_gpu", type=int, default=4)
    parser.add_argument("--round", type=int, default=None)

    args = parser.parse_args()
    multiprocessing.set_start_method('spawn', force=True)

    # --- Load Design Map ---
    map_path = os.path.join(args.input_dir, "design_map.json")
    if not os.path.exists(map_path):
        print(f"Error: design_map.json not found in {args.input_dir}")
        sys.exit(1)
    
    print(f"Loading design map from {map_path}...")
    with open(map_path, 'r') as f:
        design_map = json.load(f)
    print(f"Loaded {len(design_map)} design groups.")

    # --- Identify Valid Tasks & Filter Completed Ones ---
    tasks = []
    skipped_count = 0
    
    for d in os.listdir(args.input_dir):
        full_path = os.path.join(args.input_dir, d)
        if os.path.isdir(full_path) and d in design_map:
            if check_is_completed(full_path, args.output_dir):
                skipped_count += 1
            else:
                tasks.append(full_path)
    
    print(f"Total folders: {len(design_map)}")
    print(f"Skipped (Already Completed): {skipped_count}")
    print(f"Tasks to Process: {len(tasks)}")

    manifest_path = write_mpnn_manifest(args.input_dir, args.output_dir, design_map,
                                        round_no=args.round)
    print(f"MPNN manifest written: {manifest_path}")

    if not tasks:
        print("All tasks completed. Exiting.")
        sys.exit(0)

    # Setup Config & GPUs
    gpu_list = [int(x) for x in args.gpus.split(',')]
    config = {
        'input_dir': args.input_dir,
        'output_dir': args.output_dir,
        'mpnn_base': args.mpnn_base,
        'chain': args.chain,
        'num_seqs': args.num_seqs,
        'temp': args.temp,
        'batch_size': args.batch_size
    }

    manager = multiprocessing.Manager()
    gpu_queue = manager.Queue()
    for gpu_id in gpu_list:
        for _ in range(args.tasks_per_gpu):
            gpu_queue.put(gpu_id)

    print(f"Starting {len(tasks)} tasks on {len(gpu_list)} GPUs...")
    
    with multiprocessing.Pool(
        processes=len(gpu_list) * args.tasks_per_gpu,
        initializer=init_worker,
        initargs=(gpu_queue, config, design_map)
    ) as pool:
        for i, res in enumerate(pool.imap_unordered(run_pipeline_for_folder, tasks)):
            print(f"[{i+1}/{len(tasks)}] {res}")

    write_mpnn_manifest(args.input_dir, args.output_dir, design_map, round_no=args.round)
    print("MPNN manifest refreshed.")

if __name__ == "__main__":
    main()

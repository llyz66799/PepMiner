import os
import subprocess
import sys
import pandas as pd
from pathlib import Path
import multiprocessing
import time
import argparse

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs): return iterable
    tqdm.write = print

# Global variables for workers
global_gpu_queue = None
global_config = None

def init_worker(queue, config):
    """Initializes worker processes."""
    global global_gpu_queue
    global global_config
    global_gpu_queue = queue
    global_config = config

def parse_fasta_sequences(fasta_path):
    """Parses FASTA files and returns a list of (id, sequence)."""
    sequences_data = [] 
    current_header = None
    current_seq = []
    try:
        with open(fasta_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                if line.startswith(">"):
                    if current_header:
                        seq_str = "".join(current_seq)
                        clean_id = current_header.lstrip('>').split(',')[0].strip()
                        sequences_data.append((clean_id, seq_str))
                    current_header = line
                    current_seq = []
                else:
                    current_seq.append(line)
            if current_header:
                seq_str = "".join(current_seq)
                clean_id = current_header.lstrip('>').split(',')[0].strip()
                sequences_data.append((clean_id, seq_str))
    except Exception:
        return []
    return sequences_data

def parse_esm_csv_robust(csv_path):
    """Parses ESM-produced CSV, handling potentially incomplete lines."""
    scores = []
    try:
        with open(csv_path, 'r') as f:
            lines = f.readlines()
        start_idx = 0
        if lines and "log_likelihood" in lines[0]:
            start_idx = 1
        for line in lines[start_idx:]:
            line = line.strip()
            if not line: continue
            parts = line.split(',')
            if len(parts) < 2:
                scores.append(None)
                continue
            try:
                score_str = parts[-1].strip()
                scores.append(float(score_str))
            except ValueError:
                scores.append(None)
    except Exception:
        return None
    return scores

def process_and_merge_results(fasta_path, raw_csv_path, final_csv_path, filename_stem):
    """Merges sequences and scores into a final CSV."""
    seq_data = parse_fasta_sequences(fasta_path)
    if not seq_data: return False
    
    scores = parse_esm_csv_robust(raw_csv_path)
    if scores is None: return False

    if len(seq_data) != len(scores):
        min_len = min(len(seq_data), len(scores))
        seq_data = seq_data[:min_len]
        scores = scores[:min_len]

    new_data = []
    for i, ((_parsed_id, seq), score) in enumerate(zip(seq_data, scores)):
        # Unified id grammar: every row is "<pdb_stem>_sample_<i>".
        # Row 0 is the native/input sequence (MPNN's first FASTA record); it is
        # named like any other row so downstream id -> pdb_stem lookups are one
        # deterministic pattern with no special case.
        final_id = f"{filename_stem}_sample_{i}"

        final_score = score if score is not None else ""
        new_data.append({
            "id": final_id,
            "sequence": seq,
            "log_likelihood": final_score
        })

    try:
        df_final = pd.DataFrame(new_data)
        df_final.to_csv(final_csv_path, index=False)
        return True
    except Exception:
        return False

def worker_process(task_info):
    """Core logic for ESM-IF scoring tasks."""
    pdb_path, fasta_path, raw_output_csv, final_output_csv = task_info
    filename_stem = pdb_path.stem
    
    gpu_id = global_gpu_queue.get() 
    
    try:
        esm_script_dir = global_config['esm_dir']
        run_inference = True
        
        # Skip if raw output already exists
        if raw_output_csv.exists() and os.path.getsize(raw_output_csv) > 20:
             run_inference = False

        if run_inference:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

            cmd = [
                "python", "score_log_likelihoods.py",
                str(pdb_path.resolve()),
                str(fasta_path.resolve()),
                "--chain", global_config['chain'],
                "--outpath", str(raw_output_csv.resolve()),
                "--multichain-backbone"
            ]

            # 注意 cwd 设置为 esm 脚本目录，确保能找到依赖
            subprocess.run(
                cmd, 
                cwd=esm_script_dir, 
                check=True,
                capture_output=True, 
                text=True,
                env=env 
            )

        success = process_and_merge_results(fasta_path, raw_output_csv, final_output_csv, filename_stem)
        return ("success" if success else "fail", filename_stem)

    except subprocess.CalledProcessError as e:
        return ("esm_error", f"{filename_stem}: {e.stderr}")
    except Exception as e:
        return ("exception", f"{filename_stem}: {str(e)}")
    finally:
        # 归还 GPU
        global_gpu_queue.put(gpu_id)

def main():
    parser = argparse.ArgumentParser(description="Parallel ESM-IF Scoring Runner")
    
    # 路径参数
    parser.add_argument("--pdb_root", required=True, help="Root directory containing PDB subfolders")
    parser.add_argument("--fasta_root", required=True, help="Root directory containing MPNN outputs (fasta)")
    parser.add_argument("--esm_dir", required=True, help="Directory containing score_log_likelihoods.py")
    parser.add_argument("--out_dir", required=True, help="Root output directory for scores")
    
    # 选项参数
    parser.add_argument("--chain", default="A", help="Chain ID to score")
    
    # 资源参数
    parser.add_argument("--gpus", type=str, default="0", help="Comma separated GPU IDs (e.g. '0,1')")
    parser.add_argument("--tasks_per_gpu", type=int, default=4, help="Concurrent tasks per GPU")

    args = parser.parse_args()

    # 路径处理
    esm_dir = Path(args.esm_dir)
    pdb_root = Path(args.pdb_root)
    fasta_root = Path(args.fasta_root)
    out_root = Path(args.out_dir)
    
    raw_base_dir = out_root / "log_likehood_score"
    seq_base_dir = out_root / "log_likehood_score_seq"
    
    if not esm_dir.exists():
        print(f"[Error] ESM script directory not found: {esm_dir}")
        sys.exit(1)

    # 兼容性设置
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    # 解析 GPU
    gpu_list = [int(x) for x in args.gpus.split(',')]
    
    print(f"=== ESM-IF Scoring Parallel ===")
    print(f"PDB Root: {pdb_root}")
    print(f"FASTA Root: {fasta_root}")
    print(f"Output Root: {out_root}")
    print(f"GPUs: {gpu_list} | Tasks/GPU: {args.tasks_per_gpu}")

    os.makedirs(raw_base_dir, exist_ok=True)
    os.makedirs(seq_base_dir, exist_ok=True)

    print("Scanning files...")
    pdb_files = list(pdb_root.glob("*/*.pdb"))
    if not pdb_files:
        print("[Error] No PDB files found in subdirectories.")
        sys.exit(1)

    tasks = []
    skipped_count = 0
    deleted_count = 0
    
    print("Checking task integrity...")
    
    for pdb_path in tqdm(pdb_files, desc="Preparing"):
        category = pdb_path.parent.name
        filename_stem = pdb_path.stem

        # 寻找对应的 Fasta 文件
        fasta_path = fasta_root / category / "seqs" / f"{filename_stem}.fa"
        if not fasta_path.exists():
            fasta_path = fasta_root / category / "seqs" / f"{filename_stem}.fasta"
            if not fasta_path.exists():
                # 如果没有对应的序列文件，无法评分，跳过
                continue

        # 准备输出路径
        cat_raw_dir = raw_base_dir / category
        os.makedirs(cat_raw_dir, exist_ok=True)
        raw_output_csv = cat_raw_dir / f"{filename_stem}_scores.csv"

        cat_seq_dir = seq_base_dir / category
        os.makedirs(cat_seq_dir, exist_ok=True)
        final_output_csv = cat_seq_dir / f"{filename_stem}_seq_scores.csv"

        # Check integrity for resume logic
        if final_output_csv.exists():
            is_valid = False
            try:
                df_head = pd.read_csv(final_output_csv, nrows=0)
                if "log_likelihood" in df_head.columns:
                    is_valid = True
            except Exception:
                is_valid = False
            
            if is_valid:
                skipped_count += 1
                continue
            else:
                try:
                    os.remove(final_output_csv)
                    if raw_output_csv.exists():
                        os.remove(raw_output_csv)
                    deleted_count += 1
                except OSError:
                    pass
        
        # 添加到任务列表
        tasks.append((pdb_path, fasta_path, raw_output_csv, final_output_csv))

    print(f"Total PDBs: {len(pdb_files)}")
    print(f"Skipped (Done): {skipped_count}")
    print(f"Cleaned (Retrying): {deleted_count}")
    print(f"Tasks to run: {len(tasks)}")

    if not tasks:
        print("All tasks completed.")
        return

    manager = multiprocessing.Manager()
    gpu_queue = manager.Queue()

    # 填充 GPU 令牌
    for gpu_id in gpu_list:
        for _ in range(args.tasks_per_gpu):
            gpu_queue.put(gpu_id)

    # 准备 Config 传递给子进程
    config = {
        'esm_dir': str(esm_dir),
        'chain': args.chain
    }

    num_processes = len(gpu_list) * args.tasks_per_gpu
    print(f"Starting pool with {num_processes} workers...")

    success_count = 0
    fail_count = 0
    errors = []

    # 启动进程池
    with multiprocessing.Pool(
        processes=num_processes,
        initializer=init_worker,
        initargs=(gpu_queue, config)
    ) as pool:
        
        # 使用 imap_unordered 并显示进度条
        results = list(tqdm(
            pool.imap_unordered(worker_process, tasks, chunksize=1),
            total=len(tasks),
            ncols=100,
            unit="task"
        ))

    # 统计结果
    for status, msg in results:
        if status == "success":
            success_count += 1
        else:
            fail_count += 1
            errors.append(msg)

    print("\n" + "="*30)
    print(f"Done. Success: {success_count}, Fail: {fail_count}, Skipped: {skipped_count}")

    if errors:
        print("\n[Error Logs Top 10]:")
        for err in errors[:10]:
            print(err)

    # Abort when every task failed, so the pipeline stops here
    if fail_count and not success_count:
        raise SystemExit(
            f"ESM scoring failed for all {fail_count} task(s) - see error logs above"
        )

if __name__ == "__main__":
    main()

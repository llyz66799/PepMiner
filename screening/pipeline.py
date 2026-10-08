import yaml
import subprocess
import os
import argparse
import logging
from pathlib import Path
import sys
import signal
import json
import time

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Global list to keep track of running subprocesses
running_processes = []

def kill_process_group(proc):
    """Kill a process group to ensure all child processes are terminated."""
    try:
        if os.name != 'nt':
            pgid = os.getpgid(proc.pid)
            logger.info(f"Killing process group {pgid}...")
            os.killpg(pgid, signal.SIGTERM)
            time.sleep(2)
            if proc.poll() is None:
                os.killpg(pgid, signal.SIGKILL)
        else:
            logger.info(f"Killing process tree for PID {proc.pid}...")
            subprocess.run(['taskkill', '/F', '/T', '/PID', str(proc.pid)], 
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:
        logger.error(f"Error killing process {proc.pid}: {e}")

def signal_handler(sig, frame):
    """Handle termination signals to kill running subprocesses."""
    logger.warning(f"\nTermination signal ({signal.Signals(sig).name}) received. Cleaning up...")
    
    processes = list(running_processes)
    for p in processes:
        if p.poll() is None:
            kill_process_group(p)
                    
    logger.info("Cleanup complete. Exiting.")
    sys.exit(1)

# Register signal handlers
signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

def run_command(command, env_name=None, cwd=None):
    """
    Run a shell command within a specific conda environment.
    """
    if env_name:
        full_command = f"conda run --no-capture-output -n {env_name} {command}"
    else:
        full_command = command
    
    logger.info(f"Executing: {full_command}")
    
    creationflags = 0
    if os.name == 'nt':
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP

    try:
        process = subprocess.Popen(
            full_command,
            shell=True,
            cwd=cwd,
            preexec_fn=os.setsid if os.name != 'nt' else None,
            creationflags=creationflags,
            executable="/bin/bash" if os.name != 'nt' else None
        )
        running_processes.append(process)
        process.wait()
        
        if process in running_processes:
            running_processes.remove(process)
        
        if process.returncode != 0:
            raise subprocess.CalledProcessError(process.returncode, full_command)
            
        return process.returncode
    except Exception as e:
        if process in running_processes:
            running_processes.remove(process)
        if isinstance(e, subprocess.CalledProcessError):
            logger.error(f"Command failed with return code {e.returncode}")
        else:
            logger.error(f"An unexpected error occurred: {e}")
        raise

def setup_directories(paths):
    """Create necessary directories if they don't exist."""
    for path in paths:
        p = Path(path)
        if not p.exists():
            logger.info(f"Creating directory: {p}")
            p.mkdir(parents=True, exist_ok=True)

def main():
    parser = argparse.ArgumentParser(description="Affinity Filter Pipeline Orchestrator")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to the YAML config file")
    args = parser.parse_args()

    # Load configuration
    try:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    except Exception as e:
        logger.error(f"Failed to load config file: {e}")
        sys.exit(1)

    # Extract paths and validate
    try:
        project_name = config['project']['name']
        base_res_path = Path(config['project']['output_path']).resolve()
        res_path = (base_res_path / project_name).resolve()
        pdb_dir = Path(config['project']['pdb_dir']).resolve()
        iptm_csv_info = config['project']['iptm_csv']
        iptm_csv_path = Path(iptm_csv_info['path']).resolve()
        
        ehign_pdb_dir = (res_path / "ehign_pdb").resolve()
        pdb_info_csv = (res_path / "pdb_info.csv").resolve()
    except KeyError as e:
        logger.error(f"Missing required configuration key in 'project': {e}")
        sys.exit(1)

    # Validate input paths
    if not pdb_dir.exists():
        logger.error(f"Input PDB directory does not exist: {pdb_dir}")
        sys.exit(1)
    if not iptm_csv_path.exists():
        logger.error(f"iPTM CSV file does not exist: {iptm_csv_path}")
        sys.exit(1)
    
    # Setup directories
    setup_directories([res_path, ehign_pdb_dir])

    envs = config['environments']

    # Step 1: Rosetta get_dG_batch
    logger.info(">>> Step 1: Rosetta Energy Calculation")
    rosetta_cfg = config['rosetta']
    rosetta_out_csv = res_path / "rosetta_energy_results.csv"
    rosetta_pdb_out = res_path / "rosetta_relaxed_structures"
    
    rosetta_cmd = (
        f"python affinity_filter/src/get_dG_batch.py "
        f"--input_dir {pdb_dir} "
        f"--output_csv {rosetta_out_csv} "
        f"--output_pdb_dir {rosetta_pdb_out} "
        f"--n_repeats {rosetta_cfg['n_repeats']} "
        f"--num_workers {rosetta_cfg['num_workers']} "
        f"--max_iter {rosetta_cfg['max_iter']}"
    )
    run_command(rosetta_cmd, env_name=envs['rosetta'])

    # Step 2: PyMol Processing
    logger.info(">>> Step 2: PyMol PDB Processing")
    pymol_cfg = config['pymol']
    pymol_cmd = (
        f"python affinity_filter/src/process_in_excel_pdb.py "
        f"--input_dir {pdb_dir} "
        f"--output_dir {ehign_pdb_dir} "
        f"--chain {pymol_cfg['ligand_chain']} "
        f"--csv_path {pdb_info_csv}"
    )
    run_command(pymol_cmd, env_name=envs['pymol'])

    # Step 3: EHIGN Prediction
    logger.info(">>> Step 3: EHIGN Prediction")
    ehign_cfg = config['ehign']
    model_path = Path(ehign_cfg['model_path']).resolve()
    ehign_pred_csv = res_path / "ehign_pred.csv"
    
    # Preprocessing
    run_command(
        f"python preprocess_complex.py --data_dir {ehign_pdb_dir} --csv_path {pdb_info_csv}",
        env_name=envs['ehign'],
        cwd="tools/EHIGN_PLA"
    )
    
    # Graph Construction
    run_command(
        f"python graph_constructor.py --data_dir {ehign_pdb_dir} --csv_path {pdb_info_csv} --num_process {ehign_cfg['num_process']}",
        env_name=envs['ehign'],
        cwd="tools/EHIGN_PLA"
    )
    
    # Get DGL Data
    run_command(
        f"python get_dgl_data.py --input_csv {pdb_info_csv} --base_dir {ehign_pdb_dir} "
        f"--output_found {ehign_pdb_dir}/pdb_process_dgl.csv --output_missing {ehign_pdb_dir}/pdb_process_no_dgl.csv",
        env_name=envs['ehign'],
        cwd="tools/EHIGN_PLA"
    )
    
    # Prediction
    run_command(
        f"python ehign_predict.py --data_dir {ehign_pdb_dir} --input_csv {ehign_pdb_dir}/pdb_process_dgl.csv "
        f"--model_path {model_path} --output_csv {ehign_pred_csv} "
        f"--device {ehign_cfg['device']} --batch_size {ehign_cfg['batch_size']}",
        env_name=envs['ehign'],
        cwd="tools/EHIGN_PLA"
    )

    # Step 4: Merge Results
    logger.info(">>> Step 4: Merging Results")
    analysis_cfg = config['analysis']
    metrics_json = json.dumps(analysis_cfg.get('metrics', {}))
    
    merge_cmd = (
        f"python affinity_filter/src/merge_results.py "
        f"--rosetta {rosetta_out_csv} "
        f"--ehign {ehign_pred_csv} "
        f"--summary {iptm_csv_path} "
        f"--metrics_config '{metrics_json}' "
        f"--outdir {res_path}"
    )
    run_command(merge_cmd, env_name=envs['base'])

    # Step 5: Cluster Analysis
    logger.info(">>> Step 5: Cluster Analysis")
    cluster_cfg = analysis_cfg['clustering']
    
    method = cluster_cfg.get('method', 'hdbscan').lower()
    if method == 'kmeans':
        cluster_script = "affinity_filter/src/protein_sequence_clustering_kmeans.py"
    else:
        cluster_script = "affinity_filter/src/protein_sequence_clustering_hdbscan.py"
        
    logger.info(f"Using clustering method: {method} ({cluster_script})")
    
    analysis_cmd = (
        f"python {cluster_script} {res_path}/merged_metrics.csv "
        f"--seq_col {cluster_cfg['seq_col']} "
        f"--rank_col {cluster_cfg['rank_col']} "
        f"--min_k {cluster_cfg['min_k']} "
        f"--max_k {cluster_cfg['max_k']} "
        f"--output_dir {res_path} "
    )
    run_command(analysis_cmd, env_name=envs['base'])

    logger.info("Pipeline completed successfully!")

if __name__ == "__main__":
    main()

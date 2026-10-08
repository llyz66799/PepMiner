#!/usr/bin/env python3
"""PepMiner: unified peptide-design pipeline.

Iterative multi-round design loop:

    MSA -> backbone generation (AlphaFold3 / Protenix / optionally RFdiffusion)
        -> ProteinMPNN sequence design -> ESM-IF scoring
        -> validation prediction (AlphaFold3 / Protenix)
        -> ipTM filtering -> pLDDT-guided masking -> next round

Design principles:

* Every molecule carries one immutable lineage id
  (``<tag>-<pattern>.R1_0007.R2_0002``) from birth to final output; the
  registry (``registry.csv`` + ``backbone_jobs.csv``) is the single source of
  truth, written only by this orchestrator. Stage scripts exchange JSON
  manifests; no stage parses another stage's file names.
* Resume decisions use stage markers and manifests, so the automatic tiered
  cleanup (config ``storage.cleanup``) can prune never-read AlphaFold3
  artifact classes at job level (inside the GPU batch shells) and round level
  without breaking restarts.
* An optional downstream screening stage (config ``screening.enabled``) runs
  Rosetta interface energetics + EHIGN-PLA affinity + ipTM consensus ranking
  and sequence clustering after the design loop (``screening/`` module).

Safety: refuses to run when the resolved output dir sits inside
``safety.forbidden_roots``; takes an exclusive run lock; writes a run marker
used by the cleanup CLI to refuse foreign/read-only trees.
"""

import argparse
import atexit
import glob
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict

import pandas as pd
import yaml

from core import cleanup as cl
from core import manifest as mf
from core import naming
from core.registry import Registry

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(levelname)s] - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

RUN_MARKER_FORMAT = "pepminer-run-v2"


class UnifiedPipeline:
    def __init__(self, config_path="config.yaml"):
        self.project_root = os.path.dirname(os.path.abspath(__file__))
        config_full_path = self.get_abs_path(config_path)

        if not os.path.exists(config_full_path):
            raise FileNotFoundError(f"Config file not found: {config_full_path}")

        with open(config_full_path, 'r') as f:
            self.config = yaml.safe_load(f)
        self.config_path = config_full_path

        self.config['gpu_ids'] = str(self.config['gpu_ids'])

        # Pre-process GPU strings
        self.gpu_list = [g.strip() for g in self.config['gpu_ids'].split(',')]
        self.gpu_space_sep = " ".join(self.gpu_list)

        self.conda_path = self.config['conda_path']
        self.envs = self.config['envs']

        # Workflow Selection
        raw_backbone = self.config['workflow'].get('backbone_tool')
        if raw_backbone:
            self.wf_backbone = str(raw_backbone).lower().strip()
        else:
            self.wf_backbone = None

        self.wf_predict = self.config['workflow']['prediction_tool'].lower()
        self.use_rfd3 = self.config['workflow'].get('use_rfd3', False)

        logging.info(f"Initialized Workflow: Backbone=[{self.wf_backbone}] -> Prediction=[{self.wf_predict}] -> RFdiffusion=[{self.use_rfd3}]")

        # Identity settings
        self.identity = self.config.get('identity') or {}
        self.serial_width = int(self.identity.get('serial_width', naming.DEFAULT_SERIAL_WIDTH))
        self.batch_width = int(self.identity.get('batch_width', naming.DEFAULT_BATCH_WIDTH))

        # Directory Setup
        self.protein_id = self.config['inputs']['protein_id']
        base_work_dir = self.config.get('work_dir', "output_unified")
        self.project_out_dir = os.path.realpath(self.get_abs_path(os.path.join(base_work_dir, self.protein_id)))

        # Safety: never write inside forbidden roots (e.g. the read-only
        # original repository); everything else relies on the run marker.
        safety_cfg = self.config.get('safety') or {}
        self.forbidden_roots = safety_cfg.get('forbidden_roots') or []
        if not self.forbidden_roots:
            logging.warning("safety.forbidden_roots is empty - set it to protect read-only trees")
        self._safety_guard()

        os.makedirs(self.project_out_dir, exist_ok=True)
        if safety_cfg.get('run_lock', True):
            self._acquire_lock()

        # Round-0 tag from the patterns filename (e.g. design_pep_X_patterns_10_15.json -> 10_15)
        self.patterns_tag = naming.derive_tag(self.config['inputs'].get('patterns'),
                                              self.identity.get('patterns_tag'))

        self._write_run_marker()
        self._setup_file_logging()

        # Registry: single source of truth (molecules + backbone jobs)
        self.registry = Registry(self.project_out_dir)

        # Cleanup policy
        self.cleanup_policy = cl.CleanupPolicy.from_config(self.config)
        self.cleanup_script = self.get_abs_path(
            self.config.get('scripts', {}).get('cleanup', 'scripts/cleanup.py'))

        # Downstream screening (optional; runs after the design loop)
        self.screening_cfg = self.config.get('screening') or {}

        # State Variables
        self.round = 1
        self.max_rounds = self.config['filter']['max_rounds']
        self.total_collected = 0

        f_cfg = self.config['filter']

        def get_param_init(key, default_val):
            val = f_cfg.get(key)
            if val is not None:
                if isinstance(val, dict):
                    return val.get('initial', default_val)
                return val
            return default_val

        self.current_iptm = get_param_init('design_iptm_threshold', 0.6)
        self.current_sub_pool = get_param_init('sub_pool_limit', 80.0)
        self.current_mask_ratio = get_param_init('mask_ratio', 0.8)

        self.design_iptm_threshold = self.current_iptm

        # Result Storage
        self.target_count_total = self.config['filter']['target_count_total']
        self.final_result_dir = os.path.join(self.project_out_dir, f"result_final_{self.target_count_total}")
        os.makedirs(self.final_result_dir, exist_ok=True)

        # History PDB Directory Setup
        self.history_pdb_dir = os.path.join(self.project_out_dir, "history_pdb")
        os.makedirs(self.history_pdb_dir, exist_ok=True)

        self.history_file = os.path.join(self.project_out_dir, "history.csv")
        self.all_candidates_pool = self.load_history()

        # Input shortcuts
        self.initial_inputs = self.config['inputs']
        self.tools = self.config['tools']
        self.scripts = self.config['scripts']
        self.esm_enabled = bool((self.config.get('esm_scoring') or {}).get('enabled', False))

        # Start Detection
        self.detect_start_round()

    # ------------------------------------------------------------------ setup
    def _safety_guard(self):
        rp = os.path.realpath(self.project_out_dir)
        for root in self.forbidden_roots:
            root_rp = os.path.realpath(root)
            if rp == root_rp or rp.startswith(root_rp.rstrip(os.sep) + os.sep):
                raise RuntimeError(
                    "refusing to run: output dir {0} is inside forbidden root {1} "
                    "(safety.forbidden_roots)".format(rp, root_rp))

    def _acquire_lock(self):
        lock_path = os.path.join(self.project_out_dir, ".pepminer_run.lock")
        for attempt in (1, 2):
            try:
                fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                self.lock_path = lock_path
                atexit.register(self._release_lock)
                return
            except FileExistsError:
                stale = False
                try:
                    with open(lock_path, 'r') as f:
                        pid = int((f.read() or "0").strip())
                    stale = pid <= 0 or not os.path.exists("/proc/{0}".format(pid))
                except Exception:
                    stale = True
                if stale and attempt == 1:
                    logging.warning("Removing stale run lock: {0}".format(lock_path))
                    try:
                        os.remove(lock_path)
                    except OSError:
                        pass
                    continue
                raise RuntimeError(
                    "another pipeline instance is running (lock: {0}). "
                    "If that is wrong, delete the lock file.".format(lock_path))

    def _release_lock(self):
        try:
            if getattr(self, "lock_path", None) and os.path.exists(self.lock_path):
                os.remove(self.lock_path)
        except OSError:
            pass

    def _write_run_marker(self):
        marker_path = os.path.join(self.project_out_dir, ".pepminer_run.json")
        existing = mf.read_json(marker_path)
        if existing and existing.get("format") == RUN_MARKER_FORMAT:
            existing["work_dir"] = self.project_out_dir
            existing["forbidden_roots"] = [os.path.realpath(r) for r in self.forbidden_roots]
            mf.write_json_atomic(marker_path, existing)
            return
        import uuid
        marker = {
            "format": RUN_MARKER_FORMAT,
            "run_id": str(uuid.uuid4()),
            "protein_id": self.protein_id,
            "work_dir": self.project_out_dir,
            "project_out_dir": self.project_out_dir,
            "patterns_tag": getattr(self, "patterns_tag", ""),
            "forbidden_roots": [os.path.realpath(r) for r in self.forbidden_roots],
        }
        mf.write_json_atomic(marker_path, marker)

    def _run_id(self):
        marker = mf.read_json(os.path.join(self.project_out_dir, ".pepminer_run.json")) or {}
        return marker.get("run_id", "")

    # ------------------------------------------------------- helper methods
    def get_abs_path(self, relative_path):
        if not relative_path:
            return None
        if os.path.isabs(relative_path):
            return relative_path
        return os.path.join(self.project_root, relative_path)

    def _setup_file_logging(self):
        log_file = os.path.join(self.project_out_dir, "pipeline.log")
        fh = logging.FileHandler(log_file, mode='a')
        fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        logging.getLogger().addHandler(fh)

    def run_command(self, cmd, env_name=None, cwd=None):
        full_cmd = f"source {self.conda_path} {env_name} && {cmd}" if env_name else cmd

        log_cmd = full_cmd[:200] + "..." if len(full_cmd) > 200 else full_cmd
        logging.info(f"CMD: {log_cmd}")

        try:
            subprocess.run(
                full_cmd,
                shell=True,
                executable="/bin/bash",
                cwd=cwd or self.project_root,
                check=True,
                text=True
            )
        except subprocess.CalledProcessError as e:
            logging.error(f"❌ Command failed with exit code {e.returncode}")
            logging.error(f"Failed Command: {full_cmd}")
            raise RuntimeError(f"Execution failed in env {env_name}") from e

    def _cleanup_args(self):
        """Extra argv for the GPU batch shells: pruner, tier, report, project."""
        policy = self.cleanup_policy
        if not (policy.enabled and policy.run_inside_batch):
            return ["", "", "", ""]
        report = os.path.join(self.project_out_dir, policy.report_name)
        return [self.cleanup_script, policy.tier, report, self.project_out_dir]

    def _cleanup(self, stage, round_no=None):
        """Round-level cleanup hook (never fatal)."""
        policy = self.cleanup_policy
        if not policy.enabled or stage in ("af3_job", "px_job"):
            return
        report = os.path.join(self.project_out_dir, policy.report_name)
        round_arg = round_no if round_no is not None else self.round
        cmd = ("python3 {0} --project-out-dir {1} --stage {2} --tier {3} "
               "--round {4} --report {5} --apply").format(
            self.cleanup_script, self.project_out_dir, stage, policy.tier,
            round_arg, report)
        try:
            self.run_command(cmd, self.envs['base'])
        except Exception as e:
            logging.warning(f"cleanup hook '{stage}' failed (non-fatal): {e}")

    def _run_screening(self):
        """Optional downstream affinity screening (Rosetta+EHIGN), non-fatal."""
        cfg = self.screening_cfg or {}
        if not cfg.get("enabled", False):
            return
        logging.info("=== 🔬 Step: Downstream screening ===")
        bridge = os.path.join(self.project_root, "scripts", "run_screening.py")
        if not os.path.exists(bridge):
            logging.warning(f"screening bridge not found: {bridge}")
            return
        cmd = (f"python3 {bridge} --project-out-dir {self.project_out_dir} "
               f"--config {self.config_path}")
        if cfg.get("source"):
            cmd += f" --source {cfg['source']}"
        try:
            self.run_command(cmd, self.envs['base'])
        except Exception as e:
            logging.error(f"downstream screening failed (non-fatal): {e}")

    def load_history(self):
        if os.path.exists(self.history_file):
            return pd.read_csv(self.history_file).to_dict('records')
        return []

    def save_history(self, candidates):
        if not candidates:
            return

        for cand in candidates:
            if 'original_path' in cand and os.path.exists(cand['original_path']):
                file_name = f"{cand['molecule_id']}.pdb"
                dst_path = os.path.join(self.history_pdb_dir, file_name)
                try:
                    shutil.copy2(cand['original_path'], dst_path)
                    cand['history_pdb_file'] = file_name
                except Exception as e:
                    logging.error(f"Failed to copy PDB to history dir: {e}")
                    cand['history_pdb_file'] = "COPY_FAILED"

        df_new = pd.DataFrame(candidates)

        cols = [c for c in df_new.columns if c not in ['original_path']]
        if 'sequence' in cols:
            cols.remove('sequence')
            cols.append('sequence')
        df_new = df_new[cols]

        df_new['round'] = df_new['round'].astype(str)
        df_new['name'] = df_new['name'].astype(str)

        if os.path.exists(self.history_file):
            try:
                df_old = pd.read_csv(self.history_file)
                if not df_old.empty:
                    df_old['round'] = df_old['round'].astype(str)
                    df_old['name'] = df_old['name'].astype(str)
                df_combined = pd.concat([df_old, df_new], ignore_index=True)
                df_final = df_combined.drop_duplicates(subset=['round', 'name'], keep='last')
            except Exception as e:
                logging.error(f"Error reading history file, overwriting with new data: {e}")
                df_final = df_new
        else:
            df_final = df_new

        df_final.to_csv(self.history_file, index=False)
        self.all_candidates_pool = df_final.to_dict('records')
        logging.info(f"History updated. Total records: {len(df_final)}")

    def check_skip_step(self, output_dir, pattern, count, name, deep=False):
        if not os.path.exists(output_dir):
            return False

        if deep:
            files = glob.glob(os.path.join(output_dir, "**", pattern), recursive=True)
        else:
            files = glob.glob(os.path.join(output_dir, pattern))

        valid = [f for f in files if os.path.getsize(f) > 0]

        if count > 0 and len(valid) >= count:
            logging.info(f"⏭️ SKIPPING {name}: Found {len(valid)}/{count} valid files.")
            return True
        return False

    def _load_patterns(self):
        """[(parent_id, pattern)] for the current round.

        Round 1: patterns file entries -> parent = '<tag>-<id>' (the G0 segment).
        Later rounds: the generated patterns file already carries molecule ids.
        """
        round_dir = self.get_round_dir()
        if self.round == 1:
            pat_file = self.get_abs_path(self.initial_inputs['patterns'])
            with open(pat_file, 'r') as f:
                items = json.load(f)
            seen = {}
            for item in items:
                parent_id = naming.g0_segment(self.patterns_tag, item['id'])
                seen[parent_id] = item['pattern']
            return list(seen.items())

        pat_file = os.path.join(round_dir, "design_pep_X_patterns.json")
        if not os.path.exists(pat_file):
            return []
        with open(pat_file, 'r') as f:
            items = json.load(f)
        return [(item['id'], item['pattern']) for item in items]

    def _plan_path(self, round_no=None):
        return os.path.join(self.get_round_dir(round_no), "backbone_plan.json")

    def _write_backbone_plan(self, file_count):
        parents = [{"parent_id": parent_id, "pattern": pattern}
                   for parent_id, pattern in self._load_patterns()]
        plan_items = naming.plan_backbone_jobs(parents, file_count, self.batch_width)
        payload = {
            "format": "pepminer/backbone-plan-v1",
            "round": self.round,
            "tool": self.wf_backbone,
            "file_count": file_count,
            "parents": plan_items,
        }
        mf.write_json_atomic(self._plan_path(), payload)
        return payload

    def _plan_job_to_parent(self, round_no=None):
        plan = mf.read_json(self._plan_path(round_no), default=None) or {}
        mapping = {}
        for item in plan.get("parents", []):
            for job in item.get("jobs", []):
                mapping[job] = item["parent_id"]
        return mapping

    def get_expected_counts(self):
        """Expected artifact counts, driven by the deterministic backbone plan."""
        round_dir = self.get_round_dir()
        plan = mf.read_json(self._plan_path(), default=None) or {}
        num_patterns = len(plan.get("parents", []))
        base_count = sum(len(item.get("jobs", [])) for item in plan.get("parents", []))

        file_count, seed_count = self.get_backbone_params()
        theoretical_base = num_patterns * file_count

        json_dir = os.path.join(round_dir, "backbone_json")
        num_json_files = len(glob.glob(os.path.join(json_dir, "*.json"))) if os.path.exists(json_dir) else 0

        if base_count == 0:
            base_count = num_json_files

        if num_json_files > 0 and base_count > 0 and num_json_files != base_count:
            logging.info(f"ℹ️ Backbone plan expects {base_count} jobs, {num_json_files} json files present.")

        if self.wf_backbone == 'af3':
            backbone_cif_count = (base_count * seed_count * 5) + base_count
        elif self.wf_backbone == 'px':
            backbone_cif_count = base_count * seed_count * 5
        else:
            backbone_cif_count = 0

        backbone_pdb_count = backbone_cif_count

        rfd3_count = 0
        if self.use_rfd3:
            rfd3_cfg = self.config['backbone']['rfd3']
            def_cfg = rfd3_cfg.get('defaults', {})
            round_cfg = rfd3_cfg.get('rounds', {}).get(self.round, {})

            n_batches = int(round_cfg.get('n_batches', def_cfg.get('n_batches', 1)))
            batch_size = int(round_cfg.get('batch_size', def_cfg.get('batch_size', 1)))

            rfd3_count = len(self.gpu_list) * n_batches * batch_size

        total_pdb_threshold = backbone_pdb_count + rfd3_count

        return {
            "backbone_cif": backbone_cif_count,
            "rfd3_raw": rfd3_count,
            "total_pdb": total_pdb_threshold,
            "num_patterns": num_patterns,
            "base_count": base_count,
            "file_count": file_count,
            "seed_count": seed_count
        }

    def _check_mpnn_completion(self, pdb_root, mpnn_root, round_no=None):
        """Manifest-first MPNN completion check (count scan as fallback)."""
        manifest = mf.read_json(os.path.join(self.get_round_dir(round_no), "mpnn_manifest.json"))
        if manifest and manifest.get("format") == "pepminer/mpnn-manifest-v1":
            incomplete = []
            for folder, info in manifest.get("folders", {}).items():
                n_pdb = int(info.get("n_pdb") or 0)
                n_fa = int(info.get("n_fa") or 0)
                if n_pdb == 0:
                    continue
                if info.get("designable") and n_fa < n_pdb:
                    incomplete.append((folder, n_pdb, n_fa))
            if incomplete:
                logging.info(f"MPNN manifest check: {len(incomplete)} folders incomplete, e.g. {incomplete[:3]}")
                return False
            logging.info("MPNN Status: manifest verified.")
            return True

        # Fallback: legacy count scan
        if not os.path.exists(mpnn_root):
            return False

        subdirs = [d for d in os.listdir(pdb_root) if os.path.isdir(os.path.join(pdb_root, d))]
        if not subdirs:
            return False

        for d in subdirs:
            src_dir = os.path.join(pdb_root, d)
            dst_dir = os.path.join(mpnn_root, d)

            pdb_files = [f for f in os.listdir(src_dir) if f.endswith('.pdb')]
            pdb_count = len(pdb_files)
            if pdb_count == 0:
                continue

            if not os.path.exists(dst_dir):
                return False

            fa_count = 0
            with os.scandir(dst_dir) as it:
                for entry in it:
                    if entry.name.endswith('.fa') and entry.stat().st_size > 0:
                        fa_count += 1

            if fa_count < pdb_count:
                logging.info(f"MPNN Incomplete in {d}: Inputs={pdb_count}, Outputs={fa_count}")
                return False

        logging.info("MPNN Status: Verified output integrity for all subfolders.")
        return True

    def get_round_dir(self, r=None):
        return os.path.join(self.project_out_dir, f"round{r or self.round}")

    def detect_start_round(self):
        self.round = 1
        for r in range(1, self.max_rounds + 1):
            round_dir = self.get_round_dir(r)
            res_csv = os.path.join(round_dir, "iptm_results.csv")

            is_current_done = os.path.exists(res_csv) and os.path.getsize(res_csv) > 10

            if is_current_done:
                if r < self.max_rounds:
                    next_round_dir = self.get_round_dir(r + 1)
                    next_pat = os.path.join(next_round_dir, "design_pep_X_patterns.json")
                    next_json = os.path.join(next_round_dir, f"rfd3_round{r+1}.json")

                    is_rfd3_ready = True
                    if self.use_rfd3:
                        is_rfd3_ready = (os.path.exists(next_json) and os.path.getsize(next_json) > 0)

                    if os.path.exists(next_pat) and os.path.getsize(next_pat) > 0 and is_rfd3_ready:
                        self.round = r + 1
                    else:
                        logging.warning(f"Round {r} done, but Round {r+1} inputs missing. Resuming Round {r} (Filter).")
                        self.round = r
                        break
                else:
                    self.round = r + 1
            else:
                self.round = r
                break

        if self.round > self.max_rounds:
            self.round = self.max_rounds
        logging.info(f"🔄 Starting/Resuming at Round {self.round}")

        if self.round > 1:
            logging.info(f"⚡ Fast-forwarding parameters to Round {self.round}...")
            for _ in range(self.round - 1):
                self._update_parameters()

    def get_backbone_params(self):
        bb_cfg = self.config['backbone']
        round_cfg = bb_cfg.get('rounds', {}).get(self.round, {})
        default_cfg = bb_cfg.get('defaults', {})
        file_count = round_cfg.get('file_count', default_cfg.get('file_count', 1))
        seed_count = round_cfg.get('seed_count', default_cfg.get('seed_count', 1))
        return file_count, seed_count

    def _get_pdb_sequence(self, pdb_path, chain_id):
        aa_map = {
            'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
            'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
            'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
            'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'
        }
        sequence = []
        seen_residues = set()

        try:
            with open(pdb_path, 'r') as f:
                for line in f:
                    if line.startswith('ATOM') or line.startswith('HETATM'):
                        if line[21] == chain_id:
                            res_seq = line[22:27].strip()
                            if res_seq not in seen_residues:
                                res_name = line[17:20].strip()
                                sequence.append(aa_map.get(res_name, 'X'))
                                seen_residues.add(res_seq)
            return "".join(sequence)
        except Exception as e:
            logging.error(f"Failed to parse sequence from {pdb_path}: {e}")
            return ""

    # ------------------------------------------------------------------- MSA
    def step_msa(self):
        logging.info(f"--- Round {self.round}: Step MSA ---")
        msa_root = os.path.join(self.project_out_dir, self.config['msa']['output_dir'])
        os.makedirs(msa_root, exist_ok=True)

        need_af3 = (self.wf_backbone == 'af3' or self.wf_predict == 'af3')
        need_px = (self.wf_backbone == 'px' or self.wf_predict == 'px')

        if need_af3:
            af3_out = os.path.join(msa_root, "af3_out")
            af3_final = os.path.join(af3_out, "msas")
            if not self.check_skip_step(af3_final, "*.a3m", 1, "AF3 MSA"):
                os.makedirs(af3_out, exist_ok=True)
                s_msa = self.scripts['msa']
                cmd1 = f"python3 {self.get_abs_path(s_msa['af3_get_json'])} --input {self.get_abs_path(self.initial_inputs['af3_msa_json'])} --name {self.protein_id} --output {af3_out}"
                self.run_command(cmd1, self.envs['base'])

                cmd2 = (f"bash {self.get_abs_path(s_msa['af3_batch_msa'])} {af3_out} {self.protein_id} {af3_final} "
                        f"{self.get_abs_path(self.tools['af3_run'])} {self.get_abs_path(s_msa['af3_extract_msa'])} "
                        f"{self.get_abs_path(self.tools['af3_model_dir'])} {self.get_abs_path(self.tools['af3_db_dir'])} "
                        f"{self.conda_path} {self.envs['af3']} {self.gpu_list[0]}")
                self.run_command(cmd2)

            # prune the raw AF3 MSA job dir once the a3m files exist
            self._cleanup("msa_done")

        if need_px:
            px_out = os.path.join(msa_root, "px_out")
            if not self.check_skip_step(px_out, "*-add-msa.json", 1, "Protenix MSA", deep=True):
                os.makedirs(px_out, exist_ok=True)
                s_msa = self.scripts['msa']
                px_input_json = os.path.join(px_out, f"{self.protein_id}.json")

                cmd1 = (f"python3 {self.get_abs_path(s_msa['px_get_json'])} "
                        f"--template {self.get_abs_path(self.initial_inputs['px_msa_json'])} "
                        f"--name {self.protein_id} --output {px_input_json}")
                self.run_command(cmd1, self.envs['px'])

                cmd2 = f"protenix msa --input {px_input_json} --out_dir {px_out}"
                self.run_command(cmd2, self.envs['px'])

    # -------------------------------------------------------------- backbone
    def step_backbone(self):
        if self.wf_backbone == 'af3':
            self._backbone_af3()
        elif self.wf_backbone == 'px':
            self._backbone_px()
        elif not self.wf_backbone:
            logging.info(f"--- Round {self.round}: Step Backbone (Template-based SKIPPED, using RFdiffusion only if enabled) ---")
        else:
            raise ValueError(f"Unknown backbone tool: {self.wf_backbone}")

    def _backbone_stage_complete(self, round_dir, cif_dir, plan_jobs):
        """Marker + per-job top-level guard cif check (cleanup-safe)."""
        marker = mf.read_json(os.path.join(round_dir, ".backbone_done.json"))
        if not marker or marker.get("round") != self.round:
            return False
        missing = [job for job in plan_jobs
                   if not self._job_output_present(cif_dir, job)]
        if missing:
            logging.info(f"Backbone incomplete: {len(missing)}/{len(plan_jobs)} jobs without guard output.")
            return False
        return True

    def _job_output_present(self, cif_dir, job):
        job_dir = os.path.join(cif_dir, job)
        if not os.path.isdir(job_dir):
            return False
        if self.wf_backbone == 'px':
            for _root, _dirs, files in os.walk(job_dir):
                if any(name.endswith(".cif") for name in files):
                    return True
            return False
        return os.path.exists(os.path.join(job_dir, job + "_model.cif"))

    def _generate_backbone_jsons(self, plan, out_json_dir, template):
        counts = self.get_expected_counts()
        gen_key = 'af3_gen_json' if self.wf_backbone == 'af3' else 'px_gen_json'
        gen_script = self.get_abs_path(self.scripts['backbone'][gen_key])

        for item in plan.get("parents", []):
            if not item.get("jobs"):
                continue
            parent_id = item["parent_id"]
            if self.wf_backbone == 'af3':
                cmd = (f"python3 {gen_script} --input {template} --output {out_json_dir} "
                       f"--parent-segment \"{parent_id}\" --pattern \"{item['pattern']}\" "
                       f"--count {len(item['jobs'])} --batch-width {self.batch_width} "
                       f"--seed_count {counts['seed_count']} --msa-dir ./msas")
            else:
                cmd = (f"python3 {gen_script} --input {template} --output {out_json_dir} "
                       f"--parent-segment \"{parent_id}\" --pattern \"{item['pattern']}\" "
                       f"--count {len(item['jobs'])} --batch-width {self.batch_width} "
                       f"--msa-dir {self._px_msa_dir()}")
            self.run_command(cmd, self.envs['base'] if self.wf_backbone == 'af3' else self.envs['px'])

    def _px_msa_dir(self):
        msa_root = os.path.join(self.project_out_dir, self.config['msa']['output_dir'], "px_out")
        return os.path.join(msa_root, self.protein_id, "msas")

    def _backbone_af3(self):
        logging.info(f"--- Round {self.round}: Step Backbone AF3 ---")
        round_dir = self.get_round_dir()
        out_json_dir = os.path.join(round_dir, "backbone_json")
        out_cif_dir = out_json_dir + "_cifs"
        pdb_dir = os.path.join(round_dir, "backbone_pdb")

        file_count, _seed_count = self.get_backbone_params()
        plan = self._write_backbone_plan(file_count)
        plan_jobs = [job for item in plan.get("parents", []) for job in item.get("jobs", [])]
        if not plan_jobs:
            logging.warning("No patterns found, skipping AF3.")
            return

        os.makedirs(out_json_dir, exist_ok=True)
        template = os.path.join(self.project_out_dir, self.config['msa']['output_dir'], "af3_out", f"{self.protein_id}_msa.json")
        self._generate_backbone_jsons(plan, out_json_dir, template)
        counts = self.get_expected_counts()

        os.makedirs(out_cif_dir, exist_ok=True)
        if not self._backbone_stage_complete(round_dir, out_cif_dir, plan_jobs):
            cleanup_args = self._cleanup_args()
            cmd_run = (f"bash {self.get_abs_path(self.scripts['backbone']['af3_batch'])} "
                       f"{out_json_dir} {out_cif_dir} {self.get_abs_path(self.tools['af3_model_dir'])} "
                       f"{self.get_abs_path(self.tools['af3_db_dir'])} \"{self.gpu_space_sep}\" "
                       f"{self.get_abs_path(self.tools['af3_run'])} {self.conda_path} {self.envs['af3']} "
                       f"\"{cleanup_args[0]}\" \"{cleanup_args[1]}\" \"{cleanup_args[2]}\" \"{cleanup_args[3]}\"")
            self.run_command(cmd_run)
            missing = [job for job in plan_jobs if not self._job_output_present(out_cif_dir, job)]
            if missing:
                logging.warning(f"⚠️ AF3 finished but {len(missing)} jobs still lack output (e.g. {missing[:3]}). "
                                f"Fix and re-run to complete the round.")
            else:
                mf.write_json_atomic(os.path.join(round_dir, ".backbone_done.json"),
                                     {"round": self.round, "jobs": len(plan_jobs), "tool": "af3"})

        os.makedirs(pdb_dir, exist_ok=True)
        if len(glob.glob(os.path.join(pdb_dir, "**", "*.pdb"), recursive=True)) < counts['backbone_cif']:
            cmd_pdb = (f"python {self.get_abs_path(self.scripts['backbone']['af3_get_pdb'])} "
                       f"--input_dir {out_cif_dir} --output_dir {pdb_dir} "
                       f"--manifest {os.path.join(pdb_dir, 'manifest_af3.json')} --tool af3 "
                       f"--round {self.round} --project-out-dir {self.project_out_dir}")
            self.run_command(cmd_pdb, self.envs['base'])

        self._merge_backbone_jobs(tool='af3')
        self._cleanup("backbone_converted")

    def _backbone_px(self):
        logging.info(f"--- Round {self.round}: Step Backbone Protenix ---")
        round_dir = self.get_round_dir()
        out_json_dir = os.path.join(round_dir, "backbone_json")
        out_cif_dir = out_json_dir + "_cifs"
        pdb_dir = os.path.join(round_dir, "backbone_pdb")

        file_count, _seed_count = self.get_backbone_params()
        plan = self._write_backbone_plan(file_count)
        plan_jobs = [job for item in plan.get("parents", []) for job in item.get("jobs", [])]
        if not plan_jobs:
            return

        os.makedirs(out_json_dir, exist_ok=True)
        msa_root = os.path.join(self.project_out_dir, self.config['msa']['output_dir'], "px_out")
        template = os.path.join(msa_root, f"{self.protein_id}-add-msa.json")
        self._generate_backbone_jsons(plan, out_json_dir, template)
        counts = self.get_expected_counts()

        os.makedirs(out_cif_dir, exist_ok=True)
        if not self._backbone_stage_complete(round_dir, out_cif_dir, plan_jobs):
            cleanup_args = self._cleanup_args()
            cmd_run = (f"bash {self.get_abs_path(self.scripts['backbone']['px_batch'])} "
                       f"{out_json_dir} {out_cif_dir} \"{self.gpu_space_sep}\" "
                       f"{self.conda_path} {self.envs['px']} {counts['seed_count']} "
                       f"\"{cleanup_args[0]}\" \"{cleanup_args[1]}\" \"{cleanup_args[2]}\" \"{cleanup_args[3]}\"")
            self.run_command(cmd_run)
            missing = [job for job in plan_jobs if not self._job_output_present(out_cif_dir, job)]
            if missing:
                logging.warning(f"⚠️ Protenix finished but {len(missing)} jobs still lack output.")
            else:
                mf.write_json_atomic(os.path.join(round_dir, ".backbone_done.json"),
                                     {"round": self.round, "jobs": len(plan_jobs), "tool": "px"})

        os.makedirs(pdb_dir, exist_ok=True)
        if len(glob.glob(os.path.join(pdb_dir, "**", "*.pdb"), recursive=True)) < counts['backbone_cif']:
            cmd_pdb = (f"python {self.get_abs_path(self.scripts['backbone']['px_get_pdb'])} "
                       f"--input_dir {out_cif_dir} --output_dir {pdb_dir} "
                       f"--manifest {os.path.join(pdb_dir, 'manifest_px.json')} --tool px "
                       f"--round {self.round} --project-out-dir {self.project_out_dir}")
            self.run_command(cmd_pdb, self.envs['base'])

        self._merge_backbone_jobs(tool='px')
        self._cleanup("backbone_converted")

    def _merge_backbone_jobs(self, tool):
        """Plan + manifest -> backbone_jobs.csv (exact, idempotent)."""
        round_dir = self.get_round_dir()
        plan = mf.read_json(self._plan_path(), default=None) or {}
        rows = []
        for item in plan.get("parents", []):
            parent_id = item.get("parent_id", "")
            parsed = naming.split_molecule_id(parent_id)
            parent_kind = "molecule" if (parsed and parsed["generations"]) else "g0"
            for job in item.get("jobs", []):
                split = naming.split_backbone_job(job, self.batch_width)
                existing = self.registry.get_job(job)
                status = "converted" if (existing and existing.get("status") == "converted") else "planned"
                rows.append({
                    "backbone_job": job,
                    "round": self.round,
                    "parent_id": parent_id,
                    "parent_kind": parent_kind,
                    "batch_index": split[1] if split else "",
                    "pattern_index": item.get("pattern_index", ""),
                    "tool": tool,
                    "status": status,
                })
        # rfd3 jobs (round-1 user jsons or round>=2 aligns)
        rfd3_map = {}
        if self.use_rfd3:
            if self.round == 1:
                inp = self.get_abs_path(self.initial_inputs.get('rfd3_json') or "")
                if inp and os.path.exists(inp):
                    rfd3_map = {key: key for key in (mf.read_json(inp) or {})}
            else:
                parent_map = mf.read_json(os.path.join(round_dir, "rfd3_parent_map.json"), default=None)
                if parent_map:
                    rfd3_map = parent_map.get("map", parent_map) or {}
            for key, parent in rfd3_map.items():
                rows.append({
                    "backbone_job": key,
                    "round": self.round,
                    "parent_id": parent,
                    "parent_kind": "molecule" if key != parent else "g0",
                    "batch_index": "",
                    "pattern_index": "",
                    "tool": "rfd3",
                    "status": "planned",
                })
        if rows:
            self.registry.upsert_backbone_jobs(rows)

        # mark converted from the manifests
        pdb_dir = os.path.join(round_dir, "backbone_pdb")
        entries, headers = mf.read_manifests(pdb_dir)
        if entries:
            converted = []
            for stem, entry in entries.items():
                tool_name = ""
                for header in headers:
                    if any(e.get("pdb_stem") == stem for e in header.get("entries", [])):
                        tool_name = header.get("tool", "")
                        break
                converted.append({
                    "backbone_job": entry.get("backbone_job", ""),
                    "round": self.round,
                    "tool": tool_name,
                    "status": "converted",
                })
            self.registry.upsert_backbone_jobs(converted)

    # ----------------------------------------------------------------- rfd3
    def step_rfd3(self):
        if not self.use_rfd3:
            logging.info(f"--- Round {self.round}: Step RFdiffusion (SKIPPED) ---")
            return

        logging.info(f"--- Round {self.round}: Step RFdiffusion ---")

        if self.round == 1:
            inp_json = self.get_abs_path(self.initial_inputs['rfd3_json'])
            if not inp_json or not os.path.exists(inp_json):
                logging.info(f"ℹ️ Round 1: No 'rfd3_json' provided. Skipping RFdiffusion for this round.")
                return
        else:
            inp_json = os.path.join(self.get_round_dir(), f"rfd3_round{self.round}.json")
            if not os.path.exists(inp_json):
                logging.warning(f"⚠️ Round {self.round}: RFdiffusion input '{inp_json}' not found. Skipping.")
                return

        round_dir = self.get_round_dir()
        rfd3_out = os.path.join(round_dir, "rfd3_backbone")
        pdb_dir = os.path.join(round_dir, "backbone_pdb")
        os.makedirs(rfd3_out, exist_ok=True)

        rfd3_cfg = self.config['backbone']['rfd3']
        def_cfg = rfd3_cfg.get('defaults', {})
        round_cfg = rfd3_cfg.get('rounds', {}).get(self.round, {})

        n_batches = int(round_cfg.get('n_batches', def_cfg.get('n_batches', 1)))
        batch_size = int(round_cfg.get('batch_size', def_cfg.get('batch_size', 1)))
        target_count = n_batches * batch_size

        try:
            with open(inp_json, 'r') as f:
                original_data = json.load(f)
        except Exception as e:
            logging.critical(f"Failed to load RFD3 input json: {e}")
            sys.exit(1)

        counts_path = os.path.join(rfd3_out, "rfd3_counts.json")
        counts = mf.read_json(counts_path, default=None) or {}

        all_cif_files = glob.glob(os.path.join(rfd3_out, "gpu_*", "input_gpu_*.cif.gz"))
        file_map = defaultdict(list)

        filename_pattern = re.compile(r"^input_gpu_\d+_(.+?)_\d+_model_\d+\.cif\.gz$")

        for f_path in all_cif_files:
            if os.path.getsize(f_path) > 1024:
                fname = os.path.basename(f_path)
                match = filename_pattern.match(fname)
                if match:
                    key = match.group(1)
                    file_map[key].append(f_path)

        filtered_data = {}
        tasks_found = False

        for key, config in original_data.items():
            existing_count = max(len(file_map.get(key, [])), int(counts.get(key, 0) or 0))

            if existing_count >= target_count:
                logging.info(f"  [SKIP] {key}: Found {existing_count}/{target_count} valid files.")
            else:
                logging.info(f"  [ADD] {key}: Found {existing_count}/{target_count}. Adding to queue.")
                filtered_data[key] = config
                tasks_found = True

        if tasks_found:
            filtered_json_path = os.path.join(rfd3_out, f"rfd3_filtered_run_round{self.round}.json")
            with open(filtered_json_path, 'w') as f:
                json.dump(filtered_data, f, indent=4)

            logging.info(f"Submitting {len(filtered_data)} tasks.")

            split_dir = os.path.join(rfd3_out, "temp_jsons")
            os.makedirs(split_dir, exist_ok=True)

            cmd_split = (f"python {self.get_abs_path(self.scripts['rfd3']['split_json'])} "
                         f"--input {filtered_json_path} --out_dir {split_dir} --gpu_ids {self.gpu_space_sep}")
            self.run_command(cmd_split, self.envs['base'])

            bash_script = self.get_abs_path(self.scripts['rfd3']['run_rfd3'])
            gpu_csv = ",".join(self.gpu_list)
            ckpt_path = self.get_abs_path(self.tools['rfd3_ckpt'])

            cmd_args = [
                "bash", bash_script,
                gpu_csv,
                split_dir,
                rfd3_out,
                ckpt_path,
                str(n_batches),
                str(batch_size),
                self.conda_path,
                self.envs['rfd3']
            ]

            logging.info(f"Executing Parallel RFdiffusion on GPUs: {gpu_csv}")
            try:
                subprocess.run(cmd_args, check=True, text=True)
            except subprocess.CalledProcessError as e:
                logging.critical(f"RFdiffusion Parallel Execution FAILED (Exit Code {e.returncode}).")
                sys.exit(1)

            if os.path.exists(filtered_json_path):
                os.remove(filtered_json_path)
        else:
            logging.info("All RFdiffusion tasks completed.")

        logging.info("Converting outputs to PDB format...")
        manifest_path = os.path.join(pdb_dir, 'manifest_rfd3.json')
        for gpu in self.gpu_list:
            sub_out = os.path.join(rfd3_out, f"gpu_{gpu}")
            if os.path.exists(sub_out) and len(os.listdir(sub_out)) > 0:
                cmd_pdb = (f"python {self.get_abs_path(self.scripts['rfd3']['get_pdb'])} "
                           f"--source {sub_out} --target {pdb_dir} "
                           f"--manifest {manifest_path} --tool rfd3 "
                           f"--round {self.round} --project-out-dir {self.project_out_dir}")
                self.run_command(cmd_pdb, self.envs['base'])

        # Persist per-task counts so gz pruning cannot break resume.
        final_map = defaultdict(list)
        for f_path in glob.glob(os.path.join(rfd3_out, "gpu_*", "input_gpu_*.cif.gz")):
            if os.path.getsize(f_path) > 1024:
                match = filename_pattern.match(os.path.basename(f_path))
                if match:
                    final_map[match.group(1)].append(f_path)
        for key in original_data:
            counts[key] = max(int(counts.get(key, 0) or 0), len(final_map.get(key, [])))
        mf.write_json_atomic(counts_path, counts)

        self._merge_backbone_jobs(tool='rfd3')
        self._cleanup("rfd3_converted")

    # ----------------------------------------------------------------- mpnn
    def step_mpnn(self):
        logging.info(f"--- Round {self.round}: Step MPNN ---")
        round_dir = self.get_round_dir()
        inp_dir = os.path.join(round_dir, "backbone_pdb")
        out_dir = os.path.join(round_dir, "mpnn_out")

        if not os.path.exists(inp_dir) or not os.listdir(inp_dir):
            logging.error(f"MPNN Input directory empty: {inp_dir}")
            raise FileNotFoundError("Backbone PDBs missing.")

        if not os.path.exists(os.path.join(inp_dir, "design_map.json")):
            logging.error(f"design_map.json missing in {inp_dir}.")
            raise FileNotFoundError("design_map.json not found")

        if not self._check_mpnn_completion(inp_dir, out_dir):
            logging.info("Starting MPNN execution...")
            os.makedirs(out_dir, exist_ok=True)
            cfg = self.config['sequence_design']
            r_cfg = cfg['rounds'].get(self.round, cfg['defaults'])
            print(r_cfg)

            cmd = (f"python {self.get_abs_path(self.scripts['sequence_design'])} "
                   f"--input_dir {inp_dir} --output_dir {out_dir} "
                   f"--mpnn_base {self.get_abs_path(self.tools['mpnn_base'])} "
                   f"--chain {r_cfg.get('chain','A')} --num_seqs {r_cfg['num_seqs']} "
                   f"--temp {r_cfg['temp']} --batch_size {r_cfg['batch_size']} "
                   f"--gpus {self.config['gpu_ids']} --tasks_per_gpu {self.config['tasks_per_gpu']} "
                   f"--round {self.round}")
            self.run_command(cmd, self.envs['mlfold'])
        else:
            logging.info("SKIPPING MPNN: Verified outputs exist.")

        self._cleanup("mpnn_done")

    # ------------------------------------------------------------------ esm
    def scores_csv_dir(self, round_dir):
        """CSV directory feeding the top-N selector (ESM-IF or ProteinMPNN scores)."""
        if self.esm_enabled:
            return os.path.join(round_dir, "esm_out", "log_likehood_score_seq")
        return os.path.join(round_dir, "mpnn_scores")

    def step_esm(self):
        mode = "ESM-IF" if self.esm_enabled else "ProteinMPNN"
        logging.info(f"--- Round {self.round}: Step Scores ({mode}) ---")
        round_dir = self.get_round_dir()
        pdb_root = os.path.join(round_dir, "backbone_pdb")
        fa_root = os.path.join(round_dir, "mpnn_out")
        out_dir = os.path.join(round_dir, "esm_out")

        target_count = 0
        if os.path.exists(fa_root):
            target_count = len(glob.glob(os.path.join(fa_root, "**", "*.fa"), recursive=True))

        if target_count == 0:
            logging.warning("No input FASTA files for scoring found. Skipping.")
            return

        csv_dir = self.scores_csv_dir(round_dir)
        if not self.check_skip_step(csv_dir, "*.csv", target_count, mode, deep=True):
            if self.esm_enabled:
                os.makedirs(out_dir, exist_ok=True)
                cmd = (f"python {self.get_abs_path(self.scripts['esm_scoring'])} "
                       f"--pdb_root {pdb_root} --fasta_root {fa_root} "
                       f"--esm_dir {self.get_abs_path(self.tools['esm_if_dir'])} "
                       f"--out_dir {out_dir} --chain {self.config['esm_scoring']['chain']} "
                       f"--gpus {self.config['gpu_ids']} --tasks_per_gpu {self.config['tasks_per_gpu']}")
                self.run_command(cmd, self.envs['inverse'])
            else:
                script = self.scripts.get('mpnn_scoring', 'filter/log_likehood_score/src/mpnn_scores_to_csv.py')
                cmd = (f"python3 {self.get_abs_path(script)} "
                       f"--mpnn_root {fa_root} --out_dir {csv_dir}")
                self.run_command(cmd, self.envs['base'])

        self._cleanup("esm_done")

    # ----------------------------------------------------------- prediction
    def step_prediction(self):
        if self.wf_predict == 'af3':
            self._predict_af3()
        elif self.wf_predict == 'px':
            self._predict_px()
        else:
            raise ValueError(f"Unknown prediction tool: {self.wf_predict}")

    def _prediction_complete(self, round_dir, json_dir, cif_dir):
        """pred_manifest is authoritative; guard cifs kept by cleanup tiers."""
        manifest = mf.read_json(os.path.join(round_dir, "pred_manifest.json"), default=None)
        if not manifest or not manifest.get("entries"):
            return False
        if os.path.exists(os.path.join(round_dir, "iptm_results.csv")):
            return True
        for row in manifest.get("entries", []):
            job = row.get("molecule_id")
            if not job:
                continue
            job_dir = os.path.join(cif_dir, job)
            if self.wf_predict == 'af3':
                if not os.path.exists(os.path.join(job_dir, job + "_model.cif")):
                    return False
            else:
                if not os.path.isdir(job_dir):
                    return False
                found = False
                for _root, _dirs, files in os.walk(job_dir):
                    if any(name.endswith(".cif") for name in files):
                        found = True
                        break
                if not found:
                    return False
        return True

    def _pred_gen_args(self, count):
        round_dir = self.get_round_dir()
        rfd3_parent_map = os.path.join(round_dir, "rfd3_parent_map.json")
        args = [
            f"--round {self.round}",
            f"--backbone-plan {self._plan_path()}",
            f"--backbone-manifest {os.path.join(round_dir, 'backbone_pdb')}",
            f"--project-out-dir {self.project_out_dir}",
            f"--serial-width {self.serial_width}",
        ]
        if os.path.exists(rfd3_parent_map):
            args.append(f"--rfd3-parent-map {rfd3_parent_map}")
        return " ".join(args)

    def _predict_af3(self):
        logging.info("--- Prediction: AF3 ---")
        round_dir = self.get_round_dir()
        csv_dir = self.scores_csv_dir(round_dir)
        count = self.config['structure_prediction']['target_count']
        json_dir = os.path.join(round_dir, f"top{count}_json")
        cif_dir = json_dir + "_cifs"

        if not self._prediction_complete(round_dir, json_dir, cif_dir):
            os.makedirs(json_dir, exist_ok=True)
            template = os.path.join(self.project_out_dir, self.config['msa']['output_dir'], "af3_out", f"{self.protein_id}_msa.json")

            cmd1 = (f"python3 {self.get_abs_path(self.scripts['structure_predict']['af3_gen_json'])} "
                    f"--input_dir {csv_dir} --template {template} --output_dir {json_dir} --count {count} "
                    f"{self._pred_gen_args(count)}")
            self.run_command(cmd1, self.envs['af3'])

            os.makedirs(cif_dir, exist_ok=True)
            cleanup_args = self._cleanup_args()
            cmd2 = (f"bash {self.get_abs_path(self.scripts['structure_predict']['af3_batch'])} "
                    f"{json_dir} {cif_dir} {self.get_abs_path(self.tools['af3_model_dir'])} "
                    f"{self.get_abs_path(self.tools['af3_db_dir'])} \"{self.gpu_space_sep}\" "
                    f"{self.get_abs_path(self.tools['af3_run'])} {self.conda_path} {self.envs['af3']} "
                    f"\"{cleanup_args[0]}\" \"{cleanup_args[1]}\" \"{cleanup_args[2]}\" \"{cleanup_args[3]}\"")
            self.run_command(cmd2)
        else:
            logging.info("⏭️ SKIPPING Prediction: manifest verified.")

        self._merge_pred_manifest()

    def _predict_px(self):
        logging.info("--- Prediction: Protenix ---")
        round_dir = self.get_round_dir()
        csv_dir = self.scores_csv_dir(round_dir)
        count = self.config['structure_prediction']['target_count']
        json_dir = os.path.join(round_dir, f"top{count}_json")
        cif_dir = json_dir + "_cifs"

        if not self._prediction_complete(round_dir, json_dir, cif_dir):
            os.makedirs(json_dir, exist_ok=True)
            template = os.path.join(self.project_out_dir, self.config['msa']['output_dir'], "px_out", f"{self.protein_id}-add-msa.json")

            cmd1 = (f"python3 {self.get_abs_path(self.scripts['structure_predict']['px_gen_json'])} "
                    f"--input_dir {csv_dir} --template {template} --output_dir {json_dir} --count {count} "
                    f"{self._pred_gen_args(count)}")
            self.run_command(cmd1, self.envs['px'])

            os.makedirs(cif_dir, exist_ok=True)
            cleanup_args = self._cleanup_args()
            cmd2 = (f"bash {self.get_abs_path(self.scripts['structure_predict']['px_batch'])} "
                    f"{json_dir} {cif_dir} \"{self.gpu_space_sep}\" "
                    f"{self.conda_path} {self.envs['px']} "
                    f"\"{cleanup_args[0]}\" \"{cleanup_args[1]}\" \"{cleanup_args[2]}\" \"{cleanup_args[3]}\"")
            self.run_command(cmd2)
        else:
            logging.info("⏭️ SKIPPING Prediction: manifest verified.")

        self._merge_pred_manifest()

    def _merge_pred_manifest(self):
        """pred_manifest.json -> registry.csv (exact; the manifest owns serials)."""
        round_dir = self.get_round_dir()
        manifest = mf.read_json(os.path.join(round_dir, "pred_manifest.json"), default=None)
        if not manifest:
            logging.error("pred_manifest.json missing - ids not registered.")
            return

        rows = []
        for entry in manifest.get("entries", []):
            parent_id = entry.get("parent_id", "")
            parsed = naming.split_molecule_id(parent_id) if parent_id else None
            parent_round = parsed["generations"][-1][0] if (parsed and parsed["generations"]) else 0
            pdb_rel = entry.get("pdb", "")
            rows.append({
                "molecule_id": entry["molecule_id"],
                "round": entry.get("round", self.round),
                "serial": entry.get("serial", ""),
                "tag": self.patterns_tag,
                "parent_id": parent_id,
                "parent_round": parent_round,
                "backbone_job": entry.get("backbone_job", ""),
                "backbone_folder": entry.get("backbone_folder", ""),
                "backbone_tool": entry.get("backbone_tool", ""),
                "pdb_stem": entry.get("pdb_stem", ""),
                "backbone_pdb": (pdb_rel if not os.path.isabs(pdb_rel)
                                 else self.registry.rel(pdb_rel)),
                "esm_id": entry.get("esm_id", ""),
                "esm_score": entry.get("score", ""),
                "pred_job": entry["molecule_id"],
                "sequence": entry.get("sequence", ""),
                "status": "predicted",
            })
        if rows:
            self.registry.upsert_molecules(rows)
            logging.info(f"Registry updated with {len(rows)} molecules for round {self.round}.")

    # -------------------------------------------------------------- filter
    def step_filter(self):
        logging.info("--- Filtering & Preparing Next Round ---")
        round_dir = self.get_round_dir()
        count = self.config['structure_prediction']['target_count']
        input_cifs = os.path.join(round_dir, f"top{count}_json_cifs")
        res_csv = os.path.join(round_dir, "iptm_results.csv")
        pdb_all = os.path.join(round_dir, "pdb_iptm_all")
        os.makedirs(pdb_all, exist_ok=True)

        f_cfg = self.config['filter']
        prefix = self.wf_predict
        s_filt = self.scripts['filter']
        binder_chain = f_cfg['binder_chain']
        plddt_type = f_cfg.get('plddt_mask_type', 'ca')
        output_map_path = os.path.join(round_dir, "iptm_output_map.json")

        if not os.path.exists(res_csv):
            has_cifs = os.path.isdir(input_cifs) and any(
                os.path.isdir(os.path.join(input_cifs, d)) for d in os.listdir(input_cifs))
            if not has_cifs:
                raise RuntimeError(
                    f"ipTM cannot be computed: {input_cifs} has no job dirs and {res_csv} is missing. "
                    f"Delete {os.path.join(round_dir, 'pred_manifest.json')} to force re-prediction.")
            rec_chain = f_cfg.get(f'{prefix}_receptor_chain', 'B')
            cmd = (f"python {self.get_abs_path(s_filt[f'{prefix}_get_iptm'])} "
                   f"--input {input_cifs} --output {res_csv} --chain {binder_chain} "
                   f"--receptor_chains \"{rec_chain}\" --pdb_out_dir {pdb_all} --threshold 0.0 "
                   f"--output-map {output_map_path}")
            self.run_command(cmd, self.envs['base'])

        if not os.path.exists(res_csv):
            logging.error("iptm_results.csv could not be generated.")
            return False

        # standard tier: shrink prediction job dirs (keeps re-filter ability)
        self._cleanup("pred_filtered", self.round)

        df = pd.read_csv(res_csv)
        if 'max_iptm' in df.columns:
            df.rename(columns={'max_iptm': 'iptm'}, inplace=True)

        output_map = mf.read_json(output_map_path, default=None) or {}

        # exact id resolution: csv id -> prediction job -> molecule row
        molecule_of = {}
        for _, r in df.iterrows():
            out_id = str(r['id'])
            pred_job = output_map.get(out_id, out_id)
            row = self.registry.get_by_pred_job(pred_job)
            if row is None:
                raise RuntimeError(f"molecule for prediction output '{out_id}' not in registry "
                                   f"(pred_job '{pred_job}')")
            molecule_of[out_id] = row

        max_val = df['iptm'].max() if not df.empty else 0.0
        logging.info(f"Round {self.round} Max ipTM: {max_val} (Threshold: {self.current_iptm:.3f})")

        # registry: record iptm for every evaluated molecule
        updates = []
        for _, r in df.iterrows():
            out_id = str(r['id'])
            mid = molecule_of[out_id]["molecule_id"]
            updates.append({
                "molecule_id": mid,
                "pred_output_id": out_id,
                "iptm": r['iptm'],
                "pdb_iptm_path": self.registry.rel(os.path.join(pdb_all, out_id + '.pdb')),
                "status": "passed" if r['iptm'] >= self.current_iptm else "dropped",
            })
        if updates:
            self.registry.upsert_molecules(updates)

        candidates = df[df['iptm'] >= self.current_iptm].copy()

        if len(candidates) == 0:
            logging.error(f"🛑 STOP: Max ipTM ({max_val}) < Threshold ({self.current_iptm:.3f}).")
            suggested_thresh = max(0.4, max_val - 0.05)
            logging.info(f"OPTION 1: Lower 'design_iptm_threshold' in config.yaml (e.g., to {suggested_thresh:.2f}).")
            logging.info(f"   -> ACTION: Delete '{res_csv}' before re-running.")
            logging.info("-" * 40)

            logging.info(f"OPTION 2: Increase 'backbone > rounds > {self.round} > file_count/seed_count' in config.")
            logging.info(f"   -> ACTION: Delete the entire folder '{round_dir}' OR change 'work_dir' to a new path.")
            logging.info("-" * 40)

            logging.info(f"OPTION 3: Increase 'sequence_design > rounds > {self.round} > num_seqs' in config.")
            logging.info(f"   -> ACTION: Delete the entire folder '{round_dir}' OR change 'work_dir' to a new path.")

            if max_val < 0.2:
                logging.info("*" * 40)
                logging.info("WARNING: ipTM Score is very low (<0.2). Check input.")

            logging.info("=" * 80)
            return False

        # candidates -> lineage-tracked molecules
        candidates['molecule_id'] = [molecule_of[str(r['id'])]["molecule_id"] for _, r in candidates.iterrows()]

        current_candidates = []
        for _, r in candidates.iterrows():
            out_id = str(r['id'])
            mid = r['molecule_id']
            pdb_path = os.path.join(pdb_all, out_id + '.pdb')
            if os.path.exists(pdb_path):
                seq = self._get_pdb_sequence(pdb_path, binder_chain)
                current_candidates.append({
                    'original_path': pdb_path,
                    'iptm': r['iptm'],
                    'round': self.round,
                    'name': mid,
                    'molecule_id': mid,
                    'parent_id': molecule_of[out_id]["parent_id"],
                    'sequence': seq,
                })
        self.save_history(current_candidates)

        # successes -> final results
        successes = df[df['iptm'] >= f_cfg['final_iptm_threshold']]
        final_csv_path = os.path.join(self.final_result_dir, "final_summary.csv")
        new_summary_records = []
        final_updates = []

        for _, r in successes.iterrows():
            out_id = str(r['id'])
            mid = molecule_of[out_id]["molecule_id"]
            src = os.path.join(pdb_all, out_id + '.pdb')
            final_filename = f"{mid}.pdb"
            dst = os.path.join(self.final_result_dir, final_filename)

            if not os.path.exists(dst):
                shutil.copy2(src, dst)
                seq = self._get_pdb_sequence(dst, binder_chain)
                new_summary_records.append({
                    "filename": final_filename,
                    "original_id": out_id,
                    "molecule_id": mid,
                    "parent_id": molecule_of[out_id]["parent_id"],
                    "iptm": r['iptm'],
                    "round": self.round,
                    "binder_chain": binder_chain,
                    "sequence": seq,
                })
            final_updates.append({
                "molecule_id": mid,
                "status": "final",
                "final_path": self.registry.rel(dst),
            })

        if new_summary_records:
            df_new = pd.DataFrame(new_summary_records)
            df_new.to_csv(final_csv_path, mode='a', header=not os.path.exists(final_csv_path), index=False)
            logging.info(f"Added {len(new_summary_records)} success records.")
        if final_updates:
            self.registry.upsert_molecules(final_updates)

        self.total_collected = len(glob.glob(os.path.join(self.final_result_dir, "*.pdb")))
        if self.total_collected >= self.target_count_total:
            return True

        # ------------------------------------------------------ next round
        if self.round < self.max_rounds:
            next_dir = self.get_round_dir(self.round + 1)
            os.makedirs(next_dir, exist_ok=True)
            next_pat = os.path.join(next_dir, "design_pep_X_patterns.json")
            next_rfd3 = os.path.join(next_dir, f"rfd3_round{self.round+1}.json")

            cand_dir = os.path.join(round_dir, "pdb_next")
            os.makedirs(cand_dir, exist_ok=True)

            final_ids = {u["molecule_id"] for u in final_updates}
            next_updates = []
            for _, r in candidates.iterrows():
                out_id = str(r['id'])
                mid = r['molecule_id']
                src_pdb = os.path.join(pdb_all, out_id + '.pdb')
                dst_pdb = os.path.join(cand_dir, mid + '.pdb')
                shutil.copy2(src_pdb, dst_pdb)
                next_updates.append({
                    "molecule_id": mid,
                    # never downgrade an already-final molecule
                    "status": "final" if mid in final_ids else "selected",
                    "pdb_next_path": self.registry.rel(dst_pdb),
                })
            if next_updates:
                self.registry.upsert_molecules(next_updates)

            # masking: exact registry-driven ancestor lookup
            keep_fixed = f_cfg.get('keep_initial_fixed_residues', True)
            if not keep_fixed:
                fixed_scope = "none"
            elif self.round == 1:
                fixed_scope = "self"
            else:
                fixed_scope = "first"

            rfd3_json_arg = ""
            rfd3_json_path = os.path.join(round_dir, f"rfd3_round{self.round}.json")
            if self.use_rfd3 and os.path.exists(rfd3_json_path):
                rfd3_json_arg = f"--rfd3_json {rfd3_json_path}"

            cmd_mask = (f"python {self.get_abs_path(s_filt[f'{prefix}_pdb_mask'])} "
                        f"--input_dir {cand_dir} --output_file {next_pat} "
                        f"--mask_ratio {self.current_mask_ratio} "
                        f"--sub_pool_limit {self.current_sub_pool} "
                        f"--chain {binder_chain} "
                        f"--plddt_type {plddt_type} "
                        f"--registry {self.registry.registry_path} "
                        f"--project-out-dir {self.project_out_dir} "
                        f"--fixed-scope {fixed_scope} "
                        f"{rfd3_json_arg}")
            self.run_command(cmd_mask, self.envs['base'])

            # RFdiffusion prep for the next round
            if self.use_rfd3:
                raw_input_json = self.initial_inputs.get('rfd3_json')

                if raw_input_json and str(raw_input_json).strip():
                    inp_j_arg = f"--input_json {self.get_abs_path(raw_input_json)}"
                    auto_detect_arg = ""
                else:
                    inp_j_arg = ""
                    auto_detect_arg = "--auto_detect_hotspots"

                out_j_arg = f"--output_json {next_rfd3}"
                dir_arg = f"--af3_dir {cand_dir}" if prefix == 'af3' else f"--px_dir {cand_dir}"
                rec_chain_arg_name = "--af3_receptor_chain" if prefix == 'af3' else "--px_receptor_chain"
                bind_chain_arg_name = "--af3_binder_chain" if prefix == 'af3' else "--px_binder_chain"

                cmd_align = (f"python {self.get_abs_path(s_filt[f'{prefix}_align'])} {dir_arg} "
                             f"{inp_j_arg} {out_j_arg} --pattern_json {next_pat} "
                             f"{rec_chain_arg_name} \"{f_cfg.get(f'{prefix}_receptor_chain', 'B')}\" "
                             f"{bind_chain_arg_name} {binder_chain} "
                             f"{auto_detect_arg}")

                self.run_command(cmd_align, self.envs['base'])

            self._cleanup("round_end", self.round)

        return True

    def _update_parameters(self):
        f_cfg = self.config['filter']

        def update_val(name, current_val):
            cfg = f_cfg.get(name)
            if not isinstance(cfg, dict) or not cfg.get('enabled', False):
                return current_val

            rate = cfg.get('rate', 0.0)
            min_val = cfg.get('min', 0.0)
            max_val = cfg.get('max', 9999.0)

            new_val = current_val * (1 + rate)

            new_val = max(min_val, min(new_val, max_val))

            if abs(new_val - current_val) > 1e-6:
                logging.info(f"🔄 Update param '{name}': {current_val:.3f} -> {new_val:.3f}")

            return new_val

        self.current_iptm = update_val('design_iptm_threshold', self.current_iptm)
        self.current_sub_pool = update_val('sub_pool_limit', self.current_sub_pool)
        self.current_mask_ratio = update_val('mask_ratio', self.current_mask_ratio)

        self.design_iptm_threshold = self.current_iptm

    def run(self):
        try:
            while self.round <= self.max_rounds:
                logging.info(f"=== 🎬 START ROUND {self.round} ===")
                logging.info(f"   [Params] ipTM: {self.current_iptm:.3f} | Mask: {self.current_mask_ratio:.2f} | SubPool: {self.current_sub_pool:.1f}")

                if self.round == 1:
                    self.step_msa()

                self.step_backbone()
                self.step_rfd3()
                self.step_mpnn()
                self.step_esm()
                self.step_prediction()

                success = self.step_filter()

                if not success:
                    logging.warning(f"Pipeline stopped at Round {self.round} (insufficient quality).")
                    break

                if self.total_collected >= self.target_count_total:
                    logging.info(f"✅ Target goal reached ({self.total_collected}). Stopping.")
                    break

                self._update_parameters()

                self.round += 1

            self._run_screening()

        except KeyboardInterrupt:
            logging.warning("Pipeline interrupted by user.")
        except Exception as e:
            logging.error(f"❌ Pipeline Failed: {e}", exc_info=True)
            sys.exit(1)
        finally:
            self._release_lock()
            try:
                lineage_cmd = (f"python3 {os.path.join(self.project_root, 'scripts', 'lineage_report.py')} "
                               f"--project-out-dir {self.project_out_dir}")
                subprocess.run(lineage_cmd, shell=True, executable="/bin/bash", check=False)
            except Exception:
                pass
            logging.info(f"🏁 Finished. Total Collected: {self.total_collected}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Run the UnifiedPipeline.")

    parser.add_argument(
        '-c', '--config',
        type=str,
        default="config.yaml",
        help="Path to the YAML configuration file (default: config.yaml)"
    )

    args = parser.parse_args()

    if not os.path.exists(args.config):
        logging.error(f"Config file not found: {args.config}")
        sys.exit(1)

    logging.info(f"🚀 Starting Pipeline with config: {args.config}")

    UnifiedPipeline(config_path=args.config).run()

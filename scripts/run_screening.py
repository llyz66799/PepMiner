#!/usr/bin/env python3
"""Bridge to the downstream affinity screening (`screening/` module).

Standalone:
    python3 scripts/run_screening.py --project-out-dir runs/xxx [--source final|history]
                                     [--dry-run | --post-only]

Integrated: pipeline.py calls this at the end of a run when the config has

    screening:
      enabled: true

What it does
------------
1. Resolves the candidate set: the final pool (`result_final_*/`) or the full
   history (`history_pdb/` + `history.csv`).
2. Generates `screening/filter_config.yaml` for the (unmodified) filter
   pipeline - input paths, cohort columns, conda env names, device, clustering
   settings (clamped for very small candidate sets).
3. Runs `screening/pipeline.py` (Rosetta dG -> PyMOL split -> EHIGN affinity ->
   merge/rank -> clustering) unless it already produced a covering
   `merged_metrics.csv`.
4. Post-processes `merged_metrics.csv` into `screening/screening_summary.csv`
   joined with the design registry (parent_id / round), sorted by total_rank.

Only the project dir is written (inside `<project>/screening/`); input pdbs and
csvs are read-only. Refuses to run when the project sits inside
`safety.forbidden_roots` from the pipeline config.

Exit codes: 0 ok (also for 'nothing to do') / 2 refused / 3 error.
"""

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)

try:
    import yaml  # noqa: F401  (the filter orchestrator needs it too)
except ImportError:
    sys.stderr.write("ERROR: pyyaml is required - run this bridge with the pm_base env python, e.g.\n"
                     "  conda activate pm_base && python3 scripts/run_screening.py ...\n")
    sys.exit(3)

from core.registry import Registry  # noqa: E402

FILTER_PIPELINE = os.path.join(_REPO, "screening", "pipeline.py")
FILTER_ROOT = os.path.join(_REPO, "screening")

DEFAULT_ENVS = {"rosetta": "pm_base", "pymol": "pm_base",
                "ehign": "pm_ehign", "base": "pm_base"}
DEFAULT_ROSETTA = {"n_repeats": 3, "num_workers": 16, "max_iter": 1000}
DEFAULT_EHIGN = {"device": "cuda:0", "batch_size": 128, "num_process": 16,
                 "model_path": os.path.join(FILTER_ROOT, "tools", "EHIGN_PLA", "model", "finetune_v2.pt")}
DEFAULT_CLUSTERING = {"method": "kmeans", "seq_col": "sequence_affinity",
                      "rank_col": "total_rank", "min_k": 2, "max_k": 12, "jitter_scale": 0.03}

METRIC_DEFS = {
    "rosetta_energy": {"filename_col": "PDB File", "value_col": "Relaxed Energy (Min)",
                       "order": "ascending"},
    "affinity": {"filename_col": "pdbid", "value_col": "affinity_pred",
                 "order": "descending"},
    # iptm is filled per source below
}


def log(msg):
    print("[screening] {0}".format(msg), flush=True)


def load_yaml(path):
    if not path or not os.path.exists(path):
        return {}
    import yaml
    with open(path) as handle:
        return yaml.safe_load(handle) or {}


def deep_merge(base, extra):
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def is_under(child, parent):
    child = os.path.realpath(child)
    parent = os.path.realpath(parent)
    return child == parent or child.startswith(parent.rstrip(os.sep) + os.sep)


def stem(path):
    return os.path.splitext(os.path.basename(path))[0]


# --------------------------------------------------------------------------
# input resolution
# --------------------------------------------------------------------------
class Inputs(object):
    def __init__(self, pdb_dir, csv_path, filename_col, value_col, label):
        self.pdb_dir = pdb_dir
        self.csv_path = csv_path
        self.filename_col = filename_col
        self.value_col = value_col
        self.label = label

    def pdbs(self):
        return sorted(os.path.join(self.pdb_dir, f) for f in os.listdir(self.pdb_dir)
                      if f.lower().endswith(".pdb"))

    def csv_rows(self):
        with open(self.csv_path, newline="") as handle:
            return list(csv.DictReader(handle))


def resolve_inputs(project, source, args):
    if args.pdb_dir or args.iptm_csv:
        if not (args.pdb_dir and args.iptm_csv):
            raise SystemExit("--pdb-dir and --iptm-csv must be given together")
        return Inputs(os.path.abspath(args.pdb_dir), os.path.abspath(args.iptm_csv),
                      args.csv_filename_col or "filename",
                      args.csv_value_col or "iptm", "explicit")

    if source == "final":
        candidates = []
        for name in sorted(os.listdir(project)):
            if name.startswith("result_final_") and os.path.isdir(os.path.join(project, name)):
                folder = os.path.join(project, name)
                summary = os.path.join(folder, "final_summary.csv")
                pdbs = [f for f in os.listdir(folder) if f.lower().endswith(".pdb")]
                if summary and os.path.exists(summary) and pdbs:
                    candidates.append((folder, summary, len(pdbs)))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[2], reverse=True)
        folder, summary, _count = candidates[0]
        return Inputs(folder, summary, "filename", "iptm",
                      "final pool ({0})".format(os.path.basename(folder)))

    # history
    pdb_dir = os.path.join(project, "history_pdb")
    csv_path = os.path.join(project, "history.csv")
    if os.path.isdir(pdb_dir) and os.path.exists(csv_path):
        return Inputs(pdb_dir, csv_path, "history_pdb_file", "iptm", "full history")
    return None


# --------------------------------------------------------------------------
# config generation
# --------------------------------------------------------------------------
def generate_filter_config(inputs, screening_dir, scn_cfg, pipeline_cfg):
    n_candidates = len(inputs.pdbs())
    cluster_cfg = deep_merge(dict(DEFAULT_CLUSTERING), (scn_cfg or {}).get("clustering") or {})
    # clamp k to what the pool can support (silhouette needs 2 <= k <= n-1)
    cluster_cfg["max_k"] = max(2, min(int(cluster_cfg["max_k"]), max(2, n_candidates - 1)))
    cluster_cfg["min_k"] = min(int(cluster_cfg["min_k"]), int(cluster_cfg["max_k"]))
    if n_candidates < 3:
        log("WARNING: only {0} candidate(s) - clustering will be degenerate".format(n_candidates))

    rosetta_cfg = deep_merge(dict(DEFAULT_ROSETTA), (scn_cfg or {}).get("rosetta") or {})
    ehign_cfg = deep_merge(dict(DEFAULT_EHIGN), (scn_cfg or {}).get("ehign") or {})
    if not os.path.isabs(ehign_cfg["model_path"]):
        ehign_cfg["model_path"] = os.path.join(_REPO, ehign_cfg["model_path"])
    envs = deep_merge(dict(DEFAULT_ENVS), (scn_cfg or {}).get("envs") or {})

    binder_chain = "A"
    if pipeline_cfg:
        binder_chain = ((pipeline_cfg.get("filter") or {}).get("binder_chain")) or "A"

    metrics = {}
    for key, defn in METRIC_DEFS.items():
        metrics[key] = dict(defn)
    metrics["iptm"] = {"filename_col": inputs.filename_col, "value_col": inputs.value_col,
                       "order": "descending"}

    config = {
        "project": {
            "name": "",
            "pdb_dir": inputs.pdb_dir,
            "iptm_csv": {"path": inputs.csv_path,
                         "filename_col": inputs.filename_col,
                         "iptm_col": inputs.value_col},
            "output_path": screening_dir,
        },
        "environments": envs,
        "rosetta": rosetta_cfg,
        "pymol": {"ligand_chain": binder_chain},
        "ehign": ehign_cfg,
        "analysis": {"metrics": metrics, "clustering": cluster_cfg},
    }
    deep_merge(config, (scn_cfg or {}).get("extra") or {})

    os.makedirs(screening_dir, exist_ok=True)
    import yaml
    out_path = os.path.join(screening_dir, "filter_config.yaml")
    with open(out_path, "w") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    return out_path, n_candidates, cluster_cfg


# --------------------------------------------------------------------------
# run + postprocess
# --------------------------------------------------------------------------
def merged_covers(merged_csv, candidate_stems):
    if not os.path.exists(merged_csv):
        return False
    try:
        with open(merged_csv, newline="") as handle:
            reader = csv.DictReader(handle)
            key_col = "merge_id" if "merge_id" in (reader.fieldnames or []) else None
            if key_col is None:
                return False
            covered = {row[key_col] for row in reader}
        return set(candidate_stems).issubset(covered)
    except Exception:
        return False


def run_filter(filter_config_path, screening_dir, conda_bin_dir):
    env = dict(os.environ)
    if conda_bin_dir and os.path.isdir(conda_bin_dir):
        env["PATH"] = conda_bin_dir + os.pathsep + env.get("PATH", "")
    log_file = os.path.join(screening_dir, "screening.log")
    # use THIS interpreter for the filter orchestrator (it is guaranteed to have
    # pyyaml, unlike a bare `python` off PATH); `conda run` inside it still needs
    # conda on PATH, which conda_bin_dir provides.
    cmd = ("{0} {1} --config {2} 2>&1 | tee -a {3}".format(
        shlex.quote(sys.executable), shlex.quote(FILTER_PIPELINE),
        shlex.quote(filter_config_path), shlex.quote(log_file)))
    log("running filter pipeline (log: {0})".format(log_file))
    proc = subprocess.run(["bash", "-lc", cmd], cwd=FILTER_ROOT, env=env)
    return proc.returncode, log_file


def postprocess(project, screening_dir, top_n=10):
    merged_csv = os.path.join(screening_dir, "merged_metrics.csv")
    if not os.path.exists(merged_csv):
        log("no merged_metrics.csv - nothing to post-process")
        return None
    import pandas as pd
    df = pd.read_csv(merged_csv)
    if "merge_id" in df.columns:
        df = df.rename(columns={"merge_id": "molecule_id"})

    registry = None
    registry_csv = os.path.join(project, "registry.csv")
    if os.path.exists(registry_csv):
        registry = Registry(project)
        rows = []
        for mid in df["molecule_id"].astype(str):
            row = registry.get_molecule(mid) or {}
            rows.append({"parent_id": row.get("parent_id", ""),
                         "round": row.get("round", "")})
        for col in ("parent_id", "round"):
            df[col] = [r[col] for r in rows]
        front = ["molecule_id", "parent_id", "round", "total_rank"]
    else:
        front = ["molecule_id", "total_rank"]

    ordered = [c for c in front if c in df.columns] + \
              [c for c in df.columns if c not in front]
    df = df[ordered]
    if "total_rank" in df.columns:
        df = df.sort_values("total_rank")

    out_path = os.path.join(screening_dir, "screening_summary.csv")
    df.to_csv(out_path, index=False)
    log("written: {0} ({1} candidates)".format(out_path, len(df)))

    show_cols = [c for c in ("molecule_id", "parent_id", "total_rank", "rank_rosetta_energy",
                             "rank_affinity", "rank_iptm", "sequence_affinity")
                 if c in df.columns]
    print("\nTop {0} by total_rank:".format(min(top_n, len(df))))
    print(df[show_cols].head(top_n).to_string(index=False))
    return out_path


# --------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the downstream screening on a design run")
    parser.add_argument("--project-out-dir", required=True)
    parser.add_argument("--source", choices=("final", "history"), default=None,
                        help="candidate set (default: config screening.source or 'final')")
    parser.add_argument("--config", default=None, help="pipeline config yaml (screening + safety sections)")
    parser.add_argument("--pdb-dir", default=None, help="explicit PDB dir (advanced standalone)")
    parser.add_argument("--iptm-csv", default=None, help="explicit iptm csv (advanced standalone)")
    parser.add_argument("--csv-filename-col", default=None)
    parser.add_argument("--csv-value-col", default=None)
    parser.add_argument("--screening-dir", default=None, help="default: <project>/screening")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true",
                      help="prepare the filter config only, do not execute anything")
    mode.add_argument("--post-only", action="store_true",
                      help="skip the filter run, only post-process an existing merged_metrics.csv")
    mode.add_argument("--run", action="store_true",
                      help="run the filter pipeline (default behavior; kept for explicitness)")
    args = parser.parse_args(argv)

    project = os.path.realpath(args.project_out_dir)
    if not os.path.isdir(project):
        log("ERROR: project dir not found: {0}".format(project))
        return 3

    pipeline_cfg = load_yaml(args.config)
    scn_cfg = pipeline_cfg.get("screening") or {}

    # safety: never write inside forbidden roots (e.g. the read-only original repo)
    for root in ((pipeline_cfg.get("safety") or {}).get("forbidden_roots") or []):
        if is_under(project, root):
            log("REFUSED: project {0} is inside forbidden root {1}".format(project, root))
            return 2

    source = args.source or scn_cfg.get("source") or "final"
    screening_dir = args.screening_dir or os.path.join(
        project, scn_cfg.get("output_subdir") or "screening")

    inputs = resolve_inputs(project, source, args)
    if inputs is None:
        log("nothing to screen: no candidates for source '{0}' in {1}".format(source, project))
        return 0

    pdbs = inputs.pdbs()
    if not pdbs:
        log("nothing to screen: no *.pdb files in {0}".format(inputs.pdb_dir))
        return 0
    if not os.path.exists(inputs.csv_path):
        log("ERROR: iptm csv not found: {0}".format(inputs.csv_path))
        return 3
    candidate_stems = [stem(p) for p in pdbs]

    rows = inputs.csv_rows()
    csv_stems = {stem(r.get(inputs.filename_col) or "") for r in rows}
    overlap = len(csv_stems.intersection(candidate_stems))
    log("source={0} | pdbs={1} | csv rows={2} | stem overlap={3}".format(
        inputs.label, len(pdbs), len(rows), overlap))
    if overlap == 0:
        log("ERROR: no filename overlap between the csv column '{0}' and the pdb stems - "
            "the filter would produce an empty merge".format(inputs.filename_col))
        return 3

    filter_config, n_candidates, cluster_cfg = generate_filter_config(
        inputs, screening_dir, scn_cfg, pipeline_cfg)
    log("filter config written: {0} ({1} candidates, clustering k in [{2},{3}])".format(
        filter_config, n_candidates, cluster_cfg.get("min_k"), cluster_cfg.get("max_k")))

    if args.dry_run or scn_cfg.get("run") is False:
        log("DRY-RUN: not executing the filter pipeline")
        return 0

    merged_csv = os.path.join(screening_dir, "merged_metrics.csv")
    if not args.post_only:
        if merged_covers(merged_csv, candidate_stems):
            log("skip: merged_metrics.csv already covers all {0} candidates".format(len(candidate_stems)))
        else:
            # make sure `conda` is on PATH for the filter's `conda run` steps
            # (derived from the pipeline config; if unset, conda is assumed on PATH)
            conda_bin = os.path.dirname(pipeline_cfg.get("conda_path") or "")
            code, _log_file = run_filter(filter_config, screening_dir, conda_bin)
            if code != 0:
                if os.path.exists(merged_csv):
                    log("WARNING: filter pipeline exited {0} but merged_metrics.csv exists - "
                        "continuing with post-processing".format(code))
                else:
                    log("ERROR: filter pipeline failed (exit {0})".format(code))
                    return 3

    result = postprocess(project, screening_dir)
    return 0 if result else 3


if __name__ == "__main__":
    sys.exit(main())

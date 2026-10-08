#!/usr/bin/env python3
"""Convert RFdiffusion ``.cif.gz`` outputs to PDBs (parallel).

Writes ``manifest_rfd3.json`` (upsert-merged, ``pdb_stem -> backbone_job``)
where ``backbone_job`` is the RFdiffusion task key extracted from the per-sample
config json filename with the same regex the pipeline uses
(``input_gpu_<gpu>_<taskkey>_<n>_model_<m>.json``). Downstream stages look up
the task key exactly (template suffix belongs to the key itself).
"""

import argparse
import glob
import gzip
import json
import multiprocessing
import os
import re
import sys
import warnings

from Bio import BiopythonWarning
from Bio.PDB import MMCIFParser, PDBIO
from tqdm import tqdm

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

# Suppress Biopython warnings
warnings.simplefilter('ignore', BiopythonWarning)

# Same task-key pattern as pipeline.step_rfd3
TASK_KEY_RE = re.compile(r"^input_gpu_\d+_(.+?)_\d+_model_\d+$")

# Global variables for multiprocessing
global_lock = None
global_map = None


def init_worker(lock, shared_map):
    """Initializes worker processes with shared lock and map."""
    global global_lock
    global global_map
    global_lock = lock
    global_map = shared_map


def task_key_from_stem(stem):
    """Extract the RFdiffusion task key from a sample filename stem."""
    match = TASK_KEY_RE.match(stem)
    return match.group(1) if match else stem


def get_design_indices_before_break(json_path):
    """Extracts design site indices from JSON, stopping at '/0'."""
    if not os.path.exists(json_path):
        return None

    try:
        with open(json_path, 'r') as f:
            data = json.load(f)

        contig_str = data.get("specification", {}).get("extra", {}).get("sampled_contig", "")
        if not contig_str:
            contig_str = data.get("contig", "")  # Fallback

        if not contig_str:
            return None

        parts = contig_str.split(',')
        current_idx = 1
        design_indices = []

        for p in parts:
            if p == '/0':
                break

            if p.isdigit():
                length = int(p)
                for i in range(length):
                    design_indices.append(current_idx + i)
                current_idx += length
            else:
                current_idx += 1

        return design_indices

    except Exception:
        return None


def process_single_wrapper(args):
    """Core logic for processing a single file."""
    cif_path, json_path, base_target_dir = args
    filename_full = os.path.basename(cif_path)
    basename = filename_full.replace(".cif.gz", "")

    try:
        design_idxs = get_design_indices_before_break(json_path)

        if design_idxs:
            signature = "_".join(map(str, design_idxs))
        else:
            signature = "fixed_binder"

        folder_id = None
        with global_lock:
            if signature not in global_map:
                new_id = str(len(global_map))
                global_map[signature] = new_id
            folder_id = global_map[signature]
        target_subdir = os.path.join(base_target_dir, folder_id)
        os.makedirs(target_subdir, exist_ok=True)

        pdb_filename = basename + ".pdb"
        output_path = os.path.join(target_subdir, pdb_filename)

        entry = {
            "backbone_job": task_key_from_stem(basename),
            "pdb_stem": basename,
            "folder": folder_id,
            "cif": filename_full,
            "pdb": os.path.join(folder_id, pdb_filename),
            "sample_json": os.path.basename(json_path),
        }

        if os.path.exists(output_path):
            return {"status": "skipped", "entry": entry}

        parser = MMCIFParser(QUIET=True)
        io = PDBIO()

        with gzip.open(cif_path, 'rt') as handle:
            structure = parser.get_structure(basename, handle)
            io.set_structure(structure)
            io.save(output_path)

        return {"status": "success", "entry": entry}

    except Exception as e:
        return {"status": f"error: {filename_full} - {e}", "entry": None}


def mf_rel(path, project_out_dir, fallback_base):
    if project_out_dir:
        try:
            rel = os.path.relpath(os.path.abspath(path), os.path.abspath(project_out_dir))
            if not rel.startswith(".."):
                return rel
        except ValueError:
            pass
    try:
        return os.path.relpath(os.path.abspath(path), os.path.abspath(fallback_base))
    except ValueError:
        return os.path.abspath(path)


def process_rfd3_files_parallel(source_dir, base_target_dir, manifest_path=None,
                               round_no=None, project_out_dir=None, tool="rfd3"):
    search_pattern = os.path.join(source_dir, "*.cif.gz")
    cif_files = glob.glob(search_pattern)

    if not cif_files:
        print(f"No .cif.gz files found in {source_dir}")
        return

    print(f"Found {len(cif_files)} files. Preparing parallel processing...")
    os.makedirs(base_target_dir, exist_ok=True)

    tasks = []
    for cif_path in cif_files:
        basename = os.path.basename(cif_path).replace(".cif.gz", "")
        json_path = os.path.join(source_dir, basename + ".json")
        tasks.append((cif_path, json_path, base_target_dir))

    manager = multiprocessing.Manager()
    shared_map = manager.dict()  # {"1_2_3": "0", "fixed_binder": "1"}
    lock = manager.Lock()

    map_path = os.path.join(base_target_dir, "design_map.json")
    if os.path.exists(map_path):
        print(f"Loading existing map from {map_path}...")
        try:
            with open(map_path, 'r') as f:
                existing_data = json.load(f)

            count = 0
            for fid, d_str in existing_data.items():
                if d_str == "":
                    sig = "fixed_binder"
                else:
                    sig = d_str.replace(" ", "_")
                shared_map[sig] = fid
                count += 1
            print(f"Loaded {count} existing groups.")
        except Exception as e:
            print(f"Warning loading JSON: {e}")

    num_processes = max(1, os.cpu_count() - 2)
    print(f"Starting pool with {num_processes} processes...")

    with multiprocessing.Pool(processes=num_processes, initializer=init_worker, initargs=(lock, shared_map)) as pool:
        results = list(tqdm(pool.imap_unordered(process_single_wrapper, tasks), total=len(tasks), unit="file"))

    success_count = 0
    skipped_count = 0
    error_details = []
    for res in results:
        status = res.get("status", "") if isinstance(res, dict) else str(res)
        if status == "success":
            success_count += 1
        elif status == "skipped":
            skipped_count += 1
        elif status.startswith("error"):
            error_details.append(status)

    print(f"\nUpdating design mapping: {map_path}")
    final_map = {}
    local_map_items = []
    for sig, fid in dict(shared_map).items():
        val = "" if sig == "fixed_binder" else sig.replace("_", " ")
        local_map_items.append((fid, val))

    sorted_items = sorted(local_map_items, key=lambda x: int(x[0]) if x[0].isdigit() else 999999)
    final_map = dict(sorted_items)

    with open(map_path, 'w') as f:
        json.dump(final_map, f, indent=2)

    if error_details:
        print(f"\n[Warnings/Errors] ({len(error_details)}):")
        for e in error_details[:10]:
            print(e)
        if len(error_details) > 10:
            print("... check logs for more.")

    print("-" * 30)
    print(f"Total Files : {len(tasks)}")
    print(f"Processed   : {success_count}")
    print(f"Skipped     : {skipped_count}")
    print(f"Errors      : {len(error_details)}")
    print(f"Unique Groups: {len(final_map)}")

    if manifest_path:
        entries = [r["entry"] for r in results if isinstance(r, dict) and r.get("entry")]
        if not project_out_dir:
            # source_dir is <round>/rfd3_backbone/gpu_<id>; keep names usable
            # by storing them relative to the rfd3_backbone dir.
            base = os.path.dirname(os.path.abspath(source_dir))
            for entry in entries:
                entry["cif"] = os.path.join(os.path.basename(source_dir), entry["cif"])
                entry["pdb"] = mf_rel(entry["pdb"], None, base_target_dir)
        else:
            for entry in entries:
                entry["cif"] = mf_rel(os.path.join(source_dir, entry["cif"]),
                                      project_out_dir, source_dir)
                entry["pdb"] = mf_rel(entry["pdb"], project_out_dir, base_target_dir)
        count = mf.upsert_manifest(
            manifest_path,
            {"format": "pepminer/backbone-manifest-v1", "tool": tool,
             "round": round_no, "input_dir": source_dir, "output_dir": base_target_dir},
            "pdb_stem", entries)
        print(f"Manifest saved ({count} entries): {manifest_path}")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(description="Convert RFd3 CIF to PDB (Parallel).")
    parser.add_argument("--source", type=str, required=True, help="Input directory")
    parser.add_argument("--target", type=str, required=True, help="Output directory")
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--tool", type=str, default="rfd3", choices=("af3", "px", "rfd3"))
    parser.add_argument("--round", type=int, default=None)
    parser.add_argument("--project-out-dir", type=str, default=None)
    args = parser.parse_args()

    process_rfd3_files_parallel(args.source, args.target, manifest_path=args.manifest,
                               round_no=args.round, project_out_dir=args.project_out_dir,
                               tool=args.tool)

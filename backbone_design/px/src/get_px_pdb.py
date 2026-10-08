#!/usr/bin/env python3
"""Convert Protenix backbone cifs to PDBs, grouped by design signature.

Writes ``manifest_<tool>.json`` (exact ``pdb_stem -> backbone_job`` mapping)
next to ``design_map.json``. An output file that already exists is reported
explicitly (``EXISTS``) and counted - with immutable ids a stem collision can
no longer happen by accident, so a silent skip would hide real problems.
"""

import argparse
import glob
import json
import multiprocessing
import os
import sys

import pymol2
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

# Global variables for multiprocessing
global_lock = None
global_map = None


def init_worker(lock, shared_map):
    """Initializes worker processes with shared lock and map."""
    global global_lock
    global global_map
    global_lock = lock
    global_map = shared_map


def derive_backbone_job(rel_path, filename):
    """Job name = top-level directory of the cif relative to the input root."""
    parts = rel_path.split(os.sep)
    if len(parts) > 1:
        return parts[0]
    stem = filename[:-len(".cif")] if filename.endswith(".cif") else filename
    if stem.endswith("_model"):
        return stem[:-len("_model")]
    return stem


def replace_unk_with_ala_in_pdb(pdb_path):
    try:
        with open(pdb_path, 'r') as file:
            lines = file.readlines()
        modified_lines = []
        was_modified = False
        for line in lines:
            if (line.startswith("ATOM") or line.startswith("HETATM")) and line[17:20] == "UNK":
                modified_line = "ATOM  " + line[6:]
                modified_line = modified_line[:17] + "ALA" + modified_line[20:]
                modified_lines.append(modified_line)
                was_modified = True
            else:
                modified_lines.append(line)
        if was_modified:
            with open(pdb_path, 'w') as file:
                file.writelines(modified_lines)
    except Exception as e:
        print(f"    -> Error modifying {os.path.basename(pdb_path)}: {e}")


def process_single_file(args):
    """Extracts PDB from CIF, renames UNK, and organizes into folders by design signature."""
    cif_path, base_output_dir, input_dir = args

    # Extract seed name
    path_parts = os.path.normpath(cif_path).split(os.sep)
    seed_name = ""
    try:
        if "predictions" in path_parts:
            idx = len(path_parts) - 1 - path_parts[::-1].index("predictions")
            if idx > 0:
                seed_name = path_parts[idx - 1]
    except Exception:
        pass

    filename = os.path.basename(cif_path)
    original_base = os.path.splitext(filename)[0]
    if seed_name and not original_base.startswith(seed_name):
        final_base_name = f"{seed_name}_{original_base}"
    else:
        final_base_name = original_base
    # ---------------------------

    backbone_job = derive_backbone_job(os.path.relpath(cif_path, input_dir), filename)

    try:
        object_name = final_base_name

        with pymol2.PyMOL() as pymol:
            pymol.cmd.load(cif_path, object_name)
            stored_resi = []
            # Extract UNK residues from chain A
            pymol.cmd.iterate(
                f"{object_name} and chain A and resn UNK",
                "stored_resi.append(resi)",
                space={"stored_resi": stored_resi}
            )

            unique_resis = list(set(stored_resi))
            try:
                unique_resis.sort(key=int)
            except ValueError:
                unique_resis.sort()

            # Generate signature
            if not unique_resis:
                signature = "clean"
            else:
                signature = "_".join([str(r) for r in unique_resis])

            # Thread-safe ID allocation
            folder_id = None
            with global_lock:
                if signature not in global_map:
                    new_id = str(len(global_map))
                    global_map[signature] = new_id
                folder_id = global_map[signature]
            final_output_dir = os.path.join(base_output_dir, folder_id)
            os.makedirs(final_output_dir, exist_ok=True)

            pdb_filename = f"{final_base_name}.pdb"
            output_path = os.path.join(final_output_dir, pdb_filename)

            entry = {
                "backbone_job": backbone_job,
                "pdb_stem": final_base_name,
                "folder": folder_id,
                "cif": os.path.relpath(cif_path, input_dir),
                "pdb": os.path.join(folder_id, pdb_filename),
            }

            if os.path.exists(output_path):
                return {"status": f"EXISTS (verify provenance): {filename} -> {folder_id}",
                        "entry": entry}

            pymol.cmd.save(output_path, selection=object_name)
            pymol.cmd.delete(object_name)

        replace_unk_with_ala_in_pdb(output_path)

        return {"status": f"Success: {filename} -> {folder_id} (Sig: {signature})", "entry": entry}

    except Exception as e:
        return {"status": f"Failed: {filename}, Reason: {e}", "entry": None}


def mf_rel(path, project_out_dir, fallback_base):
    """Project-relative path when possible, else relative to the fallback base."""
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


def convert_protenix_to_pdb_parallel(input_dir, output_dir, manifest_path=None,
                                     round_no=None, project_out_dir=None, tool="px"):
    os.makedirs(output_dir, exist_ok=True)

    tasks = []
    print(f"Searching for CIF files in {input_dir}...")
    cif_files = glob.glob(os.path.join(input_dir, "**", "predictions", "*.cif"), recursive=True)
    if not cif_files:
        cif_files = glob.glob(os.path.join(input_dir, "**", "*.cif"), recursive=True)

    for cif_path in cif_files:
        tasks.append((cif_path, output_dir, input_dir))

    if not tasks:
        print("No files found.")
        return

    print(f"Found {len(tasks)} files to process.")

    manager = multiprocessing.Manager()
    shared_map = manager.dict()
    lock = manager.Lock()

    # Preload existing map
    map_path = os.path.join(output_dir, "design_map.json")
    if os.path.exists(map_path):
        print(f"Loading existing design_map.json from {map_path}...")
        try:
            with open(map_path, 'r') as f:
                existing_data = json.load(f)

            count_loaded = 0
            # JSON format: {"0": "10 20", "1": ""} (key id, value signature)
            # SharedMap format: {"10_20": "0", "clean": "1"} (key signature, value id)
            for fid, sig_str in existing_data.items():
                if sig_str == "":
                    internal_sig = "clean"
                else:
                    internal_sig = sig_str.replace(" ", "_")

                shared_map[internal_sig] = fid
                count_loaded += 1
            print(f"Successfully loaded {count_loaded} existing design groups.")
        except Exception as e:
            print(f"Warning: Failed to load existing map ({e}). Starting fresh.")
    else:
        print("No existing design_map.json found. Creating new map.")
    # ========================================================

    num_processes = max(1, os.cpu_count() - 2)

    with multiprocessing.Pool(processes=num_processes, initializer=init_worker, initargs=(lock, shared_map)) as pool:
        results = list(tqdm(pool.imap_unordered(process_single_file, tasks), total=len(tasks)))

    # Post-processing
    print("\nUpdating design_map.json...")
    final_map = {}

    local_map = dict(shared_map)
    sorted_items = sorted(local_map.items(), key=lambda item: int(item[1]) if item[1].isdigit() else 999999)

    for sig, fid in sorted_items:
        if sig == "clean" or sig == "fixed_binder":
            final_map[fid] = ""
        else:
            final_map[fid] = sig.replace("_", " ")

    with open(map_path, 'w') as f:
        json.dump(final_map, f, indent=2)

    print(f"Design map saved to {map_path}")
    print(f"Total Groups: {len(final_map)}")

    collisions = sum(1 for r in results if r and str(r.get("status", "")).startswith("EXISTS"))
    if collisions:
        print(f"WARNING: {collisions} output files already existed - check provenance.")

    if manifest_path:
        entries = [r["entry"] for r in results if r and r.get("entry")]
        if project_out_dir:
            for entry in entries:
                entry["cif"] = mf_rel(entry["cif"], project_out_dir, input_dir)
                entry["pdb"] = mf_rel(entry["pdb"], project_out_dir, output_dir)
        count = mf.upsert_manifest(
            manifest_path,
            {"format": "pepminer/backbone-manifest-v1", "tool": tool,
             "round": round_no, "input_dir": input_dir, "output_dir": output_dir},
            "pdb_stem", entries)
        print(f"Manifest saved ({count} entries): {manifest_path}")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(description="Convert PX CIF to PDB (Numbered Folders + JSON) with Incremental Update.")
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--tool", type=str, default="px", choices=("af3", "px", "rfd3"))
    parser.add_argument("--round", type=int, default=None)
    parser.add_argument("--project-out-dir", type=str, default=None)
    args = parser.parse_args()

    if not os.path.isdir(args.input_dir):
        print(f"Error: Input directory '{args.input_dir}' does not exist.")
        sys.exit(1)

    convert_protenix_to_pdb_parallel(args.input_dir, args.output_dir,
                                     manifest_path=args.manifest, round_no=args.round,
                                     project_out_dir=args.project_out_dir, tool=args.tool)

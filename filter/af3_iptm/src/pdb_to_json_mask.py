#!/usr/bin/env python3
"""Mask low-pLDDT residues of candidate PDBs into next-round X patterns.

Constraint lookup is now EXACT (registry + round dir), replacing the old
substring/prefix filename matching:

``--fixed-scope`` decides which ancestor's backbone json supplies the original
fixed (non-X) residues:

* ``self``   - the molecule's own backbone json (used in round 1).
* ``first``  - the first-generation molecule of this lineage (config
  ``keep_initial_fixed_residues: true``).
* ``parent`` - the direct parent molecule's backbone json.
* ``none``   - no backbone constraints (config ``keep_initial_fixed_residues:
  false`` for rounds >= 2).

RFdiffusion-derived molecules resolve their task key from the registry row
(``backbone_job``), find the per-sample json by exact key match, and the task
config by exact dict key - no containment tests anywhere.
"""

import argparse
import glob
import json
import math
import os
import re
import sys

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

from core.registry import Registry  # noqa: E402

TASK_KEY_RE = re.compile(r"^input_gpu_\d+_(.+?)_\d+_model_\d+$")


def get_aa_dict():
    """Returns a dictionary mapping 3-letter amino acid codes to 1-letter codes."""
    return {
        'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
        'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
        'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
        'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
        'UNK': 'X', 'MSE': 'M'
    }


def parse_pdb_chain(file_path, target_chain, plddt_type='ca'):
    """
    Parses PDB file for sequence and pLDDT (B-factors) of a specific chain.
    plddt_type options:
        'ca'   : Use only the Carbon-Alpha atom B-factor (Standard AF3/PX behavior).
        'full' : Average B-factors of all atoms within each residue.
    """
    aa_map = get_aa_dict()
    residues = []

    # Temporary storage for full-atom averaging
    res_data = {}
    res_order = []

    try:
        with open(file_path, 'r') as f:
            for line in f:
                if line.startswith("ATOM"):
                    chain_id = line[21]
                    if chain_id == target_chain:
                        res_id = line[22:27].strip()  # Sequence number + insertion code
                        atom_name = line[12:16].strip()
                        res_name_3 = line[17:20].strip()

                        try:
                            b_factor = float(line[60:66].strip())
                        except ValueError:
                            b_factor = 0.0

                        aa = aa_map.get(res_name_3, 'X')

                        if plddt_type == 'ca':
                            if atom_name == 'CA':
                                residues.append({'aa': aa, 'b_factor': b_factor})
                        else:
                            if res_id not in res_data:
                                res_data[res_id] = {'aa': aa, 'b_sum': 0.0, 'count': 0}
                                res_order.append(res_id)
                            res_data[res_id]['b_sum'] += b_factor
                            res_data[res_id]['count'] += 1

        if plddt_type == 'full':
            for rid in res_order:
                d = res_data[rid]
                avg_b = d['b_sum'] / d['count'] if d['count'] > 0 else 0.0
                residues.append({'aa': d['aa'], 'b_factor': avg_b})

    except Exception as e:
        print(f"Error reading file {file_path}: {e}", file=sys.stderr)
        return []

    return residues


def process_sequence_logic(residues, mask_ratio, avg_limit, sub_pool_limit):
    """
    Determines residues to mask based on B-factor thresholds.
    Returns None if the overall sequence quality exceeds avg_limit.
    """
    if not residues:
        return None

    all_scores = [r['b_factor'] for r in residues]
    avg_score = sum(all_scores) / len(all_scores)

    if avg_score >= avg_limit:
        print(f"  > Skipped masking: Avg pLDDT {avg_score:.2f} >= Limit {avg_limit}")
        return None

    candidates = []
    for i, res in enumerate(residues):
        if res['b_factor'] < sub_pool_limit:
            candidates.append((i, res['b_factor']))

    if not candidates:
        print(f"  > No residues < {sub_pool_limit}, skipping this design.")
        return None

    num_to_mask = int(math.ceil(len(candidates) * mask_ratio))
    if num_to_mask <= 0:
        print(f"  > n_mask = 0, skipping this design.")
        return None
    candidates_sorted = sorted(candidates, key=lambda x: x[1])
    indices_to_mask = set(item[0] for item in candidates_sorted[:num_to_mask])

    final_seq_chars = []
    for i, res in enumerate(residues):
        final_seq_chars.append('X' if i in indices_to_mask else res['aa'])

    return "".join(final_seq_chars)


# ---------------------------------------------------------------------------
# exact ancestor resolution
# ---------------------------------------------------------------------------
def resolve_ancestor_row(registry, sample_id, scope):
    """Return the registry row whose backbone json supplies fixed residues."""
    if scope == "none":
        return None
    if scope == "self":
        return registry.get_molecule(sample_id)
    if scope == "first":
        return registry.get_molecule(registry.top_molecule(sample_id))
    if scope == "parent":
        parent = registry.parent_of(sample_id)
        return registry.get_molecule(parent)
    raise ValueError("unknown fixed scope: {0}".format(scope))


def _load_reference_sequence(json_path):
    """Chain sequences from a backbone json (AF3 dict or PX list)."""
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
    except Exception as e:
        print(f"  > [ERROR] Failed to load JSON: {e}")
        return []
    if isinstance(data, list):
        data = data[0] if data else {}
    if not data:
        return []
    sequences = []
    for seq_obj in data.get("sequences", []):
        protein = seq_obj.get("protein") or seq_obj.get("proteinChain")
        if protein:
            sequences.append((protein.get("id"), protein.get("sequence", "")))
    return sequences


def apply_backbone_constraints(calculated_seq, json_path, target_chain):
    """Restore fixed (non-X) residues from the resolved backbone json.

    Strategy: chain-id match with length equality, else first-chain length
    match (both strategies from the original script; the JSON path itself is
    now exact, so no filename guessing is involved).
    """
    if not json_path or not os.path.exists(json_path):
        print(f"  > [WARNING] Backbone JSON not found: {json_path}")
        return calculated_seq

    sequences = _load_reference_sequence(json_path)
    if not sequences:
        return calculated_seq

    print(f"  > Using Backbone JSON: {os.path.basename(json_path)}")

    target_len = len(calculated_seq)
    ref_seq = ""
    found_method = None
    for chain_id, seq in sequences:
        if chain_id == target_chain and len(seq) == target_len:
            ref_seq = seq
            found_method = "Chain ID '{0}'".format(target_chain)
            break
    if not ref_seq and sequences and len(sequences[0][1]) == target_len:
        ref_seq = sequences[0][1]
        found_method = "Index 0 (Length Match)"

    if not ref_seq:
        print("  > [WARNING] No matching sequence found in JSON.")
        return calculated_seq

    print(f"  > Match Found via {found_method}. Length: {len(ref_seq)}")

    final_seq_list = list(calculated_seq)
    changes = 0
    for i, ref_char in enumerate(ref_seq):
        if ref_char.upper() != 'X' and final_seq_list[i] != ref_char:
            final_seq_list[i] = ref_char
            changes += 1

    if changes > 0:
        print(f"  > Constraints applied: Restored {changes} fixed residues.")

    return "".join(final_seq_list)


def get_residue_from_input_pdb(pdb_path, chain_id, res_idx):
    """Helper to fetch a specific residue amino acid from a PDB file."""
    aa_map = get_aa_dict()
    res_idx_str = str(res_idx).strip()

    if not os.path.exists(pdb_path):
        return 'X'

    try:
        with open(pdb_path, 'r') as f:
            for line in f:
                if line.startswith("ATOM") and line[21] == chain_id:
                    if line[22:26].strip() == res_idx_str:
                        return aa_map.get(line[17:20].strip(), 'X')
    except Exception:
        pass
    return 'X'


def find_rfd3_sample_json(round_dir, task_key):
    """First per-sample json whose extracted task key EQUALS ``task_key``."""
    pattern = os.path.join(round_dir, "rfd3_backbone", "gpu_*", "*.json")
    for path in sorted(glob.glob(pattern)):
        stem = os.path.splitext(os.path.basename(path))[0]
        match = TASK_KEY_RE.match(stem)
        key = match.group(1) if match else stem
        if key == task_key:
            return path
    return None


def apply_rfd3_constraints(calculated_seq, row, project_out_dir, rfd3_json_path):
    """Apply RFdiffusion contig constraints for an rfd3-derived molecule."""
    task_key = row.get("backbone_job", "")
    try:
        round_no = int(row.get("round") or 0)
    except ValueError:
        round_no = 0

    if not rfd3_json_path or not os.path.exists(rfd3_json_path):
        return calculated_seq

    round_dir = os.path.join(project_out_dir, "round{0}".format(round_no))
    target_json = find_rfd3_sample_json(round_dir, task_key)
    if not target_json:
        print(f"  > [WARNING] No rfd3 sample json for task key: {task_key}")
        return calculated_seq

    try:
        with open(target_json, 'r') as f:
            rfd_data = json.load(f)
        with open(rfd3_json_path, 'r') as f:
            rfd_config = json.load(f)
    except Exception:
        return calculated_seq

    sampled_contig = rfd_data.get("specification", {}).get("extra", {}).get("sampled_contig", "")
    if not sampled_contig:
        return calculated_seq

    # Exact task-config lookup (round-1 user jsons key tasks directly; round>=2
    # keys are '<parent>[_<template>]' as written by batch_align_update).
    cfg = rfd_config.get(task_key)
    if not isinstance(cfg, dict):
        print(f"  > [WARNING] Task key not in rfd3 config: {task_key}")
        return calculated_seq
    input_pdb = cfg.get('input') or cfg.get('input_pdb') or ''
    if not input_pdb:
        return calculated_seq

    input_pdb_full = input_pdb if os.path.isabs(input_pdb) else os.path.join(os.path.dirname(rfd3_json_path), input_pdb)
    if not os.path.exists(input_pdb_full):
        print(f"  > [WARNING] RFD3 Input PDB not found: {input_pdb_full}")
        return calculated_seq

    print(f"  > Applying RFdiffusion constraints from: {os.path.basename(target_json)}")

    binder_def = sampled_contig.split('/0')[0]
    parts = binder_def.split(',')

    final_seq_list = list(calculated_seq)
    curr_pos = 0
    fixed_cnt = 0

    for p in parts:
        p = p.strip()
        if not p:
            continue

        match = re.match(r'^([A-Za-z])(\d+)(?:-(\d+))?$', p)
        if match:
            chain = match.group(1)
            start = int(match.group(2))
            end = int(match.group(3)) if match.group(3) else start

            for r_idx in range(start, end + 1):
                if curr_pos < len(final_seq_list):
                    fixed_aa = get_residue_from_input_pdb(input_pdb_full, chain, r_idx)
                    if fixed_aa != 'X':
                        final_seq_list[curr_pos] = fixed_aa
                        fixed_cnt += 1
                curr_pos += 1
        elif p.isdigit():
            curr_pos += int(p)

    print(f"  > RFD3 Constraints: Fixed {fixed_cnt} residues.")
    return "".join(final_seq_list)


def main():
    parser = argparse.ArgumentParser(description="Generate sequence masks based on PDB quality and constraints.")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing input PDB files.")
    parser.add_argument("--output_file", type=str, required=True, help="Output JSON file path.")
    parser.add_argument("--mask_ratio", type=float, default=0.30, help="Fraction of lowest scoring residues to mask.")
    parser.add_argument("--avg_limit", type=float, default=90.0, help="Avg pLDDT threshold to skip masking entirely.")
    parser.add_argument("--plddt_type", type=str, choices=['ca', 'full'], default='ca',
                        help="Calculation method for pLDDT: 'ca' (CA atom only) or 'full' (all-atom average).")
    parser.add_argument("--sub_pool_limit", type=float, default=90.0, help="pLDDT threshold for identifying mask candidates.")
    parser.add_argument("--chain", type=str, default="A", help="Target chain ID.")

    parser.add_argument("--registry", type=str, help="Path to registry.csv (exact ancestor lookup).")
    parser.add_argument("--project-out-dir", type=str, help="Project output dir (contains roundN/).")
    parser.add_argument("--fixed-scope", type=str, choices=['self', 'first', 'parent', 'none'],
                        default="none", help="Which ancestor's backbone json fixes residues.")
    parser.add_argument("--rfd3_json", type=str, help="RFdiffusion config JSON path (round1 inputs or roundN/rfd3_roundN.json).")
    parser.add_argument("--enforce_original_fixed", action="store_true",
                        help="[deprecated] alias for --fixed-scope self")

    args = parser.parse_args()

    fixed_scope = args.fixed_scope
    if args.enforce_original_fixed and fixed_scope == "none":
        print("[WARN] --enforce_original_fixed is deprecated; use --fixed-scope self")
        fixed_scope = "self"

    registry = None
    if fixed_scope != "none" or args.rfd3_json:
        if not args.registry or not os.path.exists(args.registry):
            print("[ERROR] --registry is required for constraint application")
            sys.exit(1)
        if not args.project_out_dir:
            print("[ERROR] --project-out-dir is required for constraint application")
            sys.exit(1)
        registry = Registry(args.project_out_dir)
        registry.reload()

    pdb_files = glob.glob(os.path.join(args.input_dir, '*.pdb'))
    if not pdb_files:
        print(f"No PDB files found in {args.input_dir}", file=sys.stderr)
        with open(args.output_file, 'w') as f:
            json.dump([], f)
        sys.exit(0)

    results = []
    saved_count = 0
    skipped_count = 0

    print(f"Processing {len(pdb_files)} PDBs in {args.input_dir}...")

    for pdb_path in sorted(pdb_files):
        filename = os.path.basename(pdb_path)
        sample_id = os.path.splitext(filename)[0]

        print(f"Processing: {filename}")

        residues = parse_pdb_chain(pdb_path, target_chain=args.chain, plddt_type=args.plddt_type)
        if not residues:
            print(f"  > [WARNING] Chain {args.chain} not found or empty.")
            skipped_count += 1
            continue

        original_seq = "".join(r['aa'] for r in residues)
        masked_seq = process_sequence_logic(residues, args.mask_ratio, args.avg_limit, args.sub_pool_limit)

        if masked_seq:
            # --fixed-scope none disables BOTH constraint branches (matches the
            # original --enforce_original_fixed gating of backbone + rfd3).
            if registry is not None and fixed_scope != "none":
                row = registry.get_molecule(sample_id)
                if row is None:
                    print(f"  > [WARNING] molecule not in registry: {sample_id}")
                else:
                    is_rfd3 = 'rfd3' in (row.get('backbone_tool') or '')
                    if is_rfd3 and args.rfd3_json and os.path.exists(args.rfd3_json):
                        masked_seq = apply_rfd3_constraints(masked_seq, row,
                                                            args.project_out_dir, args.rfd3_json)
                    else:
                        ancestor = resolve_ancestor_row(registry, sample_id, fixed_scope)
                        if ancestor is None:
                            print(f"  > [WARNING] no ancestor row for scope {fixed_scope}: {sample_id}")
                        else:
                            json_path = os.path.join(
                                args.project_out_dir,
                                "round{0}".format(ancestor.get("round")),
                                "backbone_json",
                                "{0}.json".format(ancestor.get("backbone_job")),
                            )
                            masked_seq = apply_backbone_constraints(masked_seq, json_path, args.chain)

            if masked_seq == original_seq:
                print(f"  > Masked sequence equals original, skipping: {sample_id}")
                skipped_count += 1
                continue

            results.append({"id": sample_id, "pattern": masked_seq})
            saved_count += 1
        else:
            skipped_count += 1

    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nCompleted. Total: {len(pdb_files)} | Saved: {saved_count} | Skipped: {skipped_count}")
    print(f"Output saved to: {args.output_file}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Select top-N sequences from ESM CSVs and emit Protenix prediction JSONs.

Mirror of the AF3 generator (see its docstring): the Protenix job name IS the
molecule id, assigned exactly once and recorded in ``pred_manifest.json``;
re-runs reuse existing rows (same esm_id -> same molecule id) and skip json/MSA
regeneration. Per-molecule MSA dirs live under ``top{count}_json/pep_msa/<id>/``
and are referenced by absolute path - never moved or renamed.
"""

import argparse
import copy
import json
import os
import random
import re
import sys
from datetime import datetime

import pandas as pd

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
from core import naming  # noqa: E402

SAMPLE_SUFFIX_RE = re.compile(r"^(?P<stem>.+)_sample_(?P<idx>\d+)$")


class ResolutionError(RuntimeError):
    pass


def load_parent_lookup(plan_path, rfd3_parent_map_path, round_no):
    """job -> parent_id map from the backbone plan (and the rfd3 parent map)."""
    job_to_parent = {}
    plan = mf.read_json(plan_path, default=None)
    if plan:
        for item in plan.get("parents", []):
            for job in item.get("jobs", []):
                job_to_parent[job] = item["parent_id"]
    rfd3_map = mf.read_json(rfd3_parent_map_path, default=None) if rfd3_parent_map_path else None
    if rfd3_map:
        for key, parent in (rfd3_map.get("map", rfd3_map) or {}).items():
            job_to_parent[key] = parent
    return job_to_parent


def resolve_parent(pdb_stem, backbone_job, job_to_parent, is_rfd3, round_no):
    if is_rfd3:
        if backbone_job in job_to_parent:
            return job_to_parent[backbone_job]
        if round_no == 1:
            return backbone_job
        raise ResolutionError(
            "rfd3 job {0} (round {1}) not found in the rfd3 parent map".format(
                backbone_job, round_no))
    parent = job_to_parent.get(backbone_job)
    if not parent:
        raise ResolutionError(
            "backbone job {0} (stem {1}) not found in backbone_plan jobs".format(
                backbone_job, pdb_stem))
    return parent


class StemIndex(object):
    """pdb_stem -> manifest entry (merged across manifest_*.json files)."""

    def __init__(self, backbone_pdb_dir):
        self.by_stem, self.headers = mf.read_manifests(backbone_pdb_dir)
        self.tool_by_stem = {}
        for header in self.headers:
            tool = header.get("tool") or ""
            for entry in header.get("entries", []):
                stem = entry.get("pdb_stem")
                if stem:
                    self.tool_by_stem[stem] = tool


def process_and_filter_sequences(args):
    """Filters sequences by length and score, then generates Protenix input JSONs and MSAs."""
    input_root = args.input_dir
    template_path = args.template
    output_dir = args.output_dir
    target_count = args.count
    round_no = args.round

    log_file = 'allocation_log.txt'
    summary_csv = 'summary_generated_sequences.csv'

    pep_msa_root = os.path.join(output_dir, "pep_msa")

    seen_sequences = set()
    all_selected_data = []
    log_buffer = []

    def logger(msg):
        print(msg)
        log_buffer.append(str(msg))

    logger(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger(f"Input: {input_root} | Template: {template_path} | Target: {target_count}")

    if not os.path.exists(input_root):
        logger(f"Error: Input dir not found: {input_root}")
        sys.exit(1)
    if not os.path.exists(template_path):
        logger(f"Error: Template not found: {template_path}")
        sys.exit(1)

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    if not os.path.exists(pep_msa_root):
        os.makedirs(pep_msa_root)

    try:
        with open(template_path, 'r', encoding='utf-8') as f:
            template_data_raw = json.load(f)

            if not isinstance(template_data_raw, list) or len(template_data_raw) == 0:
                logger("Error: Template expected to be a list (Protenix format).")
                sys.exit(1)

            template_data = template_data_raw[0]

            if "sequences" in template_data:
                for idx, seq_item in enumerate(template_data["sequences"]):
                    if "proteinChain" in seq_item:
                        chain_data = seq_item["proteinChain"]
                        if "msa" in chain_data and "precomputed_msa_dir" in chain_data["msa"]:
                            msa_path = chain_data["msa"]["precomputed_msa_dir"]
                            if not os.path.exists(msa_path):
                                logger(f"[Fatal Error] MSA path not found for chain index {idx}: {msa_path}")
                                sys.exit(1)
    except Exception as e:
        logger(f"Template error: {e}")
        sys.exit(1)

    # ---- exact lookup tables -------------------------------------------------
    manifests = StemIndex(args.backbone_manifest)
    job_to_parent = load_parent_lookup(args.backbone_plan, args.rfd3_parent_map, round_no)
    logger("Backbone manifests: {0} entries | plan jobs: {1}".format(
        len(manifests.by_stem), len(job_to_parent)))

    round_dir = os.path.dirname(os.path.abspath(output_dir.rstrip(os.sep)))
    manifest_path = os.path.join(round_dir, "pred_manifest.json")
    existing_payload = mf.read_json(manifest_path, default=None) or {}
    existing_rows = {row["esm_id"]: row for row in existing_payload.get("entries", [])
                     if row.get("esm_id")}
    used_serials = set()
    for row in existing_rows.values():
        try:
            used_serials.add(int(row.get("serial")))
        except (TypeError, ValueError):
            continue
    next_serial = (max(used_serials) + 1) if used_serials else 1
    logger("Existing pred manifest rows: {0} (next serial {1})".format(
        len(existing_rows), next_serial))

    parsed_entries = list(existing_payload.get("entries", []))
    parsed_by_esm = existing_rows

    subdir_map = {}
    total_csvs = 0
    for root, _, files in os.walk(input_root):
        csvs = [os.path.join(root, f) for f in files if f.endswith('.csv')]
        if csvs:
            subdir_map[root] = csvs
            total_csvs += len(csvs)

    if total_csvs == 0:
        logger("No CSV files found.")
        sys.exit(0)

    subdir_quotas = {}
    allocated_sum = 0
    for subdir, files in subdir_map.items():
        quota = int((len(files) / total_csvs) * target_count)
        subdir_quotas[subdir] = quota
        allocated_sum += quota

    remainder = target_count - allocated_sum
    if remainder > 0:
        sorted_subdirs = sorted(subdir_map.keys(), key=lambda k: len(subdir_map[k]), reverse=True)
        for i in range(remainder):
            subdir_quotas[sorted_subdirs[i % len(sorted_subdirs)]] += 1

    saved_count = 0
    skipped_dupes = 0
    reused_count = 0

    for subdir, files in subdir_map.items():
        dir_quota = subdir_quotas[subdir]
        if dir_quota <= 0:
            continue

        candidates_by_len = {}
        total_candidates_in_subdir = 0

        for csv_path in files:
            try:
                df = pd.read_csv(csv_path)
                df.columns = [c.lower() for c in df.columns]

                score_col = 'log_likelihood' if 'log_likelihood' in df.columns else 'score'
                if score_col not in df.columns or 'sequence' not in df.columns:
                    continue

                if 'id' not in df.columns:
                    logger(f"[Fatal] CSV without 'id' column: {csv_path}")
                    sys.exit(1)

                df = df.dropna(subset=['sequence', score_col])

                for idx, row in df.iterrows():
                    seq = str(row['sequence']).strip()
                    if not seq:
                        continue

                    seq_len = len(seq)
                    item = {
                        'id': str(row['id']),
                        'sequence': seq,
                        'score': float(row[score_col]),
                        'source': subdir,
                    }

                    if seq_len not in candidates_by_len:
                        candidates_by_len[seq_len] = []

                    candidates_by_len[seq_len].append(item)
                    total_candidates_in_subdir += 1
            except Exception:
                pass

        if total_candidates_in_subdir == 0:
            continue

        len_quotas = {}
        len_allocated_sum = 0
        sorted_lengths = sorted(candidates_by_len.keys())

        for slen in sorted_lengths:
            count_at_len = len(candidates_by_len[slen])
            l_quota = int((count_at_len / total_candidates_in_subdir) * dir_quota)
            len_quotas[slen] = l_quota
            len_allocated_sum += l_quota

        len_remainder = dir_quota - len_allocated_sum
        if len_remainder > 0:
            lengths_by_pop = sorted(candidates_by_len.keys(), key=lambda k: len(candidates_by_len[k]), reverse=True)
            for i in range(len_remainder):
                len_quotas[lengths_by_pop[i % len(lengths_by_pop)]] += 1

        local_final_candidates = []

        for slen, count_needed in len_quotas.items():
            if count_needed <= 0:
                continue

            items = candidates_by_len[slen]
            items.sort(key=lambda x: x['score'], reverse=True)

            picked_for_this_len = 0
            for item in items:
                if picked_for_this_len >= count_needed:
                    break

                if item['sequence'] in seen_sequences:
                    skipped_dupes += 1
                    continue

                seen_sequences.add(item['sequence'])
                local_final_candidates.append(item)
                picked_for_this_len += 1

        for item in local_final_candidates:
            sequence = item['sequence']
            esm_id = item['id']

            match = SAMPLE_SUFFIX_RE.match(esm_id)
            if not match:
                logger("[Fatal] esm id does not follow '<stem>_sample_<i>': {0}".format(esm_id))
                sys.exit(1)
            pdb_stem = match.group("stem")

            entry = manifests.by_stem.get(pdb_stem)
            if entry is None:
                logger("[Fatal] pdb_stem not in any backbone manifest: {0}".format(pdb_stem))
                sys.exit(1)
            backbone_job = entry.get("backbone_job", "")
            is_rfd3 = manifests.tool_by_stem.get(pdb_stem, "") == "rfd3"
            parent_id = resolve_parent(pdb_stem, backbone_job, job_to_parent, is_rfd3, round_no)

            existing = parsed_by_esm.get(esm_id)
            if existing:
                molecule_id = existing["molecule_id"]
                reused_count += 1
            else:
                molecule_id = naming.make_molecule_id(parent_id, round_no, next_serial,
                                                      args.serial_width)
                next_serial += 1

            out_path = os.path.join(output_dir, "{0}.json".format(molecule_id))
            if not os.path.exists(out_path):
                msa_folder_path = os.path.join(pep_msa_root, molecule_id)
                os.makedirs(msa_folder_path, exist_ok=True)
                msa_abs_path = os.path.abspath(msa_folder_path)
                a3m_content = f">query\n{sequence}\n"
                try:
                    with open(os.path.join(msa_folder_path, "non_pairing.a3m"), 'w', encoding='utf-8') as f:
                        f.write(a3m_content)
                    with open(os.path.join(msa_folder_path, "pairing.a3m"), 'w', encoding='utf-8') as f:
                        f.write(a3m_content)
                except Exception as e:
                    logger(f"MSA creation failed for {molecule_id}: {e}")
                    continue

                new_json_entry = copy.deepcopy(template_data)
                new_json_entry['name'] = molecule_id
                new_json_entry["sequences"].insert(0, {
                    "proteinChain": {
                        "sequence": sequence,
                        "count": 1,
                        "msa": {
                            "precomputed_msa_dir": msa_abs_path,
                            "pairing_db": "uniref100",
                        },
                    }
                })
                try:
                    mf.write_json_atomic(out_path, [new_json_entry])
                except Exception as e:
                    logger(f"Save failed: {e}")
                    continue

            if not existing:
                parsed_entries.append({
                    "order": len(parsed_entries) + 1,
                    "molecule_id": molecule_id,
                    "parent_id": parent_id,
                    "round": round_no,
                    "serial": next_serial - 1,
                    "backbone_job": backbone_job,
                    "backbone_folder": entry.get("folder", ""),
                    "backbone_tool": manifests.tool_by_stem.get(pdb_stem, ""),
                    "pdb_stem": pdb_stem,
                    "pdb": entry.get("pdb", ""),
                    "esm_id": esm_id,
                    "score": item['score'],
                    "sequence": sequence,
                    "json": os.path.relpath(os.path.abspath(out_path),
                                            args.project_out_dir) if args.project_out_dir
                            else os.path.abspath(out_path),
                })
                parsed_by_esm[esm_id] = parsed_entries[-1]
            saved_count += 1
            item['generated_name'] = molecule_id
            all_selected_data.append(item)

            payload = {
                "format": "pepminer/pred-manifest-v1",
                "round": round_no,
                "tool": "px",
                "entries": parsed_entries,
            }
            mf.write_json_atomic(manifest_path, payload)

    logger("Pred manifest: {0} rows ({1} reused this run): {2}".format(
        len(parsed_entries), reused_count, manifest_path))

    if all_selected_data:
        try:
            df_final = pd.DataFrame(all_selected_data)
            cols = ['generated_name', 'id', 'score', 'sequence', 'source']
            exist_cols = [c for c in cols if c in df_final.columns]
            df_final = df_final[exist_cols]

            df_final.to_csv(
                os.path.join(output_dir, summary_csv),
                index=False, encoding='utf-8-sig'
            )
        except Exception:
            pass

    try:
        with open(os.path.join(output_dir, log_file), 'w') as f:
            f.write('\n'.join(log_buffer))
    except Exception:
        pass

    logger(f"Done. Target: {target_count}, Generated: {saved_count}, Global Dupes Skipped: {skipped_dupes}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Protenix JSONs/MSAs (stable molecule ids)")
    parser.add_argument('--input_dir', required=True, help="Root dir of CSVs")
    parser.add_argument('--template', required=True, help="Template JSON path (Protenix list format)")
    parser.add_argument('--output_dir', required=True, help="Output directory")
    parser.add_argument('--count', type=int, default=20000, help="Total sequences to generate")
    parser.add_argument('--round', type=int, required=True)
    parser.add_argument('--backbone-plan', required=True, help="round{N}/backbone_plan.json")
    parser.add_argument('--backbone-manifest', required=True, help="round{N}/backbone_pdb (dir)")
    parser.add_argument('--rfd3-parent-map', default=None, help="task key -> parent map (round>=2)")
    parser.add_argument('--project-out-dir', default=None, help="For project-relative manifest paths")
    parser.add_argument('--serial-width', type=int, default=naming.DEFAULT_SERIAL_WIDTH)

    args = parser.parse_args()
    process_and_filter_sequences(args)

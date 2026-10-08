#!/usr/bin/env python3
"""Generate Protenix backbone input JSONs for one parent segment.

Naming (see ``core/naming.py``): jobs are ``<parent>_b<NN>`` - 1-based, fixed
width, deterministic per batch index. Re-running fills only the missing indices
and never renumbers existing jobs. The per-job ``pep_msa/<job>/`` folder is
created only when its json is actually written (the old code created MSA
folders before the existence check, leaving orphan folders behind).
"""

import argparse
import copy
import json
import os
import random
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

from core import manifest as mf  # noqa: E402
from core import naming  # noqa: E402


def generate_random_sequence(pattern_str):
    """Replaces X{min-max} with random length X strings."""
    def replacer(match):
        min_val, max_val = int(match.group(1)), int(match.group(2))
        return "X" * random.randint(min_val, max_val)

    return re.sub(r"X\{(\d+)-(\d+)\}", replacer, pattern_str)


def _load_template(input_filename, msa_dir):
    """Load the template and normalise it to Protenix style."""
    with open(input_filename, "r", encoding="utf-8") as handle:
        base_data_raw = json.load(handle)
    if isinstance(base_data_raw, dict):
        px_sequences = []
        for item in base_data_raw.get("sequences", []):
            if "protein" in item:
                prot = item["protein"]
                px_seq = {
                    "proteinChain": {
                        "sequence": prot["sequence"],
                        "count": 1,
                    }
                }
                if msa_dir:
                    chain_id = prot.get("id")
                    msa_path = os.path.join(msa_dir, str(chain_id))
                    if os.path.exists(msa_path):
                        px_seq["proteinChain"]["msa"] = {
                            "precomputed_msa_dir": os.path.abspath(msa_path),
                            "pairing_db": "uniref100",
                        }
                px_sequences.append(px_seq)
        return {"sequences": px_sequences}
    return base_data_raw[0] if base_data_raw else {}


def _existing_sequences(output_dir, parent_segment, batch_width):
    sequences = set()
    if not os.path.isdir(output_dir):
        return sequences
    for name in os.listdir(output_dir):
        if not name.endswith(".json"):
            continue
        stem = name[:-len(".json")]
        split = naming.split_backbone_job(stem, batch_width)
        if not split or split[0] != parent_segment:
            continue
        try:
            with open(os.path.join(output_dir, name), "r", encoding="utf-8") as handle:
                data = json.load(handle)
            if isinstance(data, list):
                data = data[0] if data else {}
            for seq_obj in data.get("sequences", []):
                protein = seq_obj.get("protein") or seq_obj.get("proteinChain") or {}
                if protein.get("sequence"):
                    sequences.add(protein.get("sequence"))
                    break
        except Exception:
            continue
    return sequences


def generate_json_files(input_filename, output_dir, parent_segment, pattern,
                        requested_count, batch_width, batch_start=1, msa_dir=None):
    target_count = naming.effective_job_count(pattern, requested_count)
    if requested_count > target_count:
        print("Notice: Requested {0} files, but only {1} unique combinations exist.".format(
            requested_count, target_count))

    print("Config: Parent='{0}', Target={1}, Pattern='{2}'".format(
        parent_segment, target_count, pattern))
    if msa_dir:
        print("Config: MSA Directory (Template)='{0}'".format(msa_dir))

    if not os.path.exists(input_filename):
        print("Error: '{0}' not found.".format(input_filename))
        sys.exit(1)

    try:
        base_data = _load_template(input_filename, msa_dir)
    except Exception as exc:
        print("Error loading template: {0}".format(exc))
        sys.exit(1)

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    jobs = [naming.make_backbone_job(parent_segment, k, batch_width)
            for k in range(int(batch_start), int(batch_start) + target_count)]
    generated_sequences = _existing_sequences(output_dir, parent_segment, batch_width)

    generated = 0
    skipped = 0
    for job in jobs:
        output_path = os.path.join(output_dir, "{0}.json".format(job))
        if os.path.exists(output_path):
            skipped += 1
            continue

        sequence_a = None
        for _attempt in range(1000):
            candidate = generate_random_sequence(pattern)
            if candidate not in generated_sequences:
                sequence_a = candidate
                break
        if sequence_a is None:
            print("Warning: could not draw a unique sequence for {0}; stopping.".format(job))
            break
        generated_sequences.add(sequence_a)

        # Per-job MSA (created only together with its json)
        msa_folder = os.path.join(output_dir, "pep_msa", job)
        os.makedirs(msa_folder, exist_ok=True)
        msa_abs = os.path.abspath(msa_folder)
        a3m_content = ">query\n{0}".format(sequence_a)
        with open(os.path.join(msa_folder, "non_pairing.a3m"), "w", encoding="utf-8") as handle:
            handle.write(a3m_content)
        with open(os.path.join(msa_folder, "pairing.a3m"), "w", encoding="utf-8") as handle:
            handle.write(a3m_content)

        current_entry = copy.deepcopy(base_data)
        current_entry["name"] = job
        current_entry.setdefault("sequences", []).insert(0, {
            "proteinChain": {
                "sequence": sequence_a,
                "count": 1,
                "msa": {
                    "precomputed_msa_dir": msa_abs,
                    "pairing_db": "uniref100",
                },
            }
        })
        mf.write_json_atomic(output_path, [current_entry])
        generated += 1
        print("[{0}/{1}] Generated: {2}.json -> MSA: pep_msa/{2}/".format(
            generated, target_count, job))

    print("\nCompleted! Generated {0} new files ({1} already existed).".format(generated, skipped))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", type=str, required=True)
    parser.add_argument("--parent-segment", "--identifier", dest="parent_segment",
                        type=str, required=True)
    parser.add_argument("--pattern", "-p", type=str, required=True)
    parser.add_argument("--count", "-n", type=int, default=5)
    parser.add_argument("--output", "-o", type=str, default="json")
    parser.add_argument("--batch-start", type=int, default=1)
    parser.add_argument("--batch-width", type=int, default=2)
    parser.add_argument("--msa-dir", type=str, default=None)

    args = parser.parse_args()

    generate_json_files(
        input_filename=args.input,
        output_dir=args.output,
        parent_segment=args.parent_segment,
        pattern=args.pattern,
        requested_count=args.count,
        batch_width=args.batch_width,
        batch_start=args.batch_start,
        msa_dir=args.msa_dir,
    )

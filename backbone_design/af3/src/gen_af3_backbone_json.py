#!/usr/bin/env python3
"""Generate AF3 backbone input JSONs for one parent segment.

Naming (see ``core/naming.py``): jobs are ``<parent>_b<NN>`` - 1-based, fixed
width, deterministic per batch index. Re-running fills only the missing indices
and never renumbers existing jobs (the old ``<identifier>_<counter>`` scheme
incremented the counter before the existence check, which left holes that could
never be filled).

Chain-A sequences of already-generated jobs for the same parent are re-read so
that refills after a partial run stay unique against them.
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


def _existing_sequences(output_dir, parent_segment, batch_width):
    """Chain-A sequences of jobs already generated for this parent (for dedup)."""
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
                if protein.get("id") == "A" or protein.get("id") is None:
                    sequences.add(protein.get("sequence", ""))
                    break
        except Exception:
            continue
    return sequences


def generate_json_files(input_filename, output_dir, parent_segment, pattern,
                        requested_count, seed_count, batch_width, batch_start=1,
                        msa_dir=None):
    target_count = naming.effective_job_count(pattern, requested_count)
    if requested_count > target_count:
        print("Notice: Requested {0} files, but only {1} unique combinations exist.".format(
            requested_count, target_count))

    print("Config: Parent='{0}', Target={1}, Seeds={2}, Pattern='{3}'".format(
        parent_segment, target_count, seed_count, pattern))

    if not os.path.exists(input_filename):
        print("Error: '{0}' not found.".format(input_filename))
        sys.exit(1)

    try:
        with open(input_filename, "r", encoding="utf-8") as handle:
            base_data = json.load(handle)
    except Exception as exc:
        print("Error: Invalid JSON file '{0}': {1}".format(input_filename, exc))
        sys.exit(1)

    if "sequences" in base_data:
        for item in base_data["sequences"]:
            if item.get("protein", {}).get("id") == "A":
                print("Error: Chain A already exists in '{0}'.".format(input_filename))
                sys.exit(1)

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    jobs = [naming.make_backbone_job(parent_segment, k, batch_width)
            for k in range(int(batch_start), int(batch_start) + target_count)]
    generated_sequences = _existing_sequences(output_dir, parent_segment, batch_width)

    generated = 0
    skipped = 0
    max_seed = (2 ** 32) - 1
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

        current_data = copy.deepcopy(base_data)
        current_data["name"] = job
        current_data["modelSeeds"] = [random.randint(0, max_seed) for _ in range(seed_count)]
        current_data.setdefault("sequences", []).append({
            "protein": {
                "id": "A",
                "sequence": sequence_a,
                "pairedMsa": "",
                "unpairedMsa": "",
            }
        })
        mf.write_json_atomic(output_path, current_data)
        generated += 1
        print("[{0}/{1}] Generated: {2}.json".format(generated, target_count, job))

    print("\nCompleted! Generated {0} new files ({1} already existed).".format(generated, skipped))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", type=str, required=True)
    parser.add_argument("--parent-segment", "--identifier", dest="parent_segment",
                        type=str, required=True)
    parser.add_argument("--pattern", "-p", type=str, required=True)
    parser.add_argument("--count", "-n", type=int, default=5)
    parser.add_argument("--output", "-o", type=str, default="json")
    parser.add_argument("--seed_count", "-sc", type=int, default=200)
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
        seed_count=args.seed_count,
        batch_width=args.batch_width,
        batch_start=args.batch_start,
        msa_dir=args.msa_dir,
    )

#!/usr/bin/env python3
"""Verify a finished (or in-progress) run: are the outputs sound and sane?

Read-only. Walks a project output dir and checks, per round:

* run marker / registry integrity, id grammar, exact ancestry links
* pred_manifest  <->  json files  <->  registry  <->  iptm results  <->  pdb_next
  <->  next-round patterns  (same molecule id end to end)
* backbone plan / manifests / backbone_jobs.csv coverage
* cleanup state matches the configured tier (never-read files gone,
  guard files and re-filter inputs kept)
* no unexpected legacy file names anywhere
* lineage report renders; key metrics printed for eyeballing
  (ipTM distribution, ESM score range, binder lengths inside the pattern range)

    python3 scripts/verify_run.py --project-out-dir runs/my_run \
        --config config/my_config.yaml

Exit code 0 = no FAIL (WARN is informational), 1 = at least one FAIL.
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

from core import naming  # noqa: E402
from core.registry import Registry  # noqa: E402

LEGACY_NAME_RE = re.compile(r"^(pred_\d+|R\d+_\d+)(\.|$)")
STANDARD_AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")
AF3_HEAVY_FILES = ("_data.json", "_confidences.json")
PRED_KEEP_SUFFIXES = ("_model.cif", "_summary_confidences.json", "_ranking_scores.csv")


def read_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as handle:
        return json.load(handle)


def pattern_length_range(pattern):
    """(min_len, max_len) a pattern can yield."""
    ranges = re.findall(r"X\{(\d+)-(\d+)\}", pattern)
    fixed = len(re.sub(r"X\{\d+-\d+\}", "", pattern).replace("X", ""))
    plain_x = pattern.count("X") - len(ranges)   # each X{a-b} match contains exactly one 'X'
    lo = fixed + plain_x + sum(int(a) for a, _b in ranges)
    hi = fixed + plain_x + sum(int(b) for _a, b in ranges)
    return lo, hi


class Report(object):
    def __init__(self):
        self.rows = []

    def check(self, name, ok, detail="", warn_only=False):
        status = "PASS" if ok else ("WARN" if warn_only else "FAIL")
        self.rows.append((status, name, detail))
        return ok

    def summary(self):
        fails = sum(1 for r in self.rows if r[0] == "FAIL")
        warns = sum(1 for r in self.rows if r[0] == "WARN")
        for status, name, detail in self.rows:
            line = "[{0}] {1}".format(status, name)
            if detail:
                line += "  -- " + detail
            print(line)
        print("\n{0} checks: {1} FAIL, {2} WARN, {3} PASS".format(
            len(self.rows), fails, warns, len(self.rows) - fails - warns))
        return fails


def load_config(path):
    if not path:
        return {}
    try:
        import yaml
        with open(path) as handle:
            return yaml.safe_load(handle) or {}
    except Exception:
        return {}


def verify(project, config, report):
    project = os.path.abspath(project)
    marker = read_json(os.path.join(project, ".pepminer_run.json"))
    report.check("run marker present and valid",
                 bool(marker) and marker.get("format") == "pepminer-run-v2",
                 "run_id={0}".format((marker or {}).get("run_id", "?")))

    registry = Registry(project)
    problems = registry.validate(strict=True)
    report.check("registry validates (grammar + ancestry)",
                 not problems, "; ".join(problems[:4]) if problems else "{0} molecules, {1} jobs".format(
                     len(registry.molecules), len(registry.jobs)))

    tier = ((config.get("storage") or {}).get("cleanup") or {}).get("tier", "standard")
    cleanup_on = ((config.get("storage") or {}).get("cleanup") or {}).get("enabled", True)
    report.check("cleanup tier known", tier in ("minimal", "standard", "aggressive"), "tier={0}".format(tier))

    # round-1 pattern length window (for sanity of sequences)
    lo = hi = None
    patterns_path = (config.get("inputs") or {}).get("patterns")
    if patterns_path:
        abs_patterns = patterns_path if os.path.isabs(patterns_path) else os.path.join(
            os.path.dirname(_HERE), patterns_path)
        patterns = read_json(abs_patterns)
        if patterns:
            ranges = [pattern_length_range(p["pattern"]) for p in patterns]
            lo = min(r[0] for r in ranges)
            hi = max(r[1] for r in ranges)

    rounds = sorted(int(d[len("round"):]) for d in os.listdir(project)
                    if d.startswith("round") and d[len("round"):].isdigit())
    report.check("at least one round directory", bool(rounds), "rounds={0}".format(rounds))

    seq_lengths = []
    legacy_hits = []
    for rnd in rounds:
        rd = os.path.join(project, "round{0}".format(rnd))
        _verify_round(rd, rnd, project, registry, tier, cleanup_on, report,
                      seq_lengths, legacy_hits)

    report.check("no legacy (pre-redesign) file names",
                 not legacy_hits, "e.g. {0}".format(legacy_hits[:5]) if legacy_hits else "clean")

    bad_seqs = [m for m, row in registry.molecules.items()
                if row.get("sequence") and not STANDARD_AA_RE.match(row["sequence"])]
    report.check("all registered sequences are standard amino acids",
                 not bad_seqs, "e.g. {0}".format(bad_seqs[:3]) if bad_seqs else "ok", warn_only=True)

    if lo is not None and seq_lengths:
        in_range = [l for l in seq_lengths if lo <= l <= hi]
        report.check("binder lengths inside the round-1 pattern window [{0},{1}]".format(lo, hi),
                     len(in_range) == len(seq_lengths),
                     "out of range: {0}".format(sorted(set(seq_lengths) - set(range(lo, hi + 1)))[:5])
                     if len(in_range) != len(seq_lengths) else "{0} sequences".format(len(seq_lengths)),
                     warn_only=True)

    # lineage report renders
    try:
        proc = subprocess.run([sys.executable, os.path.join(_HERE, "lineage_report.py"),
                               "--project-out-dir", project, "--stdout"],
                              capture_output=True, text=True)
        report.check("lineage report renders", proc.returncode == 0,
                     proc.stderr.strip()[:120] if proc.returncode else "ok")
    except Exception as exc:
        report.check("lineage report renders", False, str(exc))

    _print_metrics(registry, rounds)


def _verify_round(rd, rnd, project, registry, tier, cleanup_on, report, seq_lengths, legacy_hits):
    prefix = "R{0}".format(rnd)
    manifest = read_json(os.path.join(rd, "pred_manifest.json"))
    if not manifest:
        if os.path.exists(os.path.join(rd, "iptm_results.csv")):
            report.check("{0}: pred_manifest present".format(prefix), False,
                         "iptm_results.csv exists but pred_manifest.json missing")
        return

    entries = manifest.get("entries", [])
    report.check("{0}: pred_manifest has entries".format(prefix), bool(entries),
                 "{0} molecules".format(len(entries)))

    # json names == molecule ids, parents match the backbone plan
    job_to_parent = {}
    plan = read_json(os.path.join(rd, "backbone_plan.json")) or {}
    for item in plan.get("parents", []):
        for job in item.get("jobs", []):
            job_to_parent[job] = item["parent_id"]
    parent_map = read_json(os.path.join(rd, "rfd3_parent_map.json")) or {}
    job_to_parent.update(parent_map.get("map", {}))

    json_dir = None
    for name in sorted(os.listdir(rd)):
        if name.startswith("top") and name.endswith("_json") and os.path.isdir(os.path.join(rd, name)):
            json_dir = os.path.join(rd, name)
            break

    missing_json, mismatched, wrong_parent = [], [], []
    for entry in entries:
        mid = entry["molecule_id"]
        path = os.path.join(json_dir, mid + ".json") if json_dir else None
        if not path or not os.path.exists(path):
            missing_json.append(mid)
        else:
            payload = read_json(path)
            if (payload or {}).get("name") != mid:
                mismatched.append(mid)
        job = entry.get("backbone_job", "")
        expected_parent = job_to_parent.get(job)
        if expected_parent is None and rnd >= 1 and entry.get("backbone_tool") == "rfd3" and rnd == 1:
            expected_parent = job  # round-1 rfd3: task key is the parent
        if expected_parent is not None and entry.get("parent_id") != expected_parent:
            wrong_parent.append((mid, entry.get("parent_id"), expected_parent))
    report.check("{0}: prediction json name == molecule id".format(prefix),
                 not missing_json and not mismatched,
                 "missing={0} mismatched={1}".format(missing_json[:3], mismatched[:3]) if (missing_json or mismatched) else "ok")
    report.check("{0}: parent_id matches backbone plan".format(prefix),
                 not wrong_parent, "e.g. {0}".format(wrong_parent[:2]) if wrong_parent else "ok")

    # registry coverage + lengths
    unregistered, round_lengths = [], []
    for entry in entries:
        row = registry.get_molecule(entry["molecule_id"])
        if row is None:
            unregistered.append(entry["molecule_id"])
        elif row.get("sequence"):
            round_lengths.append(len(row["sequence"]))
            seq_lengths.append(len(row["sequence"]))
    report.check("{0}: every molecule is in the registry".format(prefix),
                 not unregistered, "missing {0}".format(unregistered[:3]) if unregistered else "ok")

    # iptm chain
    res_csv = os.path.join(rd, "iptm_results.csv")
    out_map = read_json(os.path.join(rd, "iptm_output_map.json")) or {}
    if os.path.exists(res_csv):
        iptm_values = []
        missing_map = []
        with open(res_csv) as handle:
            for row in csv.DictReader(handle):
                iptm_values.append(float(row.get("iptm") or row.get("max_iptm") or 0))
                if str(row.get("id")) not in out_map:
                    missing_map.append(row.get("id"))
        report.check("{0}: iptm ids covered by output map".format(prefix),
                     not missing_map, "missing {0}".format(missing_map[:3]) if missing_map else "ok")
        if iptm_values:
            report.check("{0}: ipTM values in sane range [0,1]".format(prefix),
                         all(0.0 <= v <= 1.0 for v in iptm_values),
                         "min={0:.3f} max={1:.3f} mean={2:.3f}".format(
                             min(iptm_values), max(iptm_values),
                             sum(iptm_values) / len(iptm_values)))
    else:
        report.check("{0}: iptm_results.csv".format(prefix), False, "missing (round unfinished?)")

    # candidate chain to the next round
    pdb_next = os.path.join(rd, "pdb_next")
    if os.path.isdir(pdb_next):
        next_rd = os.path.join(project, "round{0}".format(rnd + 1))
        next_pat = read_json(os.path.join(next_rd, "design_pep_X_patterns.json"))
        stems = sorted(os.path.splitext(f)[0] for f in os.listdir(pdb_next) if f.endswith(".pdb"))
        bad_stems = [s for s in stems if not naming.validate_molecule_id(s)]
        report.check("{0}: pdb_next names are molecule ids".format(prefix),
                     not bad_stems, "bad: {0}".format(bad_stems[:3]) if bad_stems else "{0} files".format(len(stems)))
        if next_pat is not None:
            pat_ids = sorted(item["id"] for item in next_pat)
            report.check("{0}: next-round pattern ids == pdb_next names".format(prefix),
                         pat_ids == stems,
                         "in pdb_next only: {0}; in patterns only: {1}".format(
                             sorted(set(stems) - set(pat_ids))[:3],
                             sorted(set(pat_ids) - set(stems))[:3]) if pat_ids != stems else "ok")
            report.check("{0}: round-{1} pattern ids already registered".format(prefix, rnd + 1),
                         all(pid in registry.molecules for pid in pat_ids),
                         "unregistered: {0}".format([p for p in pat_ids if p not in registry.molecules][:3]))

    # cleanup state per tier
    for cifs_name in sorted(os.listdir(rd)):
        cifs_dir = os.path.join(rd, cifs_name)
        if not (cifs_name.endswith("_cifs") and os.path.isdir(cifs_dir)):
            continue
        is_pred = cifs_name.startswith("top")
        leftover_heavy = []
        missing_guard = []
        bad_pred_extra = []
        for job in sorted(os.listdir(cifs_dir)):
            job_dir = os.path.join(cifs_dir, job)
            if not os.path.isdir(job_dir):
                continue
            guard = os.path.join(job_dir, job + "_model.cif")
            if not os.path.exists(guard):
                missing_guard.append(job)
            for heavy in AF3_HEAVY_FILES:
                if os.path.exists(os.path.join(job_dir, job + heavy)):
                    leftover_heavy.append(job + heavy)
            if is_pred and tier != "aggressive":
                for name in os.listdir(job_dir):
                    if name.startswith("seed-"):
                        bad_pred_extra.append(os.path.join(job, name))
                    elif name.startswith(job) and not name.endswith(PRED_KEEP_SUFFIXES):
                        bad_pred_extra.append(os.path.join(job, name))
        if cleanup_on:
            report.check("{0}/{1}: never-read heavy files pruned".format(prefix, cifs_name),
                         not leftover_heavy,
                         "left: {0}".format(leftover_heavy[:3]) if leftover_heavy else "ok")
            if is_pred and tier in ("standard", "aggressive"):
                report.check("{0}/{1}: prediction dirs shrunk to keep-list".format(prefix, cifs_name),
                             not bad_pred_extra,
                             "extra: {0}".format(bad_pred_extra[:3]) if bad_pred_extra else "ok")
            if not is_pred and tier in ("standard", "aggressive"):
                leftover_seeds = [job for job in sorted(os.listdir(cifs_dir))
                                  if os.path.isdir(os.path.join(cifs_dir, job))
                                  and any(n.startswith("seed-")
                                          for n in os.listdir(os.path.join(cifs_dir, job)))]
                report.check("{0}/{1}: sample dirs pruned after conversion".format(prefix, cifs_name),
                             not leftover_seeds,
                             "left: {0}".format(leftover_seeds[:3]) if leftover_seeds else "ok")
            if tier != "aggressive":
                report.check("{0}/{1}: guard cifs kept".format(prefix, cifs_name),
                             not missing_guard,
                             "missing: {0}".format(missing_guard[:3]) if missing_guard else "ok")

    # history + job coverage
    history = os.path.join(project, "history.csv")
    if rnd == rounds_max(project) and os.path.exists(history):
        bad_names = []
        with open(history) as handle:
            for row in csv.DictReader(handle):
                if str(row.get("round")) == str(rnd) and not naming.validate_molecule_id(str(row.get("name", ""))):
                    bad_names.append(row.get("name"))
        report.check("{0}: history.csv names are molecule ids".format(prefix),
                     not bad_names, "bad: {0}".format(bad_names[:3]) if bad_names else "ok")

    planned = [j for item in plan.get("parents", []) for j in item.get("jobs", [])]
    unconverted = [j for j in planned
                   if (registry.get_job(j) or {}).get("status") != "converted"]
    if planned and os.path.exists(os.path.join(rd, "iptm_results.csv")):
        report.check("{0}: backbone jobs all converted".format(prefix),
                     not unconverted, "planned but not converted: {0}".format(unconverted[:3]) if unconverted else "ok")

    # legacy names scan (files + dirs one level deep)
    for root, dirs, files in os.walk(rd):
        rel = os.path.relpath(root, rd)
        if rel.count(os.sep) > 1:
            dirs[:] = []
            continue
        for name in list(dirs) + files:
            if LEGACY_NAME_RE.match(name):
                legacy_hits.append(os.path.join("round{0}".format(rnd), rel, name))


def rounds_max(project):
    return max((int(d[len("round"):]) for d in os.listdir(project)
                if d.startswith("round") and d[len("round"):].isdigit()), default=0)


def _print_metrics(registry, rounds):
    print("\n--- metrics ---")
    by_round = {}
    for mid, row in registry.molecules.items():
        by_round.setdefault(str(row.get("round")), []).append(row)
    for rnd in sorted(by_round, key=lambda r: int(r) if r.isdigit() else 99):
        rows = by_round[rnd]
        iptms = [float(r["iptm"]) for r in rows if r.get("iptm")]
        esms = [float(r["esm_score"]) for r in rows if r.get("esm_score")]
        line = "round {0}: {1} molecules".format(rnd, len(rows))
        if iptms:
            line += " | ipTM {0:.3f}~{1:.3f}".format(min(iptms), max(iptms))
        if esms:
            line += " | ESM {0:.2f}~{1:.2f}".format(min(esms), max(esms))
        print(line)
    report_path = os.path.join(registry.project_out_dir, "cleanup_report.jsonl")
    if os.path.exists(report_path):
        freed = 0
        count = 0
        with open(report_path) as handle:
            for line in handle:
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                if entry.get("status") == "deleted":
                    freed += int(entry.get("bytes") or 0)
                    count += 1
        print("cleanup: {0} entries deleted, {1:.1f} MB reclaimed".format(count, freed / 1e6))


def main():
    parser = argparse.ArgumentParser(description="Verify a PepMiner run's outputs")
    parser.add_argument("--project-out-dir", required=True)
    parser.add_argument("--config", default=None, help="config used for the run (cleanup tier, patterns)")
    args = parser.parse_args()

    config = load_config(args.config)
    report = Report()
    verify(args.project_out_dir, config, report)
    return 1 if report.summary() else 0


if __name__ == "__main__":
    sys.exit(main())

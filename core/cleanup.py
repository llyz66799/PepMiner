"""Tiered disk-cleanup policy, planning, application and safety checks.

Measured baseline: ~89% of a run's disk use is AF3 raw output that no pipeline
code ever reads (``*_data.json`` ~31 GB, ``*_confidences.json`` incl. sample
level ~54 GB in the 96 GB example). Those classes are deleted right after each
job finishes (``minimal`` tier). The ``standard`` tier additionally prunes
sample cif dirs once the round's PDB conversion is complete and shrinks
prediction job dirs to the re-filter-essential files. ``aggressive`` gives up
re-filter/re-conversion capability by design.

Safety invariants (enforced, not documented-only):

* A job dir is only touched when its completion guard exists
  (AF3: ``<job>_model.cif``; PX: any ``*.cif`` under the job dir) - the batch
  scripts ``rm -rf`` and re-run jobs whose guard is missing, so partially
  pruned job dirs must never happen.
* The top-level guard cif and ``<job>_summary_confidences.json`` are never
  deleted below the ``aggressive`` tier, and never by the job-level hook.
* Deletions only ever target explicit class allow-lists; nothing is globbed for
  deletion outside them.
* ``check_safety`` refuses to run outside a marked run directory
  (``.pepminer_run.json``), outside the declared work dir, inside any
  ``forbidden_roots`` (the original read-only repo), or through symlinks.
"""

import fnmatch
import os
import shutil
import sys
import time

from . import manifest

__all__ = ["TIERS", "CleanupPolicy", "check_safety", "plan_stage", "apply_actions"]

TIERS = ("minimal", "standard", "aggressive")

# Files that must survive every tier (top-level AF3 guards and filter inputs).
PROTECTED_BASENAMES = ("*_summary_confidences.json",)


class CleanupPolicy(object):
    """Resolved cleanup configuration."""

    def __init__(self, tier="standard", enabled=True, overrides=None,
                 run_inside_batch=True, history_pdb_prune=False,
                 unsafe_prune_sample_cifs_in_job=False, report_name="cleanup_report.jsonl"):
        if tier not in TIERS:
            raise ValueError("unknown cleanup tier: {0} (choose from {1})".format(tier, ", ".join(TIERS)))
        self.tier = tier
        self.tier_index = TIERS.index(tier)
        self.enabled = bool(enabled)
        self.overrides = dict(overrides or {})
        self.run_inside_batch = bool(run_inside_batch)
        self.history_pdb_prune = bool(history_pdb_prune)
        self.unsafe_prune_sample_cifs_in_job = bool(unsafe_prune_sample_cifs_in_job)
        self.report_name = report_name

    @classmethod
    def from_config(cls, config):
        cfg = ((config or {}).get("storage") or {}).get("cleanup") or {}
        return cls(
            tier=cfg.get("tier", "standard"),
            enabled=cfg.get("enabled", True),
            overrides=cfg.get("overrides") or {},
            run_inside_batch=cfg.get("run_inside_batch", True),
            history_pdb_prune=cfg.get("history_pdb_prune", False),
            unsafe_prune_sample_cifs_in_job=cfg.get("unsafe_prune_sample_cifs_in_job", False),
            report_name=cfg.get("report", "cleanup_report.jsonl"),
        )

    def class_active(self, class_name, default_tier):
        """True when the class should be deleted under this policy."""
        override = self.overrides.get(class_name)
        if override == "keep":
            return False
        if override == "delete":
            return True
        return self.tier_index >= TIERS.index(default_tier)

    def as_dict(self):
        return {
            "tier": self.tier,
            "enabled": self.enabled,
            "overrides": self.overrides,
            "run_inside_batch": self.run_inside_batch,
            "history_pdb_prune": self.history_pdb_prune,
            "unsafe_prune_sample_cifs_in_job": self.unsafe_prune_sample_cifs_in_job,
        }


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def human_bytes(num):
    value = float(num)
    for unit in ("B", "K", "M", "G", "T"):
        if value < 1024.0 or unit == "T":
            return "{0:.1f}{1}".format(value, unit) if unit != "B" else "{0}B".format(int(value))
        value /= 1024.0


def _dir_stats(path):
    """(files, bytes) for a directory tree."""
    files = 0
    total = 0
    for root, _dirs, names in os.walk(path):
        for name in names:
            try:
                total += os.path.getsize(os.path.join(root, name))
                files += 1
            except OSError:
                continue
    return files, total


def _file_action(class_name, path):
    try:
        size = os.path.getsize(path)
    except OSError:
        size = 0
    return {"cls": class_name, "kind": "file", "path": path, "bytes": size, "files": 1}


def _dir_action(class_name, path):
    files, total = _dir_stats(path)
    return {"cls": class_name, "kind": "dir", "path": path, "bytes": total, "files": files}


def _af3_guard_ok(job_dir):
    """AF3 job dir is complete iff its top-level ``<job>_model.cif`` exists."""
    guard = os.path.join(job_dir, os.path.basename(job_dir) + "_model.cif")
    return os.path.exists(guard)


def _px_guard_ok(job_dir):
    """PX job dir is complete iff it contains at least one cif."""
    for root, _dirs, names in os.walk(job_dir):
        for name in names:
            if name.endswith(".cif"):
                return True
    return False


def _job_guard_ok(job_dir, tool):
    return _px_guard_ok(job_dir) if tool == "px" else _af3_guard_ok(job_dir)


def _protected(path):
    base = os.path.basename(path)
    return any(fnmatch.fnmatch(base, pattern) for pattern in PROTECTED_BASENAMES)


# --------------------------------------------------------------------------
# stage planners (each returns a list of actions)
# --------------------------------------------------------------------------
def plan_job(stage, job_dir, policy, tool="af3"):
    """Job-level hook, runs right after a single GPU job completes.

    Deletes only the known never-read JSON classes of that job (and, when the
    unsafe flag is set, sample cif dirs - off by default because
    ``get_pdb_backbone.py`` needs those cifs to produce the round's PDBs).
    """
    actions = []
    job = os.path.basename(os.path.normpath(job_dir))
    if not os.path.isdir(job_dir):
        return [{"cls": stage, "kind": "skip", "path": job_dir, "bytes": 0, "files": 0,
                 "status": "missing-dir"}]
    if not _job_guard_ok(job_dir, tool):
        return [{"cls": stage, "kind": "skip", "path": job_dir, "bytes": 0, "files": 0,
                 "status": "skipped-incomplete"}]

    if tool == "af3":
        if policy.class_active("af3_job_data", "minimal"):
            path = os.path.join(job_dir, job + "_data.json")
            if os.path.exists(path):
                actions.append(_file_action("af3_job_data", path))
        if policy.class_active("af3_job_confidences", "minimal"):
            path = os.path.join(job_dir, job + "_confidences.json")
            if os.path.exists(path):
                actions.append(_file_action("af3_job_confidences", path))
        if policy.class_active("af3_sample_confidences", "minimal"):
            for name in sorted(os.listdir(job_dir)):
                sub = os.path.join(job_dir, name)
                if not (name.startswith("seed-") and os.path.isdir(sub)):
                    continue
                for root, _dirs, files in os.walk(sub):
                    for fname in sorted(files):
                        if fnmatch.fnmatch(fname, "*_confidences.json") and not _protected(fname):
                            actions.append(_file_action("af3_sample_confidences", os.path.join(root, fname)))
        if policy.unsafe_prune_sample_cifs_in_job and policy.class_active("af3_sample_cifs_job", "minimal"):
            for name in sorted(os.listdir(job_dir)):
                sub = os.path.join(job_dir, name)
                if name.startswith("seed-") and os.path.isdir(sub):
                    actions.append(_dir_action("af3_sample_cifs_job", sub))
    return actions


def plan_backbone_converted(round_dir, policy, tool="af3"):
    """Round-level: after the round's PDB conversion completed."""
    actions = []
    cifs_root = os.path.join(round_dir, "backbone_json_cifs")
    if not os.path.isdir(cifs_root):
        return actions
    for job in sorted(os.listdir(cifs_root)):
        job_dir = os.path.join(cifs_root, job)
        if not os.path.isdir(job_dir):
            continue
        if not _job_guard_ok(job_dir, tool):
            actions.append({"cls": "backbone_converted", "kind": "skip", "path": job_dir,
                            "bytes": 0, "files": 0, "status": "skipped-incomplete"})
            continue
        if tool == "af3":
            if policy.class_active("af3_sample_cifs", "standard"):
                for name in sorted(os.listdir(job_dir)):
                    sub = os.path.join(job_dir, name)
                    if name.startswith("seed-") and os.path.isdir(sub):
                        actions.append(_dir_action("af3_sample_cifs", sub))
            if policy.class_active("af3_backbone_guard_cif", "aggressive"):
                path = os.path.join(job_dir, job + "_model.cif")
                if os.path.exists(path):
                    actions.append(_file_action("af3_backbone_guard_cif", path))
        else:  # px - conservative: cifs only at aggressive tier
            if policy.class_active("px_backbone_cifs", "aggressive"):
                for root, _dirs, files in os.walk(job_dir):
                    for name in sorted(files):
                        if name.endswith(".cif"):
                            actions.append(_file_action("px_backbone_cifs", os.path.join(root, name)))
    return actions


def plan_pred_filtered(round_dir, policy):
    """Round-level: after ipTM is computed - shrink prediction job dirs."""
    actions = []
    for name in sorted(os.listdir(round_dir)):
        if not (name.startswith("top") and name.endswith("_json_cifs")):
            continue
        cifs_root = os.path.join(round_dir, name)
        for job in sorted(os.listdir(cifs_root)):
            job_dir = os.path.join(cifs_root, job)
            if not os.path.isdir(job_dir):
                continue
            if not _af3_guard_ok(job_dir):
                actions.append({"cls": "pred_filtered", "kind": "skip", "path": job_dir,
                                "bytes": 0, "files": 0, "status": "skipped-incomplete"})
                continue
            if policy.class_active("af3_pred_job_data", "minimal"):
                path = os.path.join(job_dir, job + "_data.json")
                if os.path.exists(path):
                    actions.append(_file_action("af3_pred_job_data", path))
            if policy.class_active("af3_pred_job_confidences", "minimal"):
                path = os.path.join(job_dir, job + "_confidences.json")
                if os.path.exists(path):
                    actions.append(_file_action("af3_pred_job_confidences", path))
            if policy.class_active("af3_pred_sample_dirs", "standard"):
                for sub_name in sorted(os.listdir(job_dir)):
                    sub = os.path.join(job_dir, sub_name)
                    if sub_name.startswith("seed-") and os.path.isdir(sub):
                        actions.append(_dir_action("af3_pred_sample_dirs", sub))
            if policy.class_active("af3_pred_cifs", "aggressive"):
                for root, _dirs, files in os.walk(job_dir):
                    for fname in sorted(files):
                        if fname.endswith(".cif"):
                            actions.append(_file_action("af3_pred_cifs", os.path.join(root, fname)))
    return actions


def plan_rfd3_converted(round_dir, policy):
    """Round-level: after RFdiffusion output was converted to PDBs.

    The per-sample config jsons (siblings of the ``.cif.gz``) are kept - the
    masking step reads them when generating next-round constraints. Counts in
    ``rfd3_counts.json`` are maintained by the pipeline, not touched here.
    """
    actions = []
    rfd3_root = os.path.join(round_dir, "rfd3_backbone")
    if not os.path.isdir(rfd3_root):
        return actions
    if not os.path.exists(os.path.join(rfd3_root, "rfd3_counts.json")):
        return [{"cls": "rfd3_converted", "kind": "skip", "path": rfd3_root,
                 "bytes": 0, "files": 0, "status": "skipped-no-counts"}]
    if policy.class_active("rfd3_gz", "standard"):
        for gpu in sorted(os.listdir(rfd3_root)):
            gpu_dir = os.path.join(rfd3_root, gpu)
            if not gpu.startswith("gpu_") or not os.path.isdir(gpu_dir):
                continue
            for name in sorted(os.listdir(gpu_dir)):
                if name.endswith(".cif.gz"):
                    actions.append(_file_action("rfd3_gz", os.path.join(gpu_dir, name)))
    if policy.class_active("rfd3_temp_jsons", "standard"):
        tmp = os.path.join(rfd3_root, "temp_jsons")
        if os.path.isdir(tmp):
            actions.append(_dir_action("rfd3_temp_jsons", tmp))
    return actions


def plan_mpnn_done(round_dir, policy):
    actions = []
    mpnn_root = os.path.join(round_dir, "mpnn_out")
    if not policy.class_active("mpnn_jsonl", "minimal") or not os.path.isdir(mpnn_root):
        return actions
    for folder in sorted(os.listdir(mpnn_root)):
        folder_dir = os.path.join(mpnn_root, folder)
        if not os.path.isdir(folder_dir):
            continue
        for name in sorted(os.listdir(folder_dir)):
            if name in ("parsed_pdbs.jsonl", "assigned_pdbs.jsonl", "fixed_pdbs.jsonl"):
                actions.append(_file_action("mpnn_jsonl", os.path.join(folder_dir, name)))
    return actions


def plan_esm_done(round_dir, policy):
    actions = []
    raw_root = os.path.join(round_dir, "esm_out", "log_likehood_score")
    final_root = os.path.join(round_dir, "esm_out", "log_likehood_score_seq")
    if not policy.class_active("esm_raw", "minimal") or not os.path.isdir(raw_root):
        return actions
    # Only prune the raw CSVs once the final (merged) CSVs exist.
    has_final = False
    for _root, _dirs, files in os.walk(final_root):
        if any(f.endswith(".csv") for f in files):
            has_final = True
            break
    if not has_final:
        return [{"cls": "esm_raw", "kind": "skip", "path": raw_root,
                 "bytes": 0, "files": 0, "status": "skipped-no-final"}]
    actions.append(_dir_action("esm_raw", raw_root))
    return actions


def plan_msa_done(project_out_dir, protein_id, policy):
    actions = []
    if not policy.class_active("msa_raw_job", "minimal"):
        return actions
    msas = os.path.join(project_out_dir, "Protein_msa", "af3_out", "msas")
    raw = os.path.join(project_out_dir, "Protein_msa", "af3_out", protein_id)
    if not os.path.isdir(raw):
        return actions
    has_msas = os.path.isdir(msas) and any(f.endswith(".a3m") for f in os.listdir(msas))
    if not has_msas:
        return [{"cls": "msa_raw_job", "kind": "skip", "path": raw,
                 "bytes": 0, "files": 0, "status": "skipped-no-a3m"}]
    actions.append(_dir_action("msa_raw_job", raw))
    return actions


def plan_history_prune(project_out_dir, policy):
    """Optional (aggressive + explicit flag): drop history_pdb entries that
    never made it into a final result."""
    actions = []
    if not (policy.history_pdb_prune and policy.class_active("history_pdb", "aggressive")):
        return actions
    history_dir = os.path.join(project_out_dir, "history_pdb")
    final_dir = None
    for name in sorted(os.listdir(project_out_dir)):
        if name.startswith("result_final_") and os.path.isdir(os.path.join(project_out_dir, name)):
            final_dir = os.path.join(project_out_dir, name)
            break
    if not os.path.isdir(history_dir):
        return actions
    kept = set()
    if final_dir:
        kept = {os.path.basename(p) for p in os.listdir(final_dir) if p.endswith(".pdb")}
    for name in sorted(os.listdir(history_dir)):
        if not name.endswith(".pdb") or name in kept:
            continue
        actions.append(_file_action("history_pdb", os.path.join(history_dir, name)))
    return actions


def plan_stage(stage, paths, policy, tool="af3", protein_id=None, round_no=None):
    """Dispatch a stage name to its planner. ``paths`` depends on the stage."""
    if stage in ("af3_job", "px_job"):
        return plan_job(stage, paths["job_dir"], policy, tool=tool)
    round_dir = paths["round_dir"]
    if stage == "backbone_converted":
        return plan_backbone_converted(round_dir, policy, tool=tool)
    if stage == "pred_filtered":
        return plan_pred_filtered(round_dir, policy)
    if stage == "rfd3_converted":
        return plan_rfd3_converted(round_dir, policy)
    if stage == "mpnn_done":
        return plan_mpnn_done(round_dir, policy)
    if stage == "esm_done":
        return plan_esm_done(round_dir, policy)
    if stage == "msa_done":
        return plan_msa_done(paths["project_out_dir"], protein_id, policy)
    if stage == "round_end":
        return plan_history_prune(paths["project_out_dir"], policy)
    raise ValueError("unknown cleanup stage: {0}".format(stage))


# --------------------------------------------------------------------------
# safety
# --------------------------------------------------------------------------
def _is_under(child, parent):
    child = os.path.realpath(child)
    parent = os.path.realpath(parent)
    return child == parent or child.startswith(parent.rstrip(os.sep) + os.sep)


def _symlink_component(target, root):
    """True when any path component between ``root`` and ``target`` is a symlink."""
    target = os.path.abspath(target)
    root = os.path.abspath(root)
    rel = os.path.relpath(target, root)
    if rel.startswith(".."):
        return False
    current = root
    for part in rel.split(os.sep):
        if part in ("", "."):
            continue
        current = os.path.join(current, part)
        if os.path.islink(current):
            return True
    return False


def find_project_out_dir(work_dir):
    """Locate the marked project dir under ``work_dir`` (itself or one level down)."""
    candidates = [work_dir]
    if os.path.isdir(work_dir):
        for name in sorted(os.listdir(work_dir)):
            sub = os.path.join(work_dir, name)
            if os.path.isdir(sub):
                candidates.append(sub)
    for candidate in candidates:
        marker = os.path.join(candidate, ".pepminer_run.json")
        payload = manifest.read_json(marker)
        if payload and payload.get("format") == "pepminer-run-v2":
            return candidate, payload
    return None, None


def check_safety(project_out_dir, targets, forbidden_roots=None, force=False,
                 marker=None):
    """Return a list of violations (empty = safe to proceed)."""
    violations = []
    if force:
        return violations
    rp_project = os.path.realpath(project_out_dir)
    for root in (forbidden_roots or []):
        if _is_under(rp_project, root):
            violations.append("project dir {0} is inside forbidden root {1}".format(rp_project, root))
    if marker is None:
        marker_path = os.path.join(project_out_dir, ".pepminer_run.json")
        marker = manifest.read_json(marker_path)
    if not marker or marker.get("format") != "pepminer-run-v2":
        violations.append("missing or invalid run marker (.pepminer_run.json) in {0}".format(project_out_dir))
    elif marker.get("project_out_dir") and os.path.realpath(marker["project_out_dir"]) != rp_project:
        violations.append("run marker project_out_dir mismatch: {0}".format(marker.get("project_out_dir")))
    for target in targets:
        if not _is_under(target, rp_project):
            violations.append("target outside project dir: {0}".format(target))
            continue
        if _symlink_component(target, project_out_dir):
            violations.append("symlinked path component under project dir: {0}".format(target))
    return violations


# --------------------------------------------------------------------------
# apply
# --------------------------------------------------------------------------
def apply_actions(actions, policy, report_path=None, run_id="", round_no="",
                  dry_run=True):
    """Execute (or simulate) the planned actions; append to the report.

    Idempotent: a second run finds nothing and records ``missing`` with 0 bytes.
    """
    summary = {"deleted_files": 0, "deleted_bytes": 0, "missing": 0, "skipped": 0,
               "dry_run_files": 0, "dry_run_bytes": 0, "classes": {}}
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for action in actions:
        cls = action["cls"]
        kind = action["kind"]
        entry = {"ts": stamp, "run_id": run_id, "round": round_no, "class": cls,
                 "tier": policy.tier, "action": "delete", "path": action["path"],
                 "files": action["files"], "bytes": action["bytes"]}
        if kind == "skip":
            entry["status"] = action.get("status", "skipped")
            summary["skipped"] += 1
            if report_path and not dry_run:
                manifest.append_jsonl(report_path, entry)
            continue
        if dry_run:
            entry["status"] = "dry-run" if os.path.exists(action["path"]) else "missing"
            if entry["status"] == "dry-run":
                summary["dry_run_files"] += action["files"]
                summary["dry_run_bytes"] += action["bytes"]
            else:
                summary["missing"] += 1
            summary["classes"].setdefault(cls, [0, 0])
            summary["classes"][cls][0] += action["files"]
            summary["classes"][cls][1] += action["bytes"]
            continue
        exists = os.path.exists(action["path"])
        if exists:
            try:
                if kind == "dir":
                    shutil.rmtree(action["path"])
                else:
                    os.remove(action["path"])
                entry["status"] = "deleted"
                summary["deleted_files"] += action["files"]
                summary["deleted_bytes"] += action["bytes"]
                summary["classes"].setdefault(cls, [0, 0])
                summary["classes"][cls][0] += action["files"]
                summary["classes"][cls][1] += action["bytes"]
            except OSError as exc:
                entry["status"] = "error: {0}".format(exc)
                summary["skipped"] += 1
        else:
            entry["status"] = "missing"
            entry["files"] = 0
            entry["bytes"] = 0
            summary["missing"] += 1
        if report_path:
            manifest.append_jsonl(report_path, entry)
    return summary

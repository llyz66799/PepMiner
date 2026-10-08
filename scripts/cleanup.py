#!/usr/bin/env python3
"""Standalone cleanup CLI for PepMiner runs (dry-run by default).

Examples
--------
    # what would standard cleanup reclaim for a finished round?
    python3 scripts/cleanup.py --work-dir /data/runs --round 1 --stage pred_filtered --dry-run

    # job-level hook (called from the GPU batch shells)
    python3 scripts/cleanup.py --work-dir /data/runs --stage af3_job \
        --job-dir /data/runs/proj/round1/backbone_json_cifs/10_15-pep1_b07 --apply

Exit codes: 0 ok / 2 refused by safety checks / 3 error.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import cleanup as cl  # noqa: E402
from core import manifest  # noqa: E402

DEFAULT_TIER = "standard"
STAGES = ("af3_job", "px_job", "backbone_converted", "pred_filtered",
          "rfd3_converted", "mpnn_done", "esm_done", "msa_done", "round_end")


def load_config(path):
    if not path:
        return {}
    try:
        import yaml  # local import: only needed when --config is used
        with open(path, "r", encoding="utf-8") as handle:
            return yaml.safe_load(handle) or {}
    except Exception as exc:  # pragma: no cover - config is optional
        sys.stderr.write("WARN: failed to read config {0}: {1}\n".format(path, exc))
        return {}


def main(argv=None):
    parser = argparse.ArgumentParser(description="PepMiner tiered cleanup")
    parser.add_argument("--work-dir", help="run work dir (searched for the marked project dir)")
    parser.add_argument("--project-out-dir", help="project output dir (work_dir/<protein_id>)")
    parser.add_argument("--round", type=int, default=None, help="round number for round-level stages")
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--job-dir", help="job dir for the job-level stages")
    parser.add_argument("--tool", default="af3", choices=("af3", "px"))
    parser.add_argument("--tier", choices=cl.TIERS, default=None)
    parser.add_argument("--config", help="pipeline config yaml (storage.cleanup + safety sections)")
    parser.add_argument("--report", help="cleanup_report.jsonl path (default: project dir)")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--force", action="store_true", help="bypass safety checks (dangerous)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=True, help="plan only (default)")
    mode.add_argument("--apply", action="store_true", help="actually delete")
    args = parser.parse_args(argv)
    dry_run = not args.apply

    config = load_config(args.config)
    policy = cl.CleanupPolicy.from_config(config)
    if args.tier:
        policy.tier = args.tier
        policy.tier_index = cl.TIERS.index(args.tier)

    try:
        project, marker = (None, None)
        if args.project_out_dir:
            project = os.path.abspath(args.project_out_dir)
            marker = manifest.read_json(os.path.join(project, ".pepminer_run.json"))
        elif args.work_dir:
            project, marker = cl.find_project_out_dir(os.path.abspath(args.work_dir))
        if not project:
            sys.stderr.write("REFUSED: no marked run directory found "
                             "(need .pepminer_run.json; pass --work-dir or --project-out-dir)\n")
            return 2
        if not policy.enabled:
            if not args.quiet:
                sys.stdout.write("cleanup disabled in config; nothing to do\n")
            return 0

        paths = {"project_out_dir": project}
        if args.stage in ("af3_job", "px_job"):
            job_dir = args.job_dir
            if not job_dir:
                sys.stderr.write("ERROR: --job-dir is required for stage {0}\n".format(args.stage))
                return 3
            paths["job_dir"] = os.path.abspath(job_dir)
        else:
            if args.round is None:
                sys.stderr.write("ERROR: --round is required for stage {0}\n".format(args.stage))
                return 3
            paths["round_dir"] = os.path.join(project, "round{0}".format(args.round))

        protein_id = (marker or {}).get("protein_id")
        actions = cl.plan_stage(args.stage, paths, policy, tool=args.tool,
                                protein_id=protein_id, round_no=args.round)

        targets = [a["path"] for a in actions if a["kind"] != "skip"]
        forbidden = ((config.get("safety") or {}).get("forbidden_roots")
                     or (marker or {}).get("forbidden_roots") or [])
        violations = cl.check_safety(project, targets, forbidden_roots=forbidden,
                                     force=args.force, marker=marker)
        if violations:
            sys.stderr.write("REFUSED by safety checks:\n")
            for item in violations:
                sys.stderr.write("  - {0}\n".format(item))
            return 2

        report_path = args.report or os.path.join(project, policy.report_name)
        if args.report and not os.path.isabs(args.report):
            report_path = os.path.abspath(args.report)
        run_id = (marker or {}).get("run_id", "")
        summary = cl.apply_actions(actions, policy, report_path=report_path, run_id=run_id,
                                   round_no=args.round if args.round is not None else "",
                                   dry_run=dry_run)

        if args.json:
            payload = {"stage": args.stage, "tier": policy.tier, "dry_run": dry_run,
                       "project_out_dir": project, "summary": summary,
                       "actions": [a for a in actions]}
            sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        elif not args.quiet:
            mode_label = "DRY-RUN" if dry_run else "APPLIED"
            sys.stdout.write("== cleanup [{0}] stage={1} tier={2} tool={3}\n".format(
                mode_label, args.stage, policy.tier, args.tool))
            by_cls = {}
            for action in actions:
                if action["kind"] == "skip":
                    continue
                entry = by_cls.setdefault(action["cls"], [0, 0, action["path"]])
                entry[0] += action["files"]
                entry[1] += action["bytes"]
            for cls in sorted(by_cls):
                files, size, sample = by_cls[cls]
                sys.stdout.write("  {0:<28} {1:>6} files  {2:>9}  e.g. {3}\n".format(
                    cls, files, cl.human_bytes(size), sample))
            if dry_run:
                sys.stdout.write("  TOTAL reclaimable: {0} in {1} files\n".format(
                    cl.human_bytes(summary["dry_run_bytes"]), summary["dry_run_files"]))
            else:
                sys.stdout.write("  TOTAL deleted: {0} in {1} files ({2} already gone)\n".format(
                    cl.human_bytes(summary["deleted_bytes"]), summary["deleted_files"],
                    summary["missing"]))
        return 0
    except Exception as exc:  # pragma: no cover - defensive
        sys.stderr.write("ERROR: {0}\n".format(exc))
        return 3


if __name__ == "__main__":
    sys.exit(main())

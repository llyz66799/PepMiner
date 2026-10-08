"""The registry: single source of truth for molecules and backbone jobs.

Two CSV tables live in the project output directory (``work_dir/<protein_id>/``):

* ``registry.csv``       - one row per molecule (assigned at prediction-json
  generation, updated by the filter step).
* ``backbone_jobs.csv``  - one row per backbone job (``<parent>_b<NN>``).

Both are written ONLY by pipeline.py (single writer), via temp file +
``os.replace`` (atomic). Stage scripts read them (e.g. ``pdb_to_json_mask.py``
resolves the ancestor backbone json) and write their own stage manifests, which
pipeline.py merges in.

stdlib-only (csv module) so every conda environment can import it.
"""

import csv
import os
import time

from . import naming

__all__ = ["MOLECULE_COLUMNS", "BACKBONE_JOB_COLUMNS", "Registry"]

MOLECULE_COLUMNS = [
    "molecule_id",
    "round",
    "serial",
    "tag",
    "parent_id",
    "parent_round",
    "backbone_job",
    "backbone_folder",
    "backbone_tool",
    "pdb_stem",
    "backbone_pdb",
    "esm_id",
    "esm_score",
    "pred_job",
    "pred_output_id",
    "iptm",
    "sequence",
    "status",
    "pdb_iptm_path",
    "pdb_next_path",
    "final_path",
    "created_at",
    "updated_at",
]

BACKBONE_JOB_COLUMNS = [
    "backbone_job",
    "round",
    "parent_id",
    "parent_kind",
    "batch_index",
    "pattern_index",
    "tool",
    "status",
    "created_at",
    "updated_at",
]


def _utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Registry(object):
    """Load/query/update ``registry.csv`` and ``backbone_jobs.csv``."""

    def __init__(self, project_out_dir):
        self.project_out_dir = os.path.abspath(project_out_dir)
        self.registry_path = os.path.join(self.project_out_dir, "registry.csv")
        self.jobs_path = os.path.join(self.project_out_dir, "backbone_jobs.csv")
        self.molecules = self._load(self.registry_path, MOLECULE_COLUMNS, "molecule_id")
        self.jobs = self._load(self.jobs_path, BACKBONE_JOB_COLUMNS, "backbone_job")

    # ------------------------------------------------------------------ io
    def _load(self, path, columns, key):
        table = {}
        if not os.path.exists(path):
            return table
        with open(path, "r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if not row.get(key):
                    continue
                table[row[key]] = {col: row.get(col, "") for col in columns}
        return table

    def _save(self, path, columns, table, order_key=None):
        tmp_path = "{0}.tmp.{1}".format(path, os.getpid())
        keys = sorted(table.keys(), key=order_key) if order_key else sorted(table.keys())
        with open(tmp_path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for key in keys:
                writer.writerow({col: table[key].get(col, "") for col in columns})
        os.replace(tmp_path, path)

    def save(self):
        self._save(self.registry_path, MOLECULE_COLUMNS, self.molecules,
                   order_key=lambda k: (naming.round_of(k), k))
        self._save(self.jobs_path, BACKBONE_JOB_COLUMNS, self.jobs)

    def reload(self):
        self.molecules = self._load(self.registry_path, MOLECULE_COLUMNS, "molecule_id")
        self.jobs = self._load(self.jobs_path, BACKBONE_JOB_COLUMNS, "backbone_job")

    # ------------------------------------------------------------- updates
    def upsert_molecules(self, rows):
        """Merge partial molecule rows by ``molecule_id`` (new values win)."""
        now = _utc_now()
        for row in rows:
            mid = row.get("molecule_id")
            if not mid:
                continue
            current = self.molecules.get(mid)
            if current is None:
                current = {col: "" for col in MOLECULE_COLUMNS}
                current["molecule_id"] = mid
                current["created_at"] = now
            for key, value in row.items():
                if key in MOLECULE_COLUMNS and value is not None and value != "":
                    current[key] = value
            current["updated_at"] = now
            self.molecules[mid] = current
        self.save()

    def upsert_backbone_jobs(self, rows):
        """Merge partial job rows by ``backbone_job``."""
        now = _utc_now()
        for row in rows:
            job = row.get("backbone_job")
            if not job:
                continue
            current = self.jobs.get(job)
            if current is None:
                current = {col: "" for col in BACKBONE_JOB_COLUMNS}
                current["backbone_job"] = job
                current["created_at"] = now
            for key, value in row.items():
                if key in BACKBONE_JOB_COLUMNS and value is not None and value != "":
                    current[key] = value
            current["updated_at"] = now
            self.jobs[job] = current
        self.save()

    # ------------------------------------------------------------- queries
    def get_molecule(self, molecule_id):
        return self.molecules.get(molecule_id)

    def get_by_pred_job(self, pred_job):
        for row in self.molecules.values():
            if row.get("pred_job") == pred_job:
                return row
        return None

    def get_job(self, backbone_job):
        return self.jobs.get(backbone_job)

    def max_serial(self, round_no):
        best = 0
        for row in self.molecules.values():
            if str(row.get("round")) == str(round_no):
                try:
                    best = max(best, int(row.get("serial") or 0))
                except ValueError:
                    continue
        return best

    def parent_of(self, molecule_id):
        row = self.molecules.get(molecule_id)
        if row and row.get("parent_id"):
            return row["parent_id"]
        return naming.parent_of(molecule_id)

    def root_ancestor(self, molecule_id):
        """Walk parent links up to the round-0 segment (handles r1-rfd3 keys)."""
        seen = set()
        current = molecule_id
        while True:
            parent = self.parent_of(current)
            if parent == current or parent in seen:
                return current
            seen.add(current)
            if parent in self.molecules:
                current = parent
                continue
            return parent

    def ancestry_chain(self, molecule_id):
        """``[root, ..., molecule_id]`` along exact parent links."""
        chain = [molecule_id]
        seen = {molecule_id}
        current = molecule_id
        while True:
            parent = self.parent_of(current)
            if not parent or parent in seen:
                break
            chain.append(parent)
            seen.add(parent)
            current = parent
        chain.reverse()
        return chain

    def top_molecule(self, molecule_id):
        """The first-generation molecule of this lineage (top-most known row).

        For ``g0.R1_x.R2_y`` this is the ``g0.R1_x`` row - the molecule whose
        round-1 backbone json carries the original fixed residues.
        """
        seen = set()
        current = molecule_id
        while current in self.molecules and current not in seen:
            seen.add(current)
            parent = self.molecules[current].get("parent_id") or ""
            if parent not in self.molecules:
                return current
            current = parent
        return current

    def ancestor_row_at_round(self, molecule_id, round_no):
        """The chain element whose row ``round`` equals ``round_no`` (or None)."""
        for node in self.ancestry_chain(molecule_id):
            row = self.molecules.get(node)
            if row and str(row.get("round")) == str(round_no):
                return row
        return None

    # ------------------------------------------------------------ helpers
    def rel(self, path):
        """Project-relative path (portable across machines)."""
        if not path:
            return ""
        return os.path.relpath(os.path.abspath(path), self.project_out_dir)

    def abs_path(self, rel_path):
        if not rel_path:
            return ""
        if os.path.isabs(rel_path):
            return rel_path
        return os.path.join(self.project_out_dir, rel_path)

    # ----------------------------------------------------------- validate
    def validate(self, strict=False):
        """Return a list of problems (duplicates / malformed ids).

        With ``strict=True`` also require every round>1 parent to be a known
        molecule, g0 segment or round-1 rfd3 task key.
        """
        problems = []
        for mid, row in self.molecules.items():
            parsed = naming.split_molecule_id(mid)
            if parsed is None:
                problems.append("malformed molecule id: {0}".format(mid))
                continue
            if parsed["generations"]:
                rnd, serial = parsed["generations"][-1]
                if str(row.get("round")) != str(rnd):
                    problems.append("round mismatch for {0}: row={1} id={2}".format(
                        mid, row.get("round"), rnd))
                if str(row.get("serial")) != str(serial):
                    problems.append("serial mismatch for {0}: row={1} id={2}".format(
                        mid, row.get("serial"), serial))
        for job in self.jobs:
            if naming.split_backbone_job(job) is None:
                problems.append("malformed backbone job: {0}".format(job))
        if strict:
            known_g0 = {naming.parent_of(r.get("molecule_id", "")) for r in self.molecules.values()}
            known_g0 |= {naming.root_of(r.get("molecule_id", "")) for r in self.molecules.values()}
            known_g0 |= {row.get("parent_id") for row in self.jobs.values()}
            for mid, row in self.molecules.items():
                if _as_int(row.get("round"), 0) > 1:
                    parent = row.get("parent_id")
                    if parent and parent != mid and parent not in self.molecules and parent not in known_g0:
                        problems.append("unknown parent {0} for {1}".format(parent, mid))
        return problems


def _as_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default

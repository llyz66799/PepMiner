"""Immutable design-ID grammar for PepMiner.

Full form::

    molecule_id  = g0_segment { gen_segment }
    g0_segment   = tag "-" pattern_id
    gen_segment  = ".R" round "_" serial
    backbone_job = parent_segment "_b" batch

Canonical examples::

    10_15-pep1                    g0 segment (pattern origin, round-1 patterns file)
    10_15-pep1_b07                backbone job (7th generated json for that pattern)
    10_15-pep1.R1_0007            round-1 molecule
    10_15-pep1.R1_0007_b02        round-2 backbone job for that molecule
    10_15-pep1.R1_0007.R2_0002    round-2 molecule

Rules enforced here:

* Every part is sanitised to ``[A-Za-z0-9_-]``; the tag additionally forbids
  ``-`` so the ``tag-pattern_id`` boundary stays parseable.
* ``.`` is reserved as the generation separator and never appears inside parts.
* A molecule id is assigned exactly once and never renamed. All consumers treat
  ids as opaque strings and look them up in exact maps (registry / manifests) -
  no substring or prefix matching anywhere.
* ``_b<digits>`` (fixed width) is the only suffix that distinguishes a backbone
  job from its parent segment; inside a parent segment ``_b`` can never be
  followed by exactly ``width`` digits at the very end (molecule serials follow
  ``_R<d>_<d>`` and pattern ids are split by the job suffix from the right).
"""

import os
import re

__all__ = [
    "TAG_RE",
    "PART_RE",
    "GEN_RE",
    "DEFAULT_SERIAL_WIDTH",
    "DEFAULT_BATCH_WIDTH",
    "PATTERNS_PREFIX",
    "sanitize",
    "derive_tag",
    "g0_segment",
    "gen_segment",
    "make_molecule_id",
    "make_backbone_job",
    "split_backbone_job",
    "is_backbone_job",
    "split_molecule_id",
    "validate_molecule_id",
    "parent_of",
    "root_of",
    "round_of",
    "max_combinations",
    "effective_job_count",
    "plan_backbone_jobs",
]

TAG_RE = re.compile(r"^[A-Za-z0-9_]+$")
PART_RE = re.compile(r"^[A-Za-z0-9_-]+$")
GEN_RE = re.compile(r"^R(\d+)_(\d+)$")

DEFAULT_SERIAL_WIDTH = 4
DEFAULT_BATCH_WIDTH = 2
PATTERNS_PREFIX = "design_pep_X_patterns_"


def sanitize(part, allow_dash=True):
    """Reduce an arbitrary string to the id charset (``[A-Za-z0-9_-]``).

    Invalid characters become ``_``; leading/trailing ``_`` are stripped.
    An empty result degrades to ``"x"`` so ids never contain empty parts.
    """
    text = str(part).strip()
    pattern = r"[^A-Za-z0-9_-]" if allow_dash else r"[^A-Za-z0-9_]"
    out = re.sub(pattern, "_", text).strip("_")
    return out or "x"


def derive_tag(patterns_path, override=None):
    """Derive the round-0 tag from the patterns filename.

    ``design_pep_X_patterns_10_15.json`` -> ``10_15``.
    ``override`` (config ``identity.patterns_tag``) wins when non-empty.
    The tag charset excludes ``-`` so ``tag-pattern_id`` splits unambiguously.
    """
    if override is not None and str(override).strip():
        return sanitize(override, allow_dash=False)
    stem = os.path.splitext(os.path.basename(str(patterns_path)))[0]
    if stem.startswith(PATTERNS_PREFIX):
        stem = stem[len(PATTERNS_PREFIX):]
    elif stem.startswith("design_pep_X_patterns"):
        stem = stem[len("design_pep_X_patterns"):]
    return sanitize(stem, allow_dash=False)


def g0_segment(tag, pattern_id):
    """``(tag, pattern_id) -> "<tag>-<pattern_id>"`` (round-0 origin segment)."""
    return "{0}-{1}".format(sanitize(tag, allow_dash=False), sanitize(pattern_id))


def gen_segment(round_no, serial, width=DEFAULT_SERIAL_WIDTH):
    """``(2, 7) -> ".R2_0007"``."""
    return ".R{0}_{1:0{2}d}".format(int(round_no), int(serial), int(width))


def make_molecule_id(parent_segment, round_no, serial, width=DEFAULT_SERIAL_WIDTH):
    """Append one generation segment to a parent segment."""
    return parent_segment + gen_segment(round_no, serial, width)


def make_backbone_job(parent_segment, batch_index, width=DEFAULT_BATCH_WIDTH):
    """``("10_15-pep1", 7) -> "10_15-pep1_b07"``."""
    return "{0}_b{1:0{2}d}".format(parent_segment, int(batch_index), int(width))


def split_backbone_job(job, width=DEFAULT_BATCH_WIDTH):
    """``"10_15-pep1_b07" -> ("10_15-pep1", 7)`` or ``None`` if not a job name."""
    match = re.match(r"^(?P<parent>.+)_b(?P<batch>\d{{{0}}})$".format(int(width)), job)
    if not match:
        return None
    return match.group("parent"), int(match.group("batch"))


def is_backbone_job(job, width=DEFAULT_BATCH_WIDTH):
    return split_backbone_job(job, width) is not None


def split_molecule_id(molecule_id):
    """Parse an id for reporting/validation only (never used for lookups).

    Returns ``{"tag": str|None, "pattern_id": str, "generations": [(round, serial), ...]}``
    or ``None`` when malformed. The round-1 RFdiffusion corner case (parent is a
    user task key without ``-``) yields ``tag=None``.
    """
    if not molecule_id or not isinstance(molecule_id, str):
        return None
    segments = molecule_id.split(".")
    if not segments or not all(segments):
        return None
    head = segments[0]
    if "-" in head:
        tag, pattern_id = head.split("-", 1)
        if not TAG_RE.match(tag) or not PART_RE.match(pattern_id):
            return None
    else:
        if not PART_RE.match(head):
            return None
        tag, pattern_id = None, head
    generations = []
    for seg in segments[1:]:
        match = GEN_RE.match(seg)
        if not match:
            return None
        generations.append((int(match.group(1)), int(match.group(2))))
    return {"tag": tag, "pattern_id": pattern_id, "generations": generations}


def validate_molecule_id(molecule_id):
    return split_molecule_id(molecule_id) is not None


def parent_of(molecule_id):
    """The segment whose backbone produced this molecule (g0 segment or parent molecule id)."""
    segments = molecule_id.split(".")
    return ".".join(segments[:-1]) if len(segments) > 1 else molecule_id


def root_of(molecule_id):
    """The round-0 origin segment (first dotted segment)."""
    return molecule_id.split(".")[0]


def round_of(molecule_id):
    """Generation round embedded in the last segment (0 for a g0 segment)."""
    parsed = split_molecule_id(molecule_id)
    if not parsed or not parsed["generations"]:
        return 0
    return parsed["generations"][-1][0]


def max_combinations(pattern_str):
    """Total unique sequences a pattern can yield (product of ``X{a-b}`` ranges).

    Mirrors ``calculate_max_combinations`` in the backbone json generators.
    """
    total = 1
    for min_val, max_val in re.findall(r"X\{(\d+)-(\d+)\}", str(pattern_str)):
        total *= (int(max_val) - int(min_val) + 1)
    return total


def effective_job_count(pattern_str, file_count):
    """Jobs a parent can actually fill: ``min(file_count, max_combinations)``."""
    return min(int(file_count), max_combinations(pattern_str))


def plan_backbone_jobs(parents, file_count, width=DEFAULT_BATCH_WIDTH):
    """Deterministic backbone plan.

    ``parents``: list of ``{"parent_id": str, "pattern": str}``.
    Returns a list of ``{"parent_id", "pattern_index", "pattern", "jobs": [job, ...]}``
    where job names are ``<parent_id>_b01 ...`` (1-based, fixed width).
    """
    plan = []
    for index, item in enumerate(parents):
        parent_id = item["parent_id"]
        pattern = item.get("pattern", "")
        count = effective_job_count(pattern, file_count)
        jobs = [make_backbone_job(parent_id, k, width) for k in range(1, count + 1)]
        plan.append({
            "parent_id": parent_id,
            "pattern_index": index,
            "pattern": pattern,
            "jobs": jobs,
        })
    return plan

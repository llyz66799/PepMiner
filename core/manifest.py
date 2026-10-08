"""Atomic JSON manifest helpers.

Stage scripts write small per-stage manifests; pipeline.py merges them into the
registry. Every write goes through a temp file + ``os.replace`` so a crashed run
never leaves a half-written manifest behind. ``append_jsonl`` is used for the
cleanup report, where single-line O_APPEND writes are atomic in practice and
several GPU workers may share one file.
"""

import json
import os
import time

__all__ = [
    "write_json_atomic",
    "read_json",
    "upsert_manifest",
    "read_manifests",
    "append_jsonl",
]


def write_json_atomic(path, obj, indent=2):
    """Write ``obj`` as JSON via ``<path>.tmp.<pid>`` + ``os.replace``."""
    directory = os.path.dirname(os.path.abspath(path))
    if directory and not os.path.isdir(directory):
        os.makedirs(directory)
    tmp_path = "{0}.tmp.{1}".format(path, os.getpid())
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=indent, ensure_ascii=False)
    os.replace(tmp_path, path)


def read_json(path, default=None):
    """Read JSON; return ``default`` when the file is missing or unreadable."""
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (ValueError, OSError):
        return default


def upsert_manifest(path, header, key, entries):
    """Merge ``entries`` into the manifest at ``path`` keyed by ``key``.

    ``header`` is a dict of manifest-level fields (format/round/tool/...).
    Existing entries are preserved; incoming entries overwrite by exact key.
    Returns the merged entry count. Atomic.
    """
    existing = read_json(path) or {}
    merged = {}
    for entry in existing.get("entries", []):
        merged[entry[key]] = entry
    for entry in entries:
        merged[entry[key]] = entry
    payload = dict(header)
    payload["entries"] = [merged[k] for k in sorted(merged.keys())]
    payload["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_json_atomic(path, payload)
    return len(payload["entries"])


def read_manifests(directory, prefix="manifest_"):
    """Merge every ``<prefix>*.json`` manifest in ``directory``.

    Returns ``(by_key, headers)`` where ``by_key`` maps the entry key
    (``pdb_stem``) to the entry dict, and ``headers`` lists each header dict.
    """
    by_key = {}
    headers = []
    if not os.path.isdir(directory):
        return by_key, headers
    for name in sorted(os.listdir(directory)):
        if name.startswith(prefix) and name.endswith(".json"):
            payload = read_json(os.path.join(directory, name))
            if not payload:
                continue
            headers.append(payload)
            for entry in payload.get("entries", []):
                key = entry.get("pdb_stem")
                if key:
                    by_key[key] = entry
    return by_key, headers


def append_jsonl(path, obj):
    """Append one JSON line (best-effort; used for cleanup reports)."""
    directory = os.path.dirname(os.path.abspath(path))
    if directory and not os.path.isdir(directory):
        os.makedirs(directory)
    line = json.dumps(obj, ensure_ascii=False)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")

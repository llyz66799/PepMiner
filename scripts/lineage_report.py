#!/usr/bin/env python3
"""Lineage report: registry.csv -> lineage.csv + ascii tree + mermaid graph.

Every molecule id encodes its ancestry (``10_15-pep1.R1_0007.R2_0002``), so
the tree needs no id parsing for correctness - parents come from the registry's
exact ``parent_id`` links. Output files are written next to the registry unless
``--stdout`` is given.

    python3 scripts/lineage_report.py --project-out-dir /data/runs/proj \
        --seq-width 12
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.registry import Registry  # noqa: E402


def build_tree(registry):
    """Return (roots, children) using exact parent links."""
    children = {}
    roots = []
    known = set(registry.molecules.keys())
    placeholders = {}
    for mid, row in list(registry.molecules.items()):
        parent = row.get("parent_id") or ""
        if parent and parent != mid:
            children.setdefault(parent, []).append(mid)
            if parent not in known and parent not in placeholders:
                # g0 segment or r1-rfd3 task key: synthesize a placeholder node
                placeholders[parent] = {
                    "molecule_id": parent, "round": "0", "parent_id": "",
                    "status": "origin", "sequence": "", "iptm": "", "esm_score": "",
                    "backbone_job": "", "pred_output_id": "", "final_path": "",
                    "tag": "",
                }
                roots.append(parent)
        else:
            roots.append(mid)
    for parent, row in placeholders.items():
        registry.molecules.setdefault(parent, row)
    for parent in children:
        children[parent].sort()
    return sorted(set(roots)), children


def node_label(row, seq_width, with_sequence=True):
    bits = []
    rnd = row.get("round") or "?"
    is_origin = str(rnd) == "0"
    bits.append("R{0}".format(rnd) if not is_origin else "origin")
    if row.get("iptm"):
        try:
            bits.append("ipTM={0:.2f}".format(float(row["iptm"])))
        except ValueError:
            bits.append("ipTM={0}".format(row["iptm"]))
    if row.get("esm_score"):
        try:
            bits.append("ESM={0:.2f}".format(float(row["esm_score"])))
        except ValueError:
            bits.append("ESM={0}".format(row["esm_score"]))
    if row.get("status") and not (is_origin and row.get("status") == "origin"):
        bits.append(str(row["status"]))
    label = "{0} [{1}]".format(row.get("molecule_id", "?"), ", ".join(bits))
    if with_sequence and seq_width and row.get("sequence"):
        label += " {0}".format(str(row["sequence"])[:seq_width])
    return label


def write_ascii_tree(path, registry, roots, children, seq_width, with_sequence):
    lines = []

    def walk(node_id, prefix, is_last):
        row = registry.molecules.get(node_id, {"molecule_id": node_id})
        connector = "`- " if is_last else "|- "
        lines.append(prefix + connector + node_label(row, seq_width, with_sequence))
        kids = children.get(node_id, [])
        for index, kid in enumerate(kids):
            extension = "   " if is_last else "|  "
            walk(kid, prefix + extension, index == len(kids) - 1)

    for root in roots:
        walk(root, "", True)
        lines.append("")
    text = "\n".join(lines).rstrip() + "\n"
    if path:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
    return text


def write_mermaid(path, registry, roots, children, seq_width, with_sequence):
    alias = {}
    for index, mid in enumerate(sorted(registry.molecules.keys())):
        alias[mid] = "n{0}".format(index)
    by_round = {}
    for mid, row in registry.molecules.items():
        by_round.setdefault(str(row.get("round") or "0"), []).append(mid)

    lines = ["flowchart LR"]
    for rnd in sorted(by_round, key=lambda r: int(r) if r.isdigit() else 999):
        lines.append('  subgraph R{0}["Round {0}"]'.format(rnd))
        for mid in sorted(by_round[rnd]):
            row = registry.molecules.get(mid, {"molecule_id": mid})
            label = node_label(row, seq_width, with_sequence).replace('"', "'")
            lines.append('    {0}["{1}"]'.format(alias[mid], label))
        lines.append("  end")
    for parent, kids in sorted(children.items()):
        for kid in kids:
            if parent in alias and kid in alias:
                lines.append("  {0} --> {1}".format(alias[parent], alias[kid]))
    text = "\n".join(lines) + "\n"
    if path:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
    return text


def write_lineage_csv(path, registry):
    columns = ["molecule_id", "parent_id", "depth", "root", "round", "tag",
               "iptm", "esm_score", "status", "sequence", "backbone_job",
               "pred_output_id", "final_path"]
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for mid in sorted(registry.molecules.keys()):
            row = registry.molecules[mid]
            chain = registry.ancestry_chain(mid)
            writer.writerow({
                "molecule_id": mid,
                "parent_id": row.get("parent_id", ""),
                "depth": len(chain) - 1,
                "root": chain[0],
                "round": row.get("round", ""),
                "tag": row.get("tag", ""),
                "iptm": row.get("iptm", ""),
                "esm_score": row.get("esm_score", ""),
                "status": row.get("status", ""),
                "sequence": row.get("sequence", ""),
                "backbone_job": row.get("backbone_job", ""),
                "pred_output_id": row.get("pred_output_id", ""),
                "final_path": row.get("final_path", ""),
            })
    os.replace(tmp, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Render the PepMiner lineage report")
    parser.add_argument("--project-out-dir", required=True)
    parser.add_argument("--out-dir", default=None, help="default: project dir")
    parser.add_argument("--seq-width", type=int, default=12)
    parser.add_argument("--no-sequence", action="store_true",
                        help="omit sequence prefixes from tree/graph labels")
    parser.add_argument("--stdout", action="store_true", help="print tree instead of writing files")
    args = parser.parse_args(argv)

    project = os.path.abspath(args.project_out_dir)
    out_dir = os.path.abspath(args.out_dir or project)
    registry = Registry(project)
    if not registry.molecules:
        sys.stderr.write("no molecules in registry; nothing to report\n")
        return 0

    roots, children = build_tree(registry)
    seq_width = 0 if args.no_sequence else args.seq_width

    if args.stdout:
        sys.stdout.write(write_ascii_tree(None, registry, roots, children, seq_width,
                                          not args.no_sequence))
        return 0

    tree_path = os.path.join(out_dir, "lineage_tree.txt")
    mmd_path = os.path.join(out_dir, "lineage_tree.mmd")
    csv_path = os.path.join(out_dir, "lineage.csv")
    write_lineage_csv(csv_path, registry)
    write_ascii_tree(tree_path, registry, roots, children, seq_width, not args.no_sequence)
    write_mermaid(mmd_path, registry, roots, children, seq_width, not args.no_sequence)
    sys.stdout.write("wrote: {0}\n       {1}\n       {2}\n".format(csv_path, tree_path, mmd_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())

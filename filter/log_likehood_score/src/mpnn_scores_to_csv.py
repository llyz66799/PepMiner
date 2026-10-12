#!/usr/bin/env python3
"""Convert ProteinMPNN outputs into the score-CSV layout used downstream.

Alternative to ESM-IF scoring: reads the per-sequence ``score=`` values that
ProteinMPNN writes into its FASTA headers and emits one CSV per FASTA file::

    <out_dir>/<bucket>/<fasta_stem>_seq_scores.csv    # id, sequence, log_likelihood

ProteinMPNN's ``score`` is a negative log-likelihood (lower = better), while
the downstream selector ranks the ``log_likelihood`` column in descending
order. The score is therefore negated here so that higher remains better.

Row ids follow the same grammar as the ESM-IF path
(``<fasta_stem>_sample_<i>``, FASTA record order), so the downstream top-N
selector works unchanged.
"""

import argparse
import csv
import glob
import os
import re

SCORE_RE = re.compile(r"score=([-+]?[0-9.eE]+)")


def parse_fasta_records(path):
    """[(header, sequence)] in file order."""
    records = []
    header = None
    chunks = []
    with open(path) as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(chunks)))
                header = line
                chunks = []
            elif line.strip():
                chunks.append(line.strip())
    if header is not None:
        records.append((header, "".join(chunks)))
    return records


def log_likelihood_of(header):
    """Negated MPNN score: ProteinMPNN reports negative log-likelihood."""
    match = SCORE_RE.search(header)
    if not match:
        return ""
    return "{0:.4f}".format(-float(match.group(1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpnn_root", required=True, help="round's mpnn_out directory")
    parser.add_argument("--out_dir", required=True, help="output score directory")
    args = parser.parse_args()

    fasta_files = sorted(glob.glob(os.path.join(args.mpnn_root, "**", "seqs", "*.fa"), recursive=True))
    if not fasta_files:
        raise SystemExit("No FASTA files found under: {0}".format(args.mpnn_root))

    written = 0
    for fasta_path in fasta_files:
        stem = os.path.splitext(os.path.basename(fasta_path))[0]
        rel_parts = os.path.relpath(fasta_path, args.mpnn_root).split(os.sep)
        bucket = rel_parts[0] if len(rel_parts) >= 3 else ""

        out_subdir = os.path.join(args.out_dir, bucket) if bucket else args.out_dir
        os.makedirs(out_subdir, exist_ok=True)
        out_path = os.path.join(out_subdir, stem + "_seq_scores.csv")

        records = parse_fasta_records(fasta_path)
        with open(out_path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["id", "sequence", "log_likelihood"])
            for i, (header, sequence) in enumerate(records):
                writer.writerow(["{0}_sample_{1}".format(stem, i), sequence, log_likelihood_of(header)])
        written += 1

    print("MPNN score CSVs written: {0} files -> {1}".format(written, args.out_dir))


if __name__ == "__main__":
    main()

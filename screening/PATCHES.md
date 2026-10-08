# Integration patches vs. the upstream `PepMiner_filter` copy

`screening/` is a copy of `the upstream PepMiner_filter checkout` (kept read-only
as the upstream reference). Everything else about the filter is unchanged; all
adaptation happens via the generated `filter_config.yaml`. The few code patches
below are marked in-file with `integration patch`.

| File | Patch | Why |
|---|---|---|
| `affinity_filter/src/get_dG_batch.py` | `InterfaceAnalyzerMover.set_interface("A_B")` → find the fold-tree jump connecting a ligand chain and use `set_interface_jump(jump)` | PyRosetta 2026 removed the string overload; the `DockingPartners` route parses but silently yields an **empty interface (dG = 0.0)** in this build. Verified on real structures: dG 108.6 / 3.6 REU before relax, −42…−55 after. |
| `affinity_filter/src/merge_results.py` | `get_base_id()` no longer uses `os.path.splitext` (which ate the last `.R2_0002` generation segment as an "extension" for extension-less sources like the EHIGN pdbid column); strips only known `{.pdb,.ent,.cif,.pdb.gz,.cif.gz}` suffixes | Molecule ids contain dots. Without this, the inner merge intersects only ids that have no further generations → every descendant molecule was dropped (observed: 3 candidates → 1-row merge). |
| `affinity_filter/src/protein_sequence_clustering_kmeans.py` | skip UMAP embedding for pools < 5 and fall back to the rank-distribution plot; only run the silhouette k-selection when `n >= 3` | UMAP's spectral init calls `eigsh(k=n_components+1)` which needs more samples than components (crashes for tiny pools); silhouette needs `2 <= k <= n-1`. |
| `affinity_filter/src/protein_sequence_clustering_hdbscan.py` | same UMAP guard | same reason. |

Environment/device/clustering parameters need **no** patches: they are injected
by `scripts/run_screening.py` into the generated config (`pm_base` for the
rosetta/pymol/base roles, `pm_ehign` for EHIGN, `device: cuda:0` on this
single-GPU machine, k clamped to the candidate pool size).

Known first-run cost: the EHIGN prediction does one-off CUDA **PTX JIT**
compilation for this Blackwell GPU with torch 1.12/cu116 (~10 min; cached in
`~/.nv/ComputeCache` afterwards).

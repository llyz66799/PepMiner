# PepMiner

**Automated multi-round design and affinity screening of peptide binders**

## Summary

PepMiner is a computational framework for the automated, iterative design of
peptide binders against a protein target of interest. Given a target structure
and a user-defined designable region for the binder, the framework cycles
between backbone generation (**AlphaFold3** or **Protenix**, optionally
augmented by **RFdiffusion**), sequence design (**ProteinMPNN**; candidates can
additionally be rescored with **ESM-IF**), structure prediction-based
validation and confidence filtering (**ipTM**) with pLDDT-guided masking, generating
successive generations of candidate peptides until a target number of
high-confidence designs is reached. An optional screening module ranks the
final designs by a consensus of Rosetta interface energetics (dG), EHIGN-PLA
predicted binding affinity and ipTM, with sequence clustering, and can also be
applied to previously completed design runs.

> This repository accompanies the manuscript *AI-guided functional peptide
> discovery through integrating structure optimization and affinity-guided
> selection*. If you use PepMiner, please cite it (see [Citation](#citation)).

## Method overview

<p align="center">
  <img src="assets/pipeline_overview.jpg" alt="PepMiner workflow: input protein and peptide design region; the iterative design cycle (AF3/PX/RFdiffusion backbone generation, ProteinMPNN sequence design, ESM-IF scoring, filter, mask); the affinity filter (Rosetta dG, EHIGN-PLA affinity, ipTM, consensus rank, sequence clustering); and the output peptide binders" width="70%">
</p>

**Iterative design.** Each round couples backbone generation (AlphaFold3 or
Protenix, optionally augmented by RFdiffusion), sequence design with
ProteinMPNN (candidates are ranked by their ProteinMPNN scores, or
optionally rescored with ESM-IF), validation by structure prediction, and
ipTM filtering; the lowest-confidence positions of retained designs are masked
(pLDDT-guided) to seed the next generation.

**Affinity screening.** The optional screening module ranks the final candidate
pool by a consensus of Rosetta dG, EHIGN-PLA binding affinity and ipTM, and
reports sequence clusters. It runs within the design workflow
(`screening.enabled: true`) or independently on any completed run directory
(integration details in `screening/PATCHES.md`).

**Lineage and reproducibility.** Every molecule is assigned a single immutable
identifier at creation (e.g., `10_15-pep1.R1_0007.R2_0002`); ancestry and
provenance are recorded in one registry with per-stage manifests, and no stage
parses another stage's file names. Interrupted runs resume deterministically,
and a tiered automatic cleanup removes intermediate artefacts not required for
reproduction.

## Installation

```bash
bash setup.sh
```

The script creates all conda environments and installs the third-party tools
into `tools/`; AlphaFold3 is pinned to the revision used in this work
(v3.0.4+15, commit `97d20234c`) with the required `drop_missing_sequence=False`
patch applied. The script is idempotent and contains the exact version-pinned
commands for every step. Initial setup requires substantial downloads
(AlphaFold3 sequence databases), and the first EHIGN-PLA inference compiles CUDA
kernels for the local GPU (~minutes; subsequently cached in
`~/.nv/ComputeCache`).

To reuse an existing AlphaFold3 / RFdiffusion installation instead of
re-downloading large files:

```bash
bash setup.sh --af3-db /path/to/af3/databases \
              --af3-params /path/to/af3/Parameters \
              --rfd3-ckpt /path/to/rfd3_latest.ckpt
```

The given paths are linked into `tools/` (nothing is copied) and the
corresponding downloads are skipped; use the same paths for `tools.af3_db_dir`,
`tools.af3_model_dir` and `tools.rfd3_ckpt` in the config. `bash setup.sh
--help` lists all options.

To be obtained separately:

| item | note |
|---|---|
| AlphaFold3 model parameters | gated [download](https://storage.googleapis.com/alphafold3/af3.bin.zst) from Google, place under `tools/af3/Parameters` |
| PyRosetta license | free for non-commercial use (https://www.pyrosetta.org) |
| EHIGN-PLA | not required — code and trained weights are bundled (`screening/tools/EHIGN_PLA`, MIT) |

### Environments

| env | role | key contents |
|---|---|---|
| `pm_base` | orchestration + screening (rosetta/pymol/base roles) | pandas, pyyaml, biopython, tqdm, pymol-open-source, pyrosetta, matplotlib, seaborn, scikit-learn, umap-learn |
| `pm_af3` | AlphaFold3: MSA, backbone, prediction | AF3 + hmmer, GNU parallel |
| `pm_px` | Protenix: backbone, prediction | protenix |
| `pm_rfd3` | RFdiffusion backbone generation | rc-foundry[rfd3] + checkpoint |
| `pm_mlfold` | ProteinMPNN sequence design | torch 1.13 / CUDA 11.7 |
| `pm_inverse` | ESM-IF scoring | torch 1.13, esm, biotite |
| `pm_ehign` | EHIGN-PLA screening affinity model | torch 1.12.1+cu116, dgl 0.9.1, torch-scatter family, rdkit, pymol, openbabel |

## Configuration

Start from the annotated `config/config_template.yaml`; key sections:

| section | what it controls |
|---|---|
| `workflow` | backbone tool (`af3`/`px`), prediction tool, RFdiffusion on/off |
| `inputs` | target name, patterns file, MSA templates (AF3/Protenix) |
| `identity` | lineage-id tag, serial/batch width |
| `backbone`, `sequence_design`, `structure_prediction`, `filter` | per-round design parameters (counts, temperatures, top-N, thresholds, masking) |
| `esm_scoring` | candidate ranking: `enabled` (false = ProteinMPNN scores; true = ESM-IF rescoring), `chain` |
| `storage.cleanup` | tiered cleanup: `minimal` / `standard` / `aggressive` (+ overrides) |
| `safety` | `forbidden_roots` (trees the pipeline refuses to write into) |https://github.com/llyz66799/PepMiner/blob/main/README.md
| `screening` | screening: `enabled`, `source` (`final`/`history`), env names, parameters |

Patterns files define the designable regions of the binder:

```json
[ {"id": "pep1", "pattern": "X{10-15}"} ]                 // free 10–15-mer
[ {"id": "pep1", "pattern": "EVQX{8-12}WVRQX{6-7}"} ]   // scaffolded design
```

## Usage

```bash
conda activate pm_base
python pipeline.py --config config/my_config.yaml      # full design run
```

With `screening.enabled: true`, screening runs automatically on the final pool
when the design loop finishes (non-fatal on screening errors).

Standalone screening on any completed run:

```bash
python3 scripts/run_screening.py --project-out-dir runs/my_run \
    [--source final|history] [--dry-run]
```

`--source final` (default) screens the `result_final_*` pool, `history` screens
every candidate in `history_pdb/`; `--dry-run` writes only the config. Re-runs
skip work already covered by `merged_metrics.csv`.

Utilities:

```bash
python3 scripts/lineage_report.py --project-out-dir runs/my_run     # lineage.csv + tree + mermaid
python3 scripts/cleanup.py --work-dir runs --round 1 --stage pred_filtered --dry-run
python3 scripts/verify_run.py --project-out-dir runs/my_run --config config/my_config.yaml
```

Resume: re-run the same command — completed stages are skipped via stage markers
and manifests; molecule ids are stable across restarts.

## Outputs

```
runs/<target>/
├── registry.csv                # one row per molecule (ids, ancestry, metrics, status)
├── backbone_jobs.csv           # one row per backbone job (parent, batch, tool)
├── history.csv / history_pdb/  # candidates that passed the ipTM threshold
├── result_final_<N>/           # final designs + final_summary.csv
├── lineage.csv / lineage_tree.txt / lineage_tree.mmd
├── cleanup_report.jsonl        # cleanup actions + bytes reclaimed
├── round<N>/                   # per-round working data (manifests, pdbs, results)
└── screening/                  # Rosetta dG + EHIGN affinity + ipTM ranking
    ├── screening_summary.csv   #   joined with registry (molecule_id, parent, round, total_rank)
    ├── merged_metrics.csv      #   consensus ranking of dG / affinity / ipTM
    ├── rosetta_energy_results.csv / ehign_pred.csv
    └── kmeans_umap_results.csv (+ .png)   # sequence clustering
```

## Identifiers and lineage

```
10_15-pep1.R1_0007.R2_0002
└─tag─┘ └ pattern id         └ round 1 molecule #7 → its round-2 child #2
```

The tag is derived from the patterns filename
(`design_pep_X_patterns_10_15.json` → `10_15`); backbone jobs are
`<parent>_b<NN>` with the batch recorded in `registry.csv:backbone_job`.
Identifiers are assigned once, never renamed, and all lookups are exact.

## Availability

The design pipeline, the screening module, and the bundled EHIGN-PLA model
(MIT, © 2023 Weihe Zhong) are distributed in this repository. AlphaFold3 model
parameters are subject to the AlphaFold3 terms of use and are not
redistributed; all third-party tools are governed by their respective licenses.

## Citation

If you use PepMiner, please cite the accompanying manuscript:

> *AI-guided functional peptide discovery through integrating structure
> optimization and affinity-guided selection*

## License

The bundled `screening/tools/EHIGN_PLA` keeps its own license (MIT, © 2023
Weihe Zhong); the design-stage tools are installed separately and governed by
their own licenses — review them before use (notably the AlphaFold3 model
parameters terms of use).

## Acknowledgements

PepMiner builds on
[AlphaFold3](https://github.com/google-deepmind/alphafold3),
[Protenix](https://github.com/bytedance/Protenix),
[RFdiffusion](https://github.com/RosettaCommons/foundry),
[ProteinMPNN](https://github.com/dauparas/ProteinMPNN),
[ESM / ESM-IF](https://github.com/facebookresearch/esm), PyRosetta and the
EHIGN-PLA model (Weihe Zhong, 2023). We thank the authors for making their work
available.

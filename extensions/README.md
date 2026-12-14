# Additional analyses and numerical data

This directory accompanies *When does the evaluation grid change a Dice ranking? Sampling and the limits of coarse mask summaries* by Yongzhi Li. It is also distributed as a standalone [download](https://github.com/chnoorlee/dice-grid-evaluation/releases/download/v1.1.0/Dice_extensions_v1.1.0.zip).

## Check the stored measurements

Run the following in this directory using Python 3.9 or later. Only the standard library is needed.

    python -B verify_extensions.py

The script checks the file digests, recalculates FLARE22 and stroke outcomes from paired margins, counts hippocampal ledger entries and checks the AMOS22 summary. It does not regenerate segmentations or independently verify every optimization result. The separate [original check](../verify_release.py) in the full repository covers the earlier experiments.

| Question | Records | Scope |
| --- | --- | --- |
| Which hippocampal comparisons permit opposite winners? | [Order ledger](Reproducibility/lattice/final/orders_ledger.csv) | 12,000 comparisons. Unresolved searches remain unresolved. |
| Can two fixed predictions be ordered from the reference summary? | [AMOS22 results](Reproducibility/amos_lattice/results/summary.csv) | Distinguish the fractional and center-based summaries. |
| How do grid and aggregation rules affect the polyp comparisons? | [Results](Reproducibility/competition/results/) | The public prediction maps were re-evaluated. The challenge rankings were not reconstructed. |
| How do the stroke margins transfer? | [ISLES](External_validation/eval/results/ISLES_margins.csv), [SOOP primary](External_validation/eval/results/SOOP_margins.csv), [SOOP follow-up](External_validation/eval/results/paired.csv) | 52 held-out entries, 256 external entries and 96 further entries from the same SOOP source. The follow-up was post hoc. |
| Does rescoring close cases settle the mean decision? | [FLARE22 scores](External_validation/ct/results/scores.csv) and [aggregate analysis](External_validation/ct/results/aggregate.json) | The primary rule replaces center margins of magnitude at most 0.02 with physical margins. The aggregate analysis was exploratory. |

See the [archive and segmentation notes](Reproducibility/README.md) and [external validation notes](External_validation/README.md) for protocols, detailed tests, dependencies, limitations and source access. Their original filenames and internal records are retained. Use a working copy when rerunning analyses. Commands that request PATH_TO_V1 can use the root of the full repository for the original data tables.

## Recreate the additional numerical plots

From this directory, create an empty folder named check. Use NumPy, SciPy, pandas and Matplotlib (3.10.8 for the archived figures). The last study plot uses the unmodified external archive from this release. Download [External_validation.zip](https://github.com/chnoorlee/dice-grid-evaluation/releases/download/v1.1.0/External_validation.zip) to this directory first.

    python plots/mechanisms.py --out check
    python plots/hippo.py --pdf check/hippo_decisions.pdf
    python plots/transfer.py --out check/transfer.pdf
    python plots/mean_path.py --out check/mean_path.pdf
    python plots/study.py --out check --archive External_validation.zip
    python graphic/analysis/graphical_abstract.py --output check

The plot scripts cover the numerical panel of Figure 1, Figures 2–5, 10, 12–15 and the graphical abstract. Source image panels require separate access to the corresponding images and segmentation outputs.

## Access and attribution

The files contain analysis code, public dataset case codes, hashes, counts and derived scores. No scan volumes, voxelwise prediction arrays, raw mask collections, trained weights or private reconstruction bundles are included. Source access and reuse remain subject to the original terms. The [FLARE22 record](https://doi.org/10.5281/zenodo.7860267) restricts additional organ annotations to research use. See the [repository notes](https://github.com/chnoorlee/dice-grid-evaluation/tree/v1.1.0#data-access-and-terms) for AMOS22. No rights over third-party datasets or models are granted by this archive.

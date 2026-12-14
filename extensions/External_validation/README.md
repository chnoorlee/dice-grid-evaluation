# External data and decisions about Dice margins

Review copy, 14 December 2026. These analyses extend the companion Reproducibility.zip. Their target is a comparison of two recorded segmentations against a reference in physical space. The fixed three-way rule for a margin A minus B favors A above 0.005 + 1e-9, favors B below its negative and otherwise records an in-band decision. This tolerance is descriptive. No result establishes clinical equivalence or patient benefit.

## What this archive contains

- [SOOP primary selection](soopdata/README.md) documents ranks 1–256 and [additional selection](soop_extra/README.md) documents 257–352 of 1,451 usable path triples in [OpenNeuro ds004889 v1.1.2](https://doi.org/10.18112/openneuro.ds004889.v1.1.2). All selected cases entered their respective analyses. Public release identifiers appear in the numerical records. Array hashes permit exact-copy screening only.
- [External stroke protocol](eval/PROTOCOL.md) describes transfer of the four original frozen ensembles and an audit of three-way decisions. The primary comparison is U-W minus P-N. The 52 ISLES cases are the known center-held-out panel. SOOP supplies a different geographic source. [Additional numerical checks](eval/SECONDARY.md) and the [traversal experiment](eval/REVERSE.md) document secondary analyses.
- [Paired follow-up](eval/PAIRED.md) compares released inputs with image-only brain extraction on a separate 96 from the same SOOP site. It was designed after the poor primary transfer. [Output control](eval/OUTPUT_CONTROL.md) applies the same brain region only to predictions. These arms share cases. Do not pool them or count the later panel as a second external hospital.
- [Abdominal CT](ct/README.md) covers the [FLARE22 labeled training release](https://doi.org/10.5281/zenodo.7860267), used here only for evaluation, and the AMOS22 development analysis. All 50 scans and 12 shared organs were retained. Prior exposure of upstream models cannot be excluded. The secondary adrenal rule and the post hoc aggregate analysis are identified separately.
- [Mean decisions](eval/MEAN_CHECK.md) describes an exploratory replay of existing intervals and a tolerance sweep. It records a numerical amendment after checking containment. The primary protocols were internal plans. No public preregistration is claimed. Dates and digests in local records do not establish independent timestamps.
- SHA256SUMS.txt lists all other files with SHA-256 digests. Preserve bytes and line endings. This archive excludes images, voxel predictions, checkpoints, download caches and machine logs.

## Rebuild tables and plots offline

Extract in a new working directory. Verify the manifest before running commands, since summaries overwrite generated outputs. With GNU coreutils use the following command from the extracted root.

    sha256sum -c SHA256SUMS.txt

The offline replay used Python 3.14.3, NumPy 2.4.4, SciPy 1.17.1, pandas 2.3.3, Numba 0.65.1, NiBabel 5.5.0 and Pillow 12.2.0. Matplotlib 3.10.8 was used for figures. The offline calculations require no GPU or source images. Execute from this directory, in the order shown.

    python -B soopdata/verify.py
    python -B soop_extra/verify.py
    python -B eval/summarize.py
    python -B eval/secondary.py
    python -B eval/reverse.py
    python -B eval/paired_summary.py
    python -B eval/output_control.py
    python -B eval/mean_check.py
    python -B eval/test_fast.py
    cd ct
    python -B -m unittest test_ct -v
    python -B summarize.py both --amos original/amos22_scores.csv
    python -B addendum.py
    python -B aggregate.py
    cd ..

The source package Manuscript_LaTeX.zip includes the figure scripts. Replace PAPER with the extracted source directory. Run from this archive's root.

    python PAPER/plots/transfer.py --source eval/results/transfer.csv --out transfer.pdf
    python PAPER/plots/mean_path.py --source eval/results/mean_path.csv --out mean_path.pdf

The tables below identify principal outputs. CT files are relative to ct/results and MRI files to eval/results.

| Report | Numerical records |
|---|---|
| Figure 11, Table A12 | scores.csv, development.csv, summary.json, pairwise.csv, transfer.csv |
| MRI checks and Table A13 | device.csv, secondary.json, timing.csv, reverse_summary.json, reverse.csv, enclosure.csv |
| Table A14 | paired.csv, paired_summary.json, output.csv, output_summary.json |
| Figure 12 and Table A16 | mean_check.json, mean_path.csv, the two CT score files, MRI paired and enclosure records |
| Tables 7 and A15 | flare_external.json, amos_development.json, policy_addendum.json, aggregate.json |

ISLES and primary SOOP had 4/51 and 0/214 eligible strict reversals. The primary SOOP shift was 0.00165. The additional paired shift rose from 0.00120 to 0.01978 with input masking. In FLARE22 two of 564 eligible comparisons reversed. The center-margin rule requested 136/600 physical recomputations. It left one three-way discrepancy and a different aggregate classification at 0.005. Of the five tolerances in the sweep only 0.005 produced that aggregate discrepancy.

## Research scoring utilities

Use binary 0/1 three-dimensional NIfTI masks with explicit millimeter units and a shared physical coordinate system. The second prediction must use the exact reference shape and affine. If both qform and sform are present they must agree at grid corners within 0.005 mm. The command-line checks are stricter than the source-specific headers documented in the study. Reconcile geometry from acquisition metadata before use. Do not silently replace transforms to bypass a mismatch.

    python eval/fast.py reference.nii.gz first.nii.gz second.nii.gz
    python eval/fast.py reference.nii.gz first.nii.gz second.nii.gz --method smaller
    python eval/fast.py reference.nii.gz first.nii.gz second.nii.gz --method reverse_hybrid
    python eval/enclose.py reference.nii.gz first.nii.gz second.nii.gz
    python eval/decision.py reference.nii.gz first.nii.gz second.nii.gz --method hybrid

The default traverses the reference foreground for full geometric clipping. The smaller option selects the smaller foreground. The hybrid commands use 64 subcell midpoints per positive reference voxel with full clipping near a decision boundary. Their estimates are uncertified. Matching case decisions does not imply accurate mean scores. The enclosure program tests a geometric interval before invoking clipping. Timings cover warm scoring on loaded masks. They exclude compilation, inference and file access.

For a mean decision the function decide in eval/mean_check.py accepts a mapping of unique keys to (lower, upper) intervals, an obtain(key) callback for full margins, a tolerance and a width-order flag. Supply valid enclosures for every case in advance. The replay pads the original floating-point endpoints as documented in MEAN_CHECK.md. It sums stored binary values using rational arithmetic. The result gives a decision and a remaining interval. Reporting an exact mean still requires the actual scores. In the masked-input replay, width-first selection used 75 full U-W intersections versus 95 by identifier, after computing all 96 intervals and all P-N scores. These are call counts. Bound construction can cost more than direct clipping.

## Image-level replication requires separate inputs

Follow the three cohort READMEs above for data terms, preparation and CT commands. Use a separate copy for inference and keep the immutable archived results. For MRI place the contents of Reproducibility.zip in a sibling folder named advance_20261212. The development scores and original input audit are then under ../advance_20261212/geometry/results/. The verify commands also accept --audit ../advance_20261212/geometry/results/input_audit.json and --cache private/soop or --cache private/soop_extra for the corresponding cohort.

Full replay of the original fitted models additionally requires the following items outside the distributed records.

- The original ISLES-2022.zip under ../advance_20261212/private/ and the 52 original prediction bundles and hashes.json under ../advance_20261212/private/testout/.
- The original eight weights under private/weights/, named MODEL-SEED.pt for UW, PN, UN and PW and seeds 20261212 and 20261213. The expected digests are in eval/geometry/training.json. The earlier archive documents training. Retraining may produce different checkpoints and cannot be assumed to reproduce these digests.
- The SOOP caches described in the two selection READMEs, and private/synthstrip.1.pt from the [SynthStrip distribution](https://surfer.nmr.mgh.harvard.edu/docs/synthstrip/). The expected v1 digest is given in eval/PAIRED.md. The local brain extraction implementation may differ from the distributor's command.
- An empty eval/results directory for the new run, complete QC records and clean private prediction destinations. Keep the archive's original eval/results tree in another copy. Do not mix output from different software or weight configurations.

The lesion inference run used PyTorch 2.12.0.dev20260408+cu128 on an RTX 5070 Laptop GPU, a float16 input cache and float32 lesion inference. Brain extraction used float16. Set NUMBA_NUM_THREADS=6 and OPENBLAS_NUM_THREADS=1 before launching the timing scripts. The paired job resumed after memory interruptions at 64 and 76 scans. The final run limited OMP_NUM_THREADS and MKL_NUM_THREADS to 1. All 96 prediction records passed digest checks.

    python eval/infer.py --check
    python eval/infer.py
    python eval/audit.py
    python eval/device.py
    python eval/timing.py
    python eval/enclose.py --study
    python eval/reverse.py --measure
    python eval/paired.py
    python eval/paired_score.py
    python eval/output_control.py --measure

Wait for each command to complete. The two scoring workers poll for completed prediction files and can wait indefinitely if inference is incomplete. Use the offline commands above to summarize the resulting records, adding --check-inputs to eval/secondary.py to verify the private predictions. Timings depend on hardware and concurrent work. The released numerical replay does not repeat image inference or independently verify upstream training data.
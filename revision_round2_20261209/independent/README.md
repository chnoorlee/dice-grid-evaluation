# Independent audit of the three oblique Mindboggle volumes

The existing reference-center scores and the five strict reversals reproduce under a second implementation that never calls the original clipping or subdivision routines. The audit scores two hemispheres in each of three volumes with two candidates. The two input archives supply six prediction files, three manual label files and three T1 files.

## Scores and boundary mechanism

The program uses each NIfTI active voxel-to-world map to locate points in the other lattice. Outside the arrays it assigns background. SciPy center sampling reproduces all twelve published reference-center Dice values exactly. A second point-lookup implementation confirms every reference-center intersection count. The volume calculation integrates over every manual-positive cell and retains the full native physical volumes in the denominator. Independent midpoint estimates at 4, 8 and 16 samples per axis differ from the previously archived polyhedral scores by at most 0.001751, 0.000382 and 0.000118 Dice, respectively. These are measured differences, not formal error bounds. At the finest resolution all six directions and five strict reversals reproduce. Twins-2-1 right changes direction with a geometric margin below the strict 0.005 threshold.

| Volume and side | FastSurfer center Dice | Independent 16³ Dice | Polyhedral Dice | Manual-positive cells with mixed subcell samples |
|---|---:|---:|---:|---:|
| Afterthought-1 left | 0.950018 | 0.855071 | 0.854954 | 57.70% |
| Afterthought-1 right | 0.946692 | 0.854355 | 0.854239 | 57.38% |
| Twins-2-1 left | 0.954508 | 0.858579 | 0.858488 | 59.13% |
| Twins-2-1 right | 0.949471 | 0.856148 | 0.856061 | 59.06% |
| Twins-2-2 left | 0.943962 | 0.851595 | 0.851500 | 60.34% |
| Twins-2-2 right | 0.942760 | 0.850645 | 0.850548 | 60.90% |

For FastSurfer, changing only the denominator from sampled foreground volumes to native foreground volumes accounts for −0.0152 to +0.0161 Dice points when decomposing center Dice minus geometric Dice. Replacing the center intersection by the 16³ estimate, using that same native denominator, accounts for 9.23–9.58 points. Within manual foreground, the partly occupied reference cells whose centers are FastSurfer-positive lose 23,206–26,281 reference-cell equivalents. Partly occupied cells whose centers are FastSurfer-negative restore only 2,575–3,105. The ranges span the six endpoints. One Dice point equals 0.01 in the unit-score scale. SynthSeg has the reference shape and nearly identical geometry. Its polyhedral Dice is within 0.0000013 of center Dice in every hemisphere.

## Header and label provenance

The three manual reference headers and three FastSurfer headers use sform code 2 and qform code 0. T1 and SynthSeg have both codes 1. Their active sforms match one another for each case, and differ from the manual reference by at most 0.000025 mm across the field-of-view corners. The manual headers leave units unspecified, with shape, orientation and spacing consistent with the millimetre-declared T1s. The largest corner discrepancy between coded qform and sform within any T1 is 0.00134 mm.

FastSurfer outputs are 256³ with 1 mm spacing and LIA orientation. The strict conform rule in the fixed FastSurfer revision preserves the world location at index `shape / 2`. Relative to the corresponding input T1, these output centers differ by 0.00000475, 0.00000146 and 0.00000315 mm in case order. After removing the orientation permutation and signs, the approximate relative rotations are 7.24°, 18.35° and 23.16°. The local evaluation script supplies T1 alone to FastSurfer. Its converter takes the integer values and affine from `aseg.auto_noCCseg.mgz` and writes a NIfTI. [Conform implementation in the pinned FastSurfer revision](https://github.com/Deep-MI/FastSurfer/blob/6fa0b027267b9557414d23d8986b3aaf1e22022c/FastSurferCNN/data_loader/conform.py#L1167)

The Mindboggle release script runs nearest-neighbor, header-based transfer from FreeSurfer space to native T1 space. It then retains the DKT codes used for the manual cortex endpoint. Its SHA-256 in the frozen mirror is `e9145207d74e0fe591060fca9ad7ddf762dd1b340879a48aa55820b887ce5628`. This history helps explain strong agreement when sampling FastSurfer on the released reference centers. Both the geometry of the published hard labels and their annotation history matter when interpreting this large difference. [Mindboggle release script](https://huggingface.co/datasets/MedOtter/Mindboggle-101/blob/d7f19a94c8d93488d345bd36a3fa41ef39f8c589/code_repostprocess_Mindboggle101.py#L165) · [Official release](https://doi.org/10.5281/zenodo.22070005)

A grid-origin check uses only manual labels and the archived FastSurfer grid geometry. For each candidate-grid cell we collect every manual reference center mapping to it. When manual labels disagree among these centers, no single binary label for that candidate cell can reproduce all of them under nearest-center sampling. The archived origin produces only 1–5 conflicting cells per hemisphere. A half-cell shift along any one candidate axis produces 260–8,140 such cells across the 18 hemisphere-by-axis combinations. Shifting all three axes by half a cell produces 1,162–11,633 per hemisphere. Each hemisphere contributes 216,473–247,926 manual-positive centers. This probes the specific half-cell alternative using the released labels. The original pre-transfer hand-labeled FreeSurfer volumes were not compared voxel by voxel. Anatomical accuracy and training-subject independence remain unverified.

## Reproduction

With Python, NumPy, SciPy, Numba and nibabel installed, run the following from the project root.

```sh
python -B revision_round2_20261209/independent/check.py
python -B revision_round2_20261209/independent/lattice_consistency.py
```

Each script verifies the twelve compressed input files against the input and prediction manifests before analysis. It reads the original local archives and unpacks only the named outputs to a temporary directory. `headers.json`, `verified_inputs.json` and `scores.csv` contain the header fields, digests, and component counts and Dice scores. `lattice_consistency.csv` contains all thirty origin-by-endpoint results. The previously archived comparison values are in `revision_20261209/oblique/native_scores.csv` and `polyhedron_scores.csv`.

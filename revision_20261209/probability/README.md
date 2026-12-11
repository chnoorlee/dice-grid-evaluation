# Continuous-score interpolation on hippocampal MRI

## Methods

This reviewer-prompted exploratory comparison used the six fixed 3D encoder–decoder checkpoints and all 100 evaluation volumes from the existing MSD Task04 split. We reconstructed each model's three-class logits and softmax probabilities and verified that all 600 native argmax segmentations agreed voxel for voxel with the archived masks. At each target center we compared nearest sampling of the native argmax with trilinear interpolation of the probabilities or logits followed by argmax. The manual annotation used the same nearest source cell in all three conditions. Border-center values extended to the outer face of the native image, with background beyond its support. Lowest channel index broke equal class scores. The comparator was the model ordering from Dice on the native hard masks.

We retained both foreground labels, all 15 model pairs and all 64 Cartesian phases at each of the two existing grid spacings. A strict reversal required opposite signs and absolute Dice differences exceeding 0.005 in both evaluations (with the original numerical tolerance of 1e-9). The denominator counts comparisons with a decisive native order, including those that became neutral after sampling. For the cohort comparison we averaged scores equally over both labels and all evaluation volumes before ranking. Phase counts describe repeated conditions on the same volumes.

## Results

Each spacing contributed 192,000 volume–label–model-pair–phase comparisons. Of these, 136,640 had a decisive native order. The three corresponding reversal counts were as follows.

| Target spacing in native voxels | Nearest hard label | Trilinear probability, then argmax | Trilinear logit, then argmax |
|---|---:|---:|---:|
| (2,2,2) | 11,192 (8.19%) | 14,015 (10.26%) | 17,283 (12.65%) |
| (2,2,4) | 17,896 (13.10%) | 19,775 (14.47%) | 22,634 (16.56%) |

At (2,2,4), the nearest and probability evaluators shared 9,876 reversals. A further 8,020 occurred only with nearest sampling and 9,899 only with probability interpolation. Of the 2,135 distinct volume–label–model pairs having a decisive native order, 1,690, 2,002 and 2,027 reversed in at least one phase under the three methods, respectively. These counts depend on the tested range of phases. At the cohort level, only three of the 15 native model comparisons exceeded the deadband. Across their 192 pair–phases, no strict cohort reversal occurred under any of the three evaluators at either spacing. Case-level reversals therefore persisted under interpolation of genuine model probabilities and logits in this panel. The measurements do not establish a leaderboard change or identify a generally superior interpolation rule.

## Reproduction

Run these commands in the project root, with the original 8 December model package extracted into that root and the original Task04 archive at `data/Task04_Hippocampus.tar`. In the frozen workspace the source package is `revision_20261208/Extension_Reproducibility.zip`. It supplies the six model states, archived hard predictions, phase ledger, split and model code. The MRI archive is a separate input listed with source URL and checksum in `revision_20261208/extension_inputs.csv`. All required source-file digests and the exploratory plan digest appear in `LOCK.json`. The replay used Python 3.14.3, PyTorch 2.12.0.dev20260408+cu128, NVIDIA GeForce RTX 5070 Laptop GPU, NumPy 2.4.4 and SciPy 1.17.1. pandas 2.3.3 summarized the outputs.

    python revision_20261209/probability/evaluate_scores.py --out path/to/scratch
    python revision_20261209/probability/summarize.py --out path/to/scratch

The first command replays the original preprocessing and inference implementation, verifies every saved native argmax, and writes one row for each volume, label, spacing and phase. The four groups of six columns contain native, nearest, trilinear probability and trilinear logit Dice. Dense sampling interlaces the specified phase lattices; the first evaluation volume was independently checked at every target center for all models and both score fields using SciPy's trilinear implementation. All 9,601,056 interpolated class labels agreed. The second command verifies the full archived native/nearest ledger (307,200 scores; maximum absolute difference 0) and counts decisions. It also runs on the deposited scores without GPU inference. The original protocol and hash were recorded before the continuous-score computation; this file reports the results afterwards.

## Files

- `results/scores.csv.gz` contains the 25,600 per-volume score records; `results/cohort_means.csv` contains 128 phase-level records.
- `results/summary.csv` gives full denominators and direction changes. The distinct unit is a volume–label–model pair, or a model pair in cohort analyses. `results/paired_overlap.csv` gives matched outcomes for each pair of evaluators.
- `results/replay_checks.json` and `results/prior_score_checks.json` report reproducibility checks.

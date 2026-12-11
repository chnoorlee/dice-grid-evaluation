# MSD Task01 brain-tumour external analysis protocol

This protocol is fixed before the final Dice analysis of the MSD Task01 predictions. It defines the cohort, the two candidate systems, the binary tumour-region endpoints, the comparison grids, and the analysis. Predictions and scores are produced only after this file is hashed. No case is selected, excluded, or reweighted on the basis of prediction quality.

## Cohort

The cohort is the fold-0 validation split of Medical Segmentation Decathlon Task01 (BrainTumour), a BraTS 2016/2017 subset distributed with the MSD archive. Each case provides a four-dimensional NIfTI image with channels FLAIR, T1w, T1gd, and T2w, and a three-dimensional manual label map with values 1 (peritumoral edema), 2 (non-enhancing tumour), and 3 (enhancing tumour). Images are 1 mm isotropic and skull-stripped. The archive and `dataset.json` identify the source and licence (CC BY-SA 4.0). The cohort is independent of UltraCortex and Mindboggle-101.

We use the 97 cases for which the released nnU-Net fold-0 model provides out-of-fold predictions. These cases were not used to fit that model. The released MSD archive contains 484 labelled training cases; this analysis uses the 97-case held-out fold and does not reuse the nnU-Net training cases for candidate B. All 97 cases are used. A case is excluded only if its image or label is missing, its affine is non-finite, the reference endpoints are all empty, or the image cannot be read. Exclusions are counted and reported; they are not replaced. The two binary endpoints are defined as:

- whole tumour (WT): labels 1, 2, and 3;
- enhancing tumour (ET): label 3.

A missing candidate label is scored as an empty mask. Empty candidate and empty reference follow the conventions of the primary analysis. Tumour core is not an endpoint because candidate A does not separate non-enhancing tumour from peritumoral edema.

## Candidate systems

Candidate A is HD-GLIO version 2.0, a released brain-tumour segmentation system trained on 3,220 MRI examinations from 1,450 patients in the Heidelberg and EORTC-26101 cohorts. The released parameters are used unchanged: `fold_0/model_final_checkpoint.model` (SHA-256 `298b5b019dd6b644bcc2813613f94d317da0be6f0fb7dd49213809740cc604e0`), `fold_0/model_final_checkpoint.model.pkl` (SHA-256 `8b5d159f6f80c49b4cb9b205429fe4568e31e7869a0bf66bf1a2741b18dd17d9`), `plans.pkl` (SHA-256 `8d59331b4aff6a93bd7e21e5d7c865b692721848325ffcc05bb3193f1a6ff50b`), and `postprocessing.json` (SHA-256 `f38378b06295ad000f34f1b208b642f63653e311d2b6b24891b1a296f68e4e25`). HD-GLIO writes label 1 for non-enhancing T2/FLAIR signal abnormality and label 2 for enhancing tumour. We convert those labels to a common hard-label map with value 2 for whole tumour (the union of labels 1 and 2) and value 4 for enhancing tumour (label 2). The conversion changes label values only; it does not resample, smooth, threshold, or edit the prediction.

Candidate B is the released nnU-Net fold-0 model for MSD Task01, distributed in the `MIC-DKFZ/nnUNet_msd-braintumour` repository at revision `b95a4b294635f2b586e86d2a6d3ed77be26ad363`. Its out-of-fold validation predictions are used directly; they are the released hard-label maps on the original 1 mm reference grid. The repository reports a mean foreground Dice of 0.727 for the three BraTS labels on this fold. The predictions use the MSD label values 1, 2, and 3; they are converted to a common hard-label map with value 1 for tumour core, 2 for whole tumour, and 4 for enhancing tumour before scoring. No evaluator resampling, smoothing, thresholding, or editing is applied.

Both candidates are nnU-Net-derived systems, but they were trained independently on different cohorts with different preprocessing and postprocessing. This cohort is therefore a pathology and cohort-generalisation assessment, not an additional cross-family comparison. Cross-family evidence is provided by the Mindboggle-101 analysis. Candidate A was trained on Heidelberg and EORTC data; subject-level overlap with the MSD cases cannot be excluded and is reported as a limitation. Candidate B is out-of-fold for all 97 cases.

Two other public systems were run on the 97-case cohort during engineering checks and rejected before the final analysis: the MONAI BraTS SegResNet bundle produced empty or near-empty predictions on most MSD cases, and a released SwinUNETR checkpoint produced low whole-tumour agreement. Those checks are reported as model-screening evidence. They did not select, exclude, or reweight any cohort case. HD-GLIO was retained because its outputs were non-empty and anatomically plausible; its screening Dice values are not part of the final summaries.

## Geometry and grids

The analysis uses the same geometric model and code as the primary study. Masks are unions of half-open rectangular cells in a common orthogonal frame. Relative affines are reduced to signed axis permutations; a neglected off-diagonal term is accepted only if it displaces no field-of-view corner by more than 0.005 mm. The spatial unit must be millimetres or unspecified. The exact geometric Dice is computed by separable conservative remapping. Count Dice is computed after center sampling on the reference lattice and on two coarser families with scale factors (2,2,2) and (2,2,4) relative to the reference spacing. Each coarse family uses four diagonal origins at fractions 1/8, 3/8, 5/8, and 7/8 of a cell. All comparison grids cover the full foreground support. No candidate is required to have a native spacing different from the reference.

## Endpoints and analysis

For every case, endpoint, and grid, the analysis records exact Dice for A and B, reference-lattice center Dice, coarse center Dice, the min-occupancy score, the marginal Dice-margin interval, and the joint Dice-margin interval. A strict reversal requires opposite signs of the exact and sampled margins with both absolute values above 0.005 Dice units. Interval certification uses the same float64 tolerance as the primary analysis. The primary summaries are the mean absolute center-sampling error, strict-reversal counts among eligible comparisons, the median marginal and joint interval widths, and the number of comparisons whose sign is certified. Each case contributes one native contrast and eight coarse comparisons per tumour region.

All results are descriptive for the fixed cohort, systems, and grids. No population inference is made. A sensitivity analysis excludes cases whose enhancing-tumour reference is empty. The two regions are reported separately; no multiplicity adjustment is applied to descriptive counts.

## Prerequisite checks

Before scoring, the analysis verifies input and prediction SHA-256 digests, label integrality, image/label affine agreement, and the absence of evaluator-resampled inputs. During scoring it checks foreground mass conservation on every grid, containment of the exact margin in both intervals, nesting of the joint interval in the marginal interval, and agreement of every reported certificate with its interval. The exact and sampled scores are rechecked for one case by an independent direct-intersection implementation. Any failure stops the analysis.

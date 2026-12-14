# External CT replication and a decision audit

This folder tests how the same pair of frozen segmentation pipelines changes rank when their original hard masks are sampled at reference centers. The external unit is a CT scan from a separately sourced public release. The study does not establish distinct patient identities, separation from all upstream training data, independence of research teams, performance at a new hospital, or patient benefit.

## Study materials

- PROTOCOL.md and PROTOCOL.lock.json record the internal plan and workstation UTC timestamp before inference. The SHA-256 is a local integrity check. There was no public registration. The earlier AMOS22 scores were known. The execution host clock was offset, so its filesystem timestamps were not used to order the protocol.
- results/cases.json records all 50 CTs and references, the original dimensions, label counts, file hashes and canonical voxel hashes. results/amos.csv contains rechecked image fingerprints for the 300 AMOS22 scans. results/overlap.json reports within-cohort uniqueness and cross-cohort matches.
- results/run_lock.json links the prior lock, two checkpoints, five unchanged upstream scripts under original/, new preparation and inference code, input manifest, overlap check and versions. results/geometries.json records the reference and model grid affines and file hashes. results/score_receipt.json binds the score table, its generating code, geometries and run lock.
- results/scores.csv contains one row per scan and common organ. The columns exact_a and exact_b are physical Dice. The columns native_a and native_b are center Dice on the reference-aligned lattice extended to cover foreground. The fov columns restrict centers to the stored reference field of view. The two elapsed-time columns are single-pass processing times under concurrent execution and unsuitable for speed claims.
- results/flare_external.json and results/amos_development.json include case-organ and equal-organ estimates, individual structures, adrenal subset, denominators, thresholds, paired uncertainty and the triage audit. Rates are fractions. A missing confidence limit means no resample had a valid denominator. Undefined resamples are counted.
- POLICY_ADDENDUM.md and its local lock document a secondary rule chosen after the AMOS22 analysis, during FLARE22 inference and before inspecting its scores. The policy additionally requests physical scores for both adrenal glands. Results are in results/policy_addendum.json.
- results/aggregate.json reports a post hoc sensitivity analysis of policy effects on the FLARE22 mean margin, including all 50 leave-one-scan-out estimates.
- CT images, reference masks, predicted masks, machine-specific environment directories and weights belong in private storage only. Exclude private/ and __pycache__/ from sharing.

## Sources and checks

[FLARE22 official labeled training release](https://doi.org/10.5281/zenodo.7860267), version 1.0, supplied all 50 scans. Here they were held for evaluation. The archive FLARE22Train.zip contains 1,480,326,483 bytes, MD5 f6b1a257deb8ad98eb901328b0762cc4. The CT images and pancreas annotations originate from the [Medical Segmentation Decathlon](https://arxiv.org/abs/1902.09063). The other labels are attributed to [AbdomenCT-1K](https://ieeexplore.ieee.org/document/9497733) with a research-only notice. Follow the source terms and credit both studies. The [FLARE label dictionary](https://github.com/Project-MONAI/VISTA/blob/main/vista3d/data/make_datalists.py#L151-L178) defines thirteen reference classes. The same twelve organs as in AMOS22 have matching labels in both predictors. Duodenum lacks that mapping. The locked label table is in PROTOCOL.md and score.py.

The CT audit verifies SHA-256 hashes on the original compressed bytes and separately on scaled voxel intensities in closest canonical RAS orientation. The latter hashes include three little-endian int64 dimensions followed by C-order little-endian float32 values with signed zeros normalized. This check detects equality after axis reordering and flips. It does not detect all intensity edits, cropping, interpolation, repeated visits or alternate acquisitions of a patient. All 50 and 300 fingerprints were unique within each dataset on each check and no cross-cohort match was found.

Model A is [TotalSegmentator Dataset297](https://github.com/wasserth/TotalSegmentator/releases/download/v2.0.0-weights/Dataset297_TotalSegmentator_total_3mm_1559subj.zip), run in fast mode while retaining its nominal 3 mm grid. Model B is [BTCV Swin UNETR Small](https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/swin_unetr.small_5000ep_f24_lr2e-4_pretrained.pt), using RAS ordering, 1.5 × 1.5 × 2 mm spacing, the original intensity transform and 96-voxel sliding windows. No prediction was brought back onto the CT grid before physical evaluation. Inference used the previously locked AMOS22 environment with restored checkpoint digests. Neither model was tuned on FLARE22 in this study. The [MONAI checkpoint description](https://github.com/Project-MONAI/research-contributions/blob/21ed8e57c7256834d4fbaf19579ca25ad3d135ee/SwinUNETR/BTCV/README.md#models) specifies a supervised BTCV model with no self-supervised initialization. The [TotalSegmentator v2 release](https://github.com/wasserth/TotalSegmentator/blob/v2.15.0/resources/improvements_in_v2.md#improvements-in-training-dataset) describes 1,559 images and a nonpublic extension of its training collection. We could not audit patient-level overlap with the upstream models.

## Analysis details

Grids are re-expressed by permutations, flips and origin shifts in a common orthogonal basis. Unknown NIfTI spatial units are treated as millimeters under the established AMOS22 convention. Every comparison uses the physical A-minus-B margin against the corresponding sampled margin. A strict state has absolute magnitude above 0.005 plus the established 1e-9 numerical tolerance. The denominator for the strict reversal rate is all physically strict comparisons. A reversal requires strict states in opposite directions. Raw flips use the same numerical tolerance around zero. The close subset uses a physical strict margin at most 0.02 plus tolerance. The practical triage test selects cases solely by the absolute **sampled** margin at most 0.02 and includes center ties.

An alternative cell-intersection refinement verifies physical Dice, using the same coordinate alignment and some shared geometry helpers. A direct floor-index calculation independently checks the sampled masks. This verifies numerical consistency within an implementation family. It cannot verify the anatomical correctness of a label or the clinical suitability of the model.

The fixed triage rule requests both physical scores for a selected scan-organ pair. Never and always recomputing bound the number of requests. We count scans touched and all residual disagreements across the two strict states and the in-band state. These are retrospective counts of requested comparisons. They do not estimate labor, wall time, deployment savings or clinical outcomes.

For each panel, 10,000 multinomial scan resamples with seed 20261213 share scan weights across all organs, models, scoring rules and decision policies. Percentile limits use the 2.5th and 97.5th percentiles of defined draws. Equal-organ estimates average defined organ rates or means in each draw. AMOS22 resampling preserves challenge-designated split sizes. AMOS22 analyses reduce eight repeated phase rows to a single identical pair of physical and center scores before applying the rule. The AMOS22 external-study bootstrap and this retrospective bootstrap use different seeds. The FLARE22 cohort is a single stratum. A zero-event percentile interval cannot exclude future events.

## Reproduce from distributed scores

Use a working copy of this folder as the current directory. Install Python 3.11 or later with NumPy, SciPy, nibabel and Pillow. The analysis does not need checkpoints or private images. The original AMOS22 score table is copied byte-for-byte under original/. It has SHA-256 5857a6bbfe518f8cda3a6d5d772e3bce367ae1dd61d72c414a57604ddade9e36. The optional --amos path can point to an identical score table elsewhere in the project.

    python -B -m unittest test_ct -v
    python -B summarize.py both --amos original/amos22_scores.csv
    python -B addendum.py
    python -B aggregate.py

The last two commands generate the secondary rule analysis and the post hoc check, respectively. On FLARE22 the primary rule requests 136 of 600 comparisons across 47 scans. Including both adrenal glands raises this to 230 comparisons across all 50 scans. Both policies correct both observed strict reversals and leave one three-state disagreement. There were no reversals in 1,280 of 10,000 bootstrap draws, so estimates conditional on observing a reversal warrant caution.

The post hoc analysis uses the complete 50-scan by 12-organ panel. It averages the A-minus-B margins across scans for each organ, then averages those means equally. Selected comparisons use the physical margin, and the remainder retain the center margin. The full physical margin lies in the band at −0.004269. The center (−0.009803), primary (−0.008955) and additional adrenal (−0.006123) means all favor B under the threshold rule. After omitting one entire scan at a time, the physical mean remains in the band in 43 of 50 subsets. The primary rule favors B in all 50. The subsets overlap and describe sensitivity to individual scans. They supply no independent replications or evidence of clinical superiority.

## Reproduce inference and scoring

Use a separate Linux working copy with the same line endings. Set AMOS_ROOT to the previous AMOS22 run directory or its reconstructed equivalent. That root must include amos22_lock.json, amos22_inputs.json, the 300 CT images below raw/ as identified in the manifest, and the original checkpoint files under weights/ named Dataset297_TotalSegmentator_total_3mm_1559subj.zip and swin-small.pt. Use the original AMOS22 environment, including Python 3.12.3, PyTorch 2.8.0 with CUDA, MONAI 1.5.1, TotalSegmentator 2.15.0, nnUNetv2 2.8.1, SimpleITK 2.5.8, nibabel 5.5.0, NumPy 2.2.6, SciPy 1.15.3 and Pillow 13.0.0.

Acquire the official FLARE22 archive separately. Run these commands from this folder. The last three arguments identify three available local GPU indices. Two disjoint half-cohorts use TotalSegmentator and one full cohort uses Swin. On a single GPU run the Python stages serially in the same order with CUDA_VISIBLE_DEVICES set for each model. The validation code aborts if the upstream source or weights fail their original digest checks.

    python -Bu audit.py
    bash execute.sh private/FLARE22Train.zip 0 1 3

To run serially after audit.py, use the following commands in the same environment.

    python -Bu run.py prepare
    python -Bu run.py totalseg
    python -Bu run.py swin
    python -Bu score.py
    python -Bu summarize.py flare

The execution script sets OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to one. Preserve these settings for a serial replay. GPU and library differences can change predictions. The distributed score table allows a separate exact analysis replay independent of those differences.

# How much do rankings change on the two fixed panels?

## Interpretation

This is a post hoc reanalysis of the public v1.0.0 ledgers. The original analysis team had already inspected some rank changes and small-gap subgroups before locking this expansion. These data describe two existing panels. They cannot establish a change to a competition's official standings, population-level superiority, or an effect under retraining.

## Hippocampal MRI

Each of 100 held-out volumes contributes the mean of two labels. All six networks share a training set and related designs. A raw change uses opposite signed cohort gaps outside a numerical tie tolerance of 1e−12. A strict change requires both gaps to exceed 0.005 in magnitude, with a 1e−9 numerical buffer. Every line includes 15 pairs at all 64 origins. Three of the 15 pairs satisfy the native threshold.

| Spacing | Sampling | Raw changes / 960 | Different leader / 64 | Native eligible to neutral / 192 | Strict / 192 | Individual strict / 136,640 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2×2×2 | nearest | 72 | 0 | 40 | 0 | 11,192 |
| 2×2×2 | probability | 109 | 1 | 64 | 0 | 14,015 |
| 2×2×2 | logit | 136 | 2 | 63 | 0 | 17,283 |
| 2×2×4 | nearest | 96 | 0 | 40 | 0 | 17,896 |
| 2×2×4 | probability | 113 | 1 | 59 | 0 | 19,775 |
| 2×2×4 | logit | 144 | 5 | 65 | 0 | 22,634 |

Origins are repeated evaluations. Some give identical nearest-neighbor samplings. Across the six rows, 668 of the 670 raw pairwise changes had both margins in the neutral band and two had one margin in it. Every observed change of leader was from Dense to Dilated. There were no first-place ties. Thus the claim that one network always led the overall mean holds for nearest-neighbor sampling only.

The native Dense minus Dilated difference was 0.002617, with a paired volume-bootstrap 95% interval of [−0.000583, 0.005837]. Dense led in 9,447 of 10,000 native resamples. Across the 64 anisotropic origins, the sampled gap ranged from 0.000552 to 0.004491 for nearest, −0.000199 to 0.005083 for probabilities and −0.001762 to 0.007564 for logits. At (3,3,7)/8, an origin previously identified from the scores, logit sampling shifted the gap by −0.004378 [−0.007353, −0.001350]. The sampled gap itself was −0.001762 [−0.005687, 0.002212]. A measurable displacement can coexist with overlapping ranks. The intervals are pointwise, with no adjustment for inspecting many origins and models.

## AMOS22 CT

The signed gap is TotalSegmentator minus Swin UNETR. There were 3,572 positive-reference case–organ pairs across 300 scans. The native geometric gap exceeded the strict threshold in 3,449. The first proportion in each row pools events. The next gives every organ equal weight. All intervals are pointwise 95% percentiles from 10,000 matched scan resamples, stratified by the training and validation splits.

| Evaluator | Strict / eligible | Pooled % [95% limits] | Organ macro % [95% limits] | Eligible to neutral | Unique reversed case–organs / 3,449 |
| --- | ---: | --- | --- | ---: | ---: |
| Reference centers | 9 / 3,449 | 0.26 [0.12, 0.44] | 0.26 [0.11, 0.44] | 38 | 9 |
| 2×2×2, four origins | 382 / 13,796 | 2.77 [2.38, 3.17] | 2.79 [2.39, 3.19] | 327 | 310 |
| 2×2×4, four origins | 451 / 13,796 | 3.27 [2.87, 3.66] | 3.29 [2.90, 3.69] | 346 | 351 |

No organ or macro mean changed sign in any setting. The equally weighted mean of the 12 geometric gaps was 0.218574 [0.196920, 0.240374]. Reference-center sampling gave 0.218050, for a paired shift of −0.000524 [−0.001154, 0.000101]. On 2×2×4 grids the macro gap ranged from 0.218188 to 0.219607. The smallest native organ gap was 0.051887 for the liver.

**Exploratory margin strata.** All nine reference-center reversals occurred in the 334 eligible pairs with absolute geometric gap at most 0.02, a pooled 2.69% [1.14%, 4.52%]. There were 7/32 among the two adrenal glands together, 21.88% [8.33%, 36.84%], and 2/302 among the remaining organs, 0.66% [0.00%, 1.72%]. The adrenal totals were 5/21 in training and 2/11 in validation. The small denominators, prior knowledge of these counts and clustering across organs restrict interpretation. The other 3,115 eligible pairs had no strict reference-center reversal. A zero bootstrap interval in a stratum with zero observed events cannot bound a population risk. On 2×2×4 grids, 168/1,336 close events reversed, affecting 122 unique case–organs, compared with 283/12,460 larger-gap events affecting 229.

## Reproduction

Obtain the original [v1.0.0 release](https://github.com/chnoorlee/dice-grid-evaluation/releases/tag/v1.0.0). Point both commands to the directory that contains the outputs and revision_20261209 directories. By default the scripts use the original local release and write to this folder's results directory. Exact source digests, seeds and package versions are in results/receipt.json. Preserve the original bytes and line endings for the input data, protocol, analysis script and outputs. The reference run used Python 3.14.3, NumPy 2.4.4 and pandas 2.3.3, with one OpenBLAS thread. A different BLAS or version can change the last digits of floating-point results.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python rank_reanalysis.py --release 'PATH_TO_RELEASE' --output 'rerun'
python check_results.py --release 'PATH_TO_RELEASE' --output 'rerun'
```

* The analysis checks the two ledgers, the prior MRI event counts and cohort means, the CT event flags and all repeated native scores. It uses the same resampling weights across every setting in a dataset. MRI resampling is by released volume ID because patient linkage is unavailable. CT resampling draws multinomial scan multiplicities in sorted order within training and validation, recomputing each positive-reference organ denominator.
* The gap tables record native and sampled margins, signed displacement, strict and raw sign changes and paired percentile bounds. Gap signs of zero denote the threshold band. Tie fields apply the tighter raw tolerance. The range tables cover every origin within a family. Phase 337 means (3,3,7)/8. The CT phase column is the common offset fraction along the three axes.
* MRI counts distinguish volume–label–pair units from model pairs at cohort level. MRI leader draws compare native and sampled winners on the same resample. The tie column is separate. CT counts include pooled and per-organ event fractions, the fraction of eligible case–organs with any reversal, and their split and margin strata. CT macro rates require all 12 organ denominators to be positive in the draw. Undefined draws are counted and omitted from percentiles. In the close stratum, 12 pooled, 241 training and 1,446 validation draws lacked an eligible example for one or more organs in each family.
* The second script checks source and output hashes, independently recomputes 5,760 MRI and 117 CT cohort contrasts, 384 MRI leader records, all 405 CT count strata, 27 macro points and 129 range summaries. It verifies selected resampling outputs by direct volume-index draws for MRI phase 337 on 2×2×4 grids and per-scan counts for 27 CT reference-rate intervals. It also checks numerical ties, threshold boundaries and undefined denominators. A fresh local run reproduced all eight CSV files byte for byte. These are computational checks. The estimands do not change the models' training or the underlying empirical comparisons.


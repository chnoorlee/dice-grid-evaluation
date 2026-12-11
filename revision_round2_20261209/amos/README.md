# AMOS22 continuous outputs on the original annotation grid

All nine historically reversed case–organ pairs were re-evaluated from both released network checkpoints. The paired replay reproduced the strict nearest-label reversal in all nine. Probability interpolation preserved five reversals and logit interpolation preserved seven. Both interpolations used the original CT annotation grid and the full multiclass model outputs. Selection was conditional on the original nearest-label reversal. Cohort-wide soft-output frequencies and cohort means remain unmeasured.

## Target outcomes

Each number below is a Dice difference, TotalSegmentator minus Swin UNETR. Native is geometric Dice on the two freshly inferred native hard masks. Nearest is center sampling of those same hard masks. Probability and logit denote full-vocabulary trilinear interpolation followed by argmax. Classification uses the unrounded values with a strict threshold of 0.005000001 on each gap. In the last two columns, R means a strict reversal, G means a strict gap in the native geometric direction and N means the sampled gap lies within the deadband.

| CT | Organ | Native | Nearest | Probability | Logit | Probability class | Logit class |
|---|---|---:|---:|---:|---:|:---:|:---:|
| 0011 | Left adrenal | −0.013620 | +0.009990 | −0.007850 | +0.007232 | G | R |
| 0014 | Gallbladder | −0.009807 | +0.005636 | −0.005014 | −0.019043 | G | G |
| 0030 | Right adrenal | −0.012790 | +0.012924 | +0.001263 | +0.008873 | N | R |
| 0043 | Left adrenal | +0.006406 | −0.030923 | +0.002062 | +0.032325 | N | G |
| 0132 | Left adrenal | +0.014079 | −0.015797 | −0.041343 | −0.047716 | R | R |
| 0142 | Right adrenal | +0.009584 | −0.023591 | −0.028973 | −0.025261 | R | R |
| 0157 | Left adrenal | +0.018360 | −0.041424 | −0.020940 | −0.035438 | R | R |
| 0167 | Right kidney | +0.008403 | −0.013599 | −0.012533 | −0.010623 | R | R |
| 0398 | Right adrenal | +0.015274 | −0.047838 | −0.052528 | −0.042227 | R | R |

For case 0014 the probability gap was −0.005014115614, only 0.000014115 above the cutoff in absolute value. Source gaps, full-precision replay gaps and mismatch counts are available for each target. [Paired targets](results/paired_targets.csv)

The other 98 reference-positive organs in these nine CTs formed a descriptive group. Four had a neutral replay native gap. Among the 94 with a strict native direction, no extra nearest or probability reversal occurred. Logit interpolation introduced one strict reversal in case 0167, gallbladder. This outcome-selected panel provides no estimate of the number of new reversals elsewhere in the 300 scans. [All 107 pairs](results/all_organs_selected_cases.csv)

## Which historical comparison could be recovered?

The historical archive retained the native hard NIfTIs. The replay verified all nine raw images, reference labels, archived predictions and both released checkpoints by SHA-256. The reconstructed physical prediction grids passed the original-shape and affine checks for each model on each scan. The historical complete native labels differed from the new argmax at 67–147 voxels per TotalSegmentator scan and 58–223 voxels per Swin scan. No pair qualified for the primary comparison requiring complete historical-mask equality. The table reports the separately specified comparison of hard and continuous outputs from the same new inference. Every historical target retained its original geometric and nearest-label winner in that comparison. [Primary protocol](PROTOCOL.md) · [Secondary endpoint](SECONDARY_ENDPOINT.md) · [Model-level scores and denominators](results)

## Execution and controls

The original cohort ran on RTX 4090 GPUs with PyTorch 2.8.0+cu128. The targeted replay ran on one RTX 5070 Laptop GPU with 8 GB VRAM, Windows, Python 3.14.3, PyTorch 2.12.0.dev20260408+cu128 and CUDA 12.8. Both environments used MONAI 1.5.1, TotalSegmentator 2.15.0, nnU-Net 2.8.1, dynamic-network-architectures 0.4.4 and NiBabel 5.5.0. The replay used NumPy 2.4.4, SciPy 1.17.1 and Numba 0.65.1. The individual effect of each software, hardware or batching difference on native labels was not isolated.

- Swin used 14 float32 channels, Gaussian 96³ windows with 0.5 overlap, RAS orientation and the archived 1.5 × 1.5 × 2.0 mm preprocessing. A four-window batch exhausted local GPU memory before scoring. Inference used single-window batches with CPU accumulation for all nine scans.
- TotalSegmentator used fold 0 of Dataset297, cubic 3 mm CT resampling, the released plans, a tile step of 0.5, Gaussian weighting and no mirroring. Each case passed checks for whole-image coverage and identity of the final score-grid resampling. The predictor returned 118 binary16 channels. The evaluator retained the complete vocabulary and decoded those channels losslessly for double-precision interpolation.
- Reference centers use a half-open native support, edge tolerance of 10⁻¹⁰ mm and border-center replication within a native cell. Beyond the native support, predictions are background. Softmax is computed across the native channels before probability interpolation. Equal computed scores go to the lowest class index. An independent deliberately symmetric fixture exhibited a one-count probability histogram difference from floating-point summation of mathematically tied fields. The separate full-vocabulary scored fixture agreed on all 96 Dice scores. [Independent numerical checks](../verification/code_review.md)
- All 428 archived geometric and nearest Dice values for the 107 organs agreed with the frozen ledger within 5.56 × 10⁻¹⁶. Sampling the archived labels with the replay scorer's actual reference-grid indices independently recovered all 214 model-level nearest Dice values exactly. Separate SciPy all-channel interpolation controls verified class counts and intersections for both source precisions. [Control results](results/control_checks.json)

## Reproduce from the project root

The input staging command uses the historical manifests in `outputs/amos22_run`, the packaged `submission/AMOS22_native_predictions.tar.gz`, publicly available AMOS22 CTs and labels, and the two official release assets. If the checkpoint URLs are slow, the two files can be independently downloaded into the cache's `weights` directory using their original filenames. Both inference scripts enforce the original checkpoint digests. The local CPU aggregation path requires sufficient host RAM for full score volumes. [Original study protocol and checkpoint links](../../analysis/external_protocol_amos22.md)

Run the following in a Python environment containing the specified packages and a CUDA-enabled build of PyTorch. The two inference commands share a GPU and run sequentially. `stage.py` downloads only the nine selected CT/label members from the public ZIP via byte ranges. Both inference scripts accept explicit case lists. They write per-case model ledgers, and `summarize.py` requires all nine selected cases for both models before aggregating.

```powershell
$run = "revision_round2_20261209/amos"
$cache = Join-Path $env:TEMP "med_amos_soft_r2"
$cases = "0011 0014 0030 0043 0132 0142 0157 0167 0398".Split(" ") | ForEach-Object { "amos_$_" }
python "$run/stage.py" $cache --weights
python "$run/swin_capture.py" --cache $cache --out "$run/results/swin" --batch 1 --cases $cases
python "$run/total_capture.py" $cache --out "$run/results/totalseg" --cases $cases
python "$run/verify_controls.py" $cache
python "$run/summarize.py"
```

The full-precision per-model ledgers permit independent recomputation of every reported gap and classification. Native score tensors can be regenerated from the verified CTs and checkpoints. The historical archive does not contain the original continuous outputs.

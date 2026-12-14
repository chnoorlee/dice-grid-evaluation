# ISLES 2022 · center-held-out grid comparison

This folder supports two levels of verification. Recompute the paper's estimates directly from the numerical ledger, or obtain the public inputs and regenerate the predictions. The experiment uses only the 250 public training entries. Center 1 supplies 198 training entries and center 2 supplies 52 held-out entries. The grid choices and models belong to this experiment. No scores were submitted to the challenge.

Read [the design](PROTOCOL.md), [the training duplicate decision](AMENDMENT.md) and [the additional diagnostics](SENSITIVITY.md) together. These are local records. The first input audit stopped at a repeated image within center 1. Both annotations were retained. `preflight_lock.json` preserves the original hashes for provenance. The executable version uses `fit_lock.json` and accepts only the documented repeat. Preserve original file bytes, including line endings, when copying the folder.

## Recorded environments

| Stage | System and Python | Direct software versions |
| --- | --- | --- |
| Input preparation, training, inference and sampling | Ubuntu 24.04.1 LTS, Python 3.12.3, GeForce RTX 4090, driver 570.211.01 | NumPy 2.5.5, SciPy 1.18.1, nibabel 5.5.0, PyTorch 2.8.0+cu128, CUDA runtime 12.8, nvidia-cudnn-cu12 9.10.2.21 |
| Split verification, clipping, tests and inference from scores | Windows 11, Python 3.14.3 | NumPy 2.4.4, SciPy 1.17.1, Numba 0.65.1, llvmlite 0.47.0, pandas 2.3.3, openpyxl 3.1.5 |

These are the observed environments. The two stages can run in separate Python environments on the same system. Training needs a CUDA GPU with bfloat16 support. Aggregation and the geometry tests run on the CPU. Use a fresh working copy and keep the distributed results intact for comparison. Run commands from the **parent** of `geometry/` unless otherwise indicated. The scripts write directly into the working copy.

## Recompute the numerical tables on the CPU

This route uses only `geometry/results/scores.csv` and `geometry/results/input_audit.json` as data inputs. It requires the Python sources and the CPU dependencies above. The tests cover exact translations and a 45-degree rotation, field boundaries and tie handling, and sparse sampling against a dense affine transform.

```powershell
$env:NUMBA_NUM_THREADS = "6"
$env:OPENBLAS_NUM_THREADS = "1"
Get-FileHash -Algorithm SHA256 geometry/results/scores.csv,geometry/results/input_audit.json
Push-Location geometry
python -m unittest -v test_geometry
Pop-Location
python geometry/analyze.py
```

The original SHA-256 digests are

- `scores.csv` — `84a63b52c549712491121ad3497c81d2dbad03220c4a581855416821b1bdf89c`
- `input_audit.json` — `bca9059c932c6b5e52ddbf8a595b0924e0bd6d905af557ea39552b68bf01da83`

The 624 rows cover 52 cases, four models, and two seeds plus the ensemble. The outputs in `geometry/results/` are

- `models.csv` (144 rows) contains per-model means, ranks, shifts, self-comparisons and empty predictions.
- `pairs.csv` (216 rows) contains all six ordered contrasts listed once each, their margins and transition counts. A contrast subtracts the second score from the first. The shift subtracts the physical margin from the sampled margin. The suffixes `_lo` and `_hi` give pointwise 2.5th and 97.5th percentiles across 10,000 paired case resamples, seed 20261212.
- `accuracy.json` summarizes reversed clipping order and independent midpoint checks. Of 312 W masks, 28 required refinement from 8 to 16 subdivisions per axis. Two initial three-state discrepancies fell to zero. The maximum final absolute score discrepancy was 0.000997 after rounding.

Use `scope=all`, `seed=avg` and `pair=UW-PN` for the primary comparison. In rule order `near`, `prob`, `logit`, the original run gave 4, 5 and 6 strict reversals among the same 51 eligible comparisons. The mean margin moved from −0.06291 to −0.03590, −0.01645 and −0.01792, respectively. The `m`, `0` and `p` transitions run from the physical category to the sampled category. Eligibility requires an absolute physical margin above 0.005 + 1e−9. A strict reversal also requires the sampled margin to exceed that tolerance in the opposite direction. Raw signs use a 1e−12 tie tolerance. The ancillary scopes are `nonempty` (all 52), `exclude_qs` (46) and `finite_N` (sampled foreground restricted to the original reference array).

## Full rerun from public inputs

Obtain both files from [Hernandez Petzsche et al., ISLES 2022 v2.3.1](https://doi.org/10.5281/zenodo.7960856). Keep the ZIP intact. Place the files beside `geometry/`. The distribution lists CC BY 4.0. See the [dataset paper](https://doi.org/10.1038/s41597-022-01875-5) and [DeepISLES](https://doi.org/10.1038/s41467-025-62373-x) for provenance.

| File | MD5 checked by prepare.py |
| --- | --- |
| `ISLES-2022.zip` | `302ee280373cdd5c190ab763d72a7a50` |
| `center_ids.xlsx` | `173438275ea63e1df62793940feaa638` |

### 1. Prepare on the training system

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python geometry/prepare.py
python geometry/duplicate.py
sha256sum input_audit.json matches.json
```

Preparation verifies both release digests, builds the private `cache/` and writes `input_audit.json`. It uses DWI, ADC and the binary lesion mask. The held-out image caches contain only image channels. The reference is stored separately for geometry checks and scoring. The repeat report `matches.json` should identify only cases 0090 and 0169 in center 1.

Copy `input_audit.json` and `matches.json` into the CPU working copy's `geometry/results/`. Put the original `center_ids.xlsx` beside the CPU copy of `geometry/` and run

```powershell
python geometry/split.py center_ids.xlsx geometry/results/input_audit.json
```

Check `geometry/results/split_check.json` against the distributed record. This compares the sorted workbook with `sites.csv` and the input audit, checks for identical DWI or ADC arrays across centers and describes the spatial metadata. All 250 identifiers must match. No test entry should have an empty reference.

### 2. Fit and sample on the training system

Use an available GPU index for the example below. The original two queues shared a single GPU. Each job starts independently and refuses an existing job directory. Run from a clean parent folder with no prior `jobs/` or `testout/` outputs.

```bash
set -e
export CUDA_VISIBLE_DEVICES=0
export PYTHON=python
bash geometry/queue.sh UW-20261212 UN-20261212 UW-20261213 UN-20261213 &
u_pid=$!
bash geometry/queue.sh PN-20261212 PW-20261212 PN-20261213 PW-20261213 &
p_pid=$!
wait "$u_pid"
wait "$p_pid"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python geometry/sample.py
```

U is a 3D encoder–decoder and P a five-slice pyramid. N denotes the canonicalized release lattice and W a world-aligned 1.5 × 1.5 × 2 mm lattice. Each job checks the fit lock and takes 4,000 updates. Inference uses the final weights. The sampler checks all eight completion records, weight and input digests, loss lengths and finiteness, and all 416 held-out logit file digests. It creates 52 private replay files and the two JSON receipts under `testout/`. Fixed seeds, step-indexed patch sampling and deterministic cuDNN settings aid reproduction. Bitwise identity across GPU kernels, library versions or serializations is not guaranteed. Distinguish hashes identifying the original run from consistency checks within a rerun.

### 3. Score on the CPU

Transfer the complete `testout/` to `private/testout/` beside the CPU copy of `geometry/`. Use the audit from this same rerun.

```powershell
$env:NUMBA_NUM_THREADS = "6"
$env:OPENBLAS_NUM_THREADS = "1"
Copy-Item -LiteralPath private/testout/training.json,private/testout/hashes.json -Destination geometry/results
python geometry/score.py private/testout geometry/results/input_audit.json
python geometry/analyze.py
```

`score.py` checks the audit and private bundle digests, same-frame equality, center hits and clipping in both directions. It writes the numerical ledger and `score_run.json`, which records software versions and source hashes. Compare the results with the CPU checkpoints above. Keep raw images, cached arrays, references, weights, logits, training directories and replay bundles private. The distributed JSON receipts identify inputs and model outputs by digest and cannot reconstruct them.

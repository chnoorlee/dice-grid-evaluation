# Re-evaluation of released endoscopy predictions

## Scope and data

This is an exploratory secondary analysis of published method outputs. No competition standings were reproduced. There is no claim that a clinical decision, a benchmark paper's result or an official leaderboard changed. The experiment changes only the evaluator applied to stored thresholded PNGs. It cannot recover unknown internal model grids, verify that training sets were independent, or establish which segmentation is more anatomically accurate.

* The prediction source is Dong et al., [Polyp-PVT, Polyp Segmentation with Pyramid Vision Transformers](https://doi.org/10.26599/AIR.2023.9150015), [comparison archive](https://drive.google.com/file/d/1xvjRl70pZbOO6wI5p94CSpZK2RAUnUnx/view?usp=sharing) linked from the [official repository](https://github.com/DengPingFan/Polyp-PVT/tree/cd71fbf9fcd8c32cc0f33699f4e0186073c64dc4). Folder names are retained. Each complete set includes ACSNet, DCRNet, EU-Net, MSEG, PolypPVT, PraNet, SANet, SFA, UNet and UNet++.
* The primary reference masks and test images are from Fan et al., [PraNet, Parallel Reverse Attention Network for Polyp Segmentation](https://arxiv.org/abs/2006.11392), [test archive](https://drive.google.com/file/d/1Y2z7FD5p5y31vkZwQQomXFRB0HutHyao/view?usp=sharing) linked from the [official repository](https://github.com/DengPingFan/PraNet/tree/95f12bd4e32ec954b5069654abae7de9473fd1f5). The GT folder in the comparison archive is used only for a reference check.
* The [Polyp-PVT](https://github.com/DengPingFan/Polyp-PVT/blob/cd71fbf9fcd8c32cc0f33699f4e0186073c64dc4/Test.py) and [PraNet](https://github.com/DengPingFan/PraNet/blob/95f12bd4e32ec954b5069654abae7de9473fd1f5/MyTest.py) test scripts motivate the 352 square size through their input resolution. The scripts interpolate model outputs back to original size. Our 352 square contrast resamples both stored hard masks for scoring. It does not reproduce inference or published evaluation metrics.
* SOURCES.json records download URLs and SHA-256 digests of the two original archives. Obtain both at source and respect the original data owners' terms and attribution requirements. No source images, labels or prediction maps are distributed here. Color illustrations from [MoNuSAC](https://monusac-2020.grand-challenge.org/Data/) were excluded because the organizers disallow quantitative evaluation with them.

The main protocol and analytic partition follow-up were locally locked before scoring. The initial scoring pass wrote numerical arrays but encountered an integer serialization error in the audit receipt. The corrected pass cast that receipt field to a Python integer. The conditional robustness plan followed the dimension and input audit, before inspecting the ranks and margins. The influence analyses followed examination of the results. Files ending in LOCK.json record local times and digests. None of these records is an external preregistration.

## Units and rules

Use all named entries, match file stems case insensitively and compare opaque grayscale masks at intensity at least 128 out of 255. When exactly the levels 0 and 1 occur, 1 is positive. For the main analysis a method must match every reference ID and raster shape in its split. In CVC-ColonDB each of SFA, UNet and UNet++ had 21 unequal shapes, so all three methods were omitted for this split only. Entries 77 through 97 had 500 by 574 references and maps of 352 by 352 for SFA or 256 by 256 for UNet and UNet++. The remaining 6,840 entry-method combinations are scored on 344 grids each.

| Split | Entries | Unique RGB within split | Methods | Pairs | Strict eligible | Close / eligible close |
|---|---:|---:|---:|---:|---:|---:|
| CVC-300 | 60 | 58 | 10 | 45 | 42 | 8 / 5 |
| CVC-ClinicDB | 62 | 62 | 10 | 45 | 42 | 14 / 11 |
| CVC-ColonDB | 380 | 346 | 7 | 21 | 19 | 5 / 3 |
| ETIS-LaribPolypDB | 196 | 193 | 10 | 45 | 45 | 3 / 3 |
| Kvasir | 100 | 100 | 10 | 45 | 39 | 20 / 14 |

There are 798 entries, 759 distinct image file hashes and 701 distinct decoded RGB images (dimensions included). All 58 distinct RGB images of CVC-300 also occur in CVC-ColonDB. The Kvasir subset overlaps the earlier Kvasir analysis. Scores are averaged over entries separately within each split. Counts summed across splits below are descriptive counts of comparisons, without pooling images or assuming independent datasets, images, offsets, methods or patients.

For each entry and model, compute twice the intersection count divided by the sum of foreground counts. Return one for two empty masks, zero for a single empty mask. All native references are nonempty. For each square side s, output coordinate j selects source index floor((j+0.5) times input length divided by s) along each axis. For every stride k in {2,4,8,16}, take every kth row and column from all k squared starting offsets in the native raster. These are separate stress tests. Stride 16 on ClinicDB leaves 18 by 24 samples per offset.

The reference ordering uses the native raster. A raw reversal requires opposite signs and absolute differences above 1e-12 on both grids. A strict reversal uses 0.005 plus 1e-9 instead. Raw and strict denominators count respectively non-tied and strict-eligible native differences, repeated once per sampled grid. The tolerance-band count starts from the latter and ends at or below the cutoff. A close pair has native mean difference at most 0.02 in magnitude. Across 201 split-specific pairs, 50 are close and 36 of these are strict-eligible. The top-three stratum includes ties at third. Top-set changes and empty references are properties of the grid and repeat across subset rows. Count these only once per grid.

## Results

| Evaluation lattice | Raw mean reversals | Strict mean reversals | Eligible means entering band | Raw entry reversals | Strict entry reversals | Top changes |
|---|---:|---:|---:|---:|---:|---:|
| 352 square, primary | 0/201 | 0/187 | 2/187 | 298/25,997 | 0/22,260 | 0/5 |
| 256 square | 0/201 | 0/187 | 1/187 | 406/25,997 | 0/22,260 | 0/5 |
| 512 square | 0/201 | 0/187 | 1/187 | 164/25,997 | 0/22,260 | 0/5 |
| Stride 2 | 3/804 | 0/748 | 4/748 | 1,370/103,988 | 5/89,040 | 0/20 |
| Stride 4 | 21/3,216 | 0/2,992 | 19/2,992 | 13,567/415,952 | 553/356,160 | 0/80 |
| Stride 8 | 130/12,864 | 0/11,968 | 134/11,968 | 112,309/1,663,808 | 21,539/1,424,640 | 0/320 |
| Stride 16 | 929/51,456 | 31/47,872 | 851/47,872 | 677,872/6,655,232 | 270,077/5,698,560 | 7/1,280 |

All strict mean reversals occurred in CVC-ClinicDB at stride 16, with 31 events among 10,752 eligible pair-offset comparisons. Five pairs contributed 4 (DCRNet vs MSEG), 7 (EU-Net vs MSEG), 9 (MSEG vs PraNet), 9 (MSEG vs SANet) and 2 (PraNet vs SANet). For the third- versus second-ranked MSEG and SANet, the mean margin was −0.009544 on the original lattice and ranged from −0.026307 to +0.013680 over 256 offsets. All five native paired percentile intervals span zero. The MSEG minus SANet interval is [−0.04296, +0.01287].

The only top changes occurred in CVC-300. SANet overtook PolypPVT at 7 of 256 stride-16 offsets. The original mean margin of +0.004958 for PolypPVT falls below the strict threshold. The paired percentile interval is [−0.00354, +0.01413]. These are extrema and counts from exhaustive offset enumeration. They do not measure the prevalence of such grids in practice.

For each split use 10,000 paired resamples of entries with replacement, sharing the sampled entries across methods and offsets. NumPy default_rng(20261212) advances through sorted splits and IDs. Percentiles 2.5 and 97.5 summarize native differences, signed changes on fixed sizes, and the maximum absolute change across all offsets of each stride, recomputing the maximum in every draw. Top-set inclusion frequencies describe the native ordering under frame resampling. Patient and video identifiers are unavailable for clustering. These exploratory intervals reflect the mix of released entries and have no multiplicity adjustment.

## Complete offset partition

At fixed stride every pixel occurs in exactly one offset class. For class h let D_h be its reference plus prediction foreground count and I_h its intersection count. Summing D_h times its Dice over all classes gives twice the sum of I_h. Dividing by the sum of D_h therefore recovers native Dice. Empty classes have weight zero and a completely empty image pair is assigned one. Weight within each entry and method before averaging entries. This calculation requires the full offset partition and its denominators. A single sampled mask cannot provide the missing classes.

| Stride | Equal max entry error | Equal max method-mean error | Equal max mean-gap error | Equal raw / strict flips | Denominator max entry error | Denominator raw / strict flips |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 0.00071247 | 0.00001201 | 0.00001616 | 0 / 0 | 1.11e−16 | 0 / 0 |
| 4 | 0.00156496 | 0.00002676 | 0.00003719 | 0 / 0 | 0 | 0 / 0 |
| 8 | 0.01842482 | 0.00031319 | 0.00036766 | 0 / 0 | 0 | 0 / 0 |
| 16 | 0.10823757 | 0.00186870 | 0.00223468 | 1 / 0 | 0 | 0 / 0 |

Errors are maximum absolute differences across the five split-specific analyses. Each row compares 201 non-tied and 187 strict-eligible mean pairs under each rule. Every integer denominator and intersection recovered exactly. Denominator weighting gave zero measured error in method means and paired mean gaps. Equal weighting reversed only CVC-ClinicDB DCRNet minus PraNet at stride 16 (−0.000245 to +0.000009). Neither rule changed the leading method.

## Sensitivities

* Four ClinicDB reference masks differed from the archived comparison GT by a total of 46 binary pixels. The alternate references yielded all 31 strict stride-16 reversals by count and no raw mean flips on any square. Equal weighting of 350 unique ColonDB reference file groups altered one raw native pair relative to weighting 380 entries, with zero strict changes. Relative to its own reweighted native means, this analysis had no square-grid mean flips.
* A separate ten-method ColonDB calculation includes the 63 unequal-raster maps under an unverified common rectangular field with coincident image edges. The integer overlap matrices count overlaps on an axis of length n times m for rasters with n and m cells. This benchmark has 45 non-tied mean pairs and 43 strict-eligible pairs. None reversed on the reference grid or any fixed square relative to direct area Dice. Reference-grid sampling gave 1/16,482 raw and 0/14,813 strict entry-pair reversals.
* Post hoc equal weights for distinct image hashes within each split gave no mean flips on the squares. At stride 16 the ClinicDB strict count stayed at 31 and CVC-300 top changes increased to 10/256. For ClinicDB, assigning zero to both-empty comparisons gave 29/10,752 strict events. Omitting offset (2,5), the only one with a vanished reference, gave 29/10,710. Delete-one analyses gave 15 to 50 strict events in ClinicDB. Each original event persisted in 38 to 61 of 62 deletions. No single original event persisted under every deletion.

## Reproduction and distribution

The tested environment used Python 3.14.3, NumPy 2.4.4, SciPy 1.17.1 and Pillow 12.2.0. Preserve the original byte encodings and line endings of protocol files so their hashes remain valid. Run commands from this directory.

```
python -m pip install numpy==2.4.4 scipy==1.17.1 Pillow==12.2.0
python verify.py
```

Verification of derived data uses no raw data files. For full reproduction put TestDataset.zip and compared_results.rar into Inputs. Keep the ZIP intact and extract only the RAR with 7-Zip into Inputs, creating Inputs/compared_results/ACSNet and its sibling folders. The following commands regenerate the tables and check all original matched rasters.

```
7z x Inputs/compared_results.rar -oInputs
python masks.py
python analyze.py
python partition.py
python robustness.py
python influence.py
python verify.py --images
```

Distribute README.md, the four plans PROTOCOL.md, FOLLOWUP.md, ROBUSTNESS.md and INFLUENCE.md, the corresponding four lock JSON files, SOURCES.json, the six Python files and results/. Exclude Inputs/, every top-level ZIP, logs and cache files. Derived NPZ files contain numerical summaries and identifiers only.

* results/receipt.json and the input CSV files record exclusions and hashes. In the five primary NPZ files, scores, den and intersections are indexed by entry, method and grid. Counts of reference positives are indexed by entry and grid. Arrays cases and methods give ordering. grids.csv provides zero-based indices. Alternative NPZ files store scores in entry or reference-group order from the first occurrence in sorted case IDs.
* native.csv, means.csv, margins.csv.gz, pair.csv, grid.csv, family.csv and bootstrap.csv hold the main comparisons. Signed margins are method a minus method b. The full number of candidate entry-pairs is frame_pairs. The raw and strict denominators are frame_nonzero and frame_eligible. The analogous columns for means omit the frame prefix.
* partition.csv and equal.csv contain the partition diagnostics. robustness*.csv and rectangle*.csv contain the alternative-reference, repeated-reference and common-rectangle checks. image*.csv, empty_rule.csv, events.csv and influence.csv record post hoc checks.
* verify.py checks protocol digests, integer partitions, mean and entry decision counts for all strata, native bootstrap percentiles and top frequencies, and all bootstrap grid families for a selected pair in each split plus MSEG vs SANet in ClinicDB. With --images it also checks archive and matched file digests and directly re-counts each matched mask and intersection by slicing every stride and explicitly sampling every square.



### Additional encoding check after verification

The matched inputs contained one grayscale PNG with values exclusively 0 and 1, SANet on ColonDB entry 315. The primary convention treats its 1,875 pixels at intensity one as foreground. An 8-bit near-black prediction could instead be intended. As an additional post hoc check, counting all its pixels as background yields zero Dice on every grid because its reference remains positive. The maximum change of a native mean gap was 0.000133. The native order remained unchanged. There were still no square-grid mean reversals and no strict mean changes on any stride. The raw stride counts in ColonDB were 0, 1, 17 and 109 instead of 0, 2, 18 and 112. The following calculation uses the stored numeric arrays.

```python
import numpy as np
from masks import OUT
from robustness import comparison, COLON

with np.load(OUT / "CVC-ColonDB.npz") as f:
    scores = f["scores"]
    alt = scores.copy()
    i = f["cases"].tolist().index("315")
    j = f["methods"].tolist().index("SANet")
    assert (f["counts"][i] > 0).all()
    alt[i, j] = 0
    print(comparison(COLON, f["methods"], scores, alt)[0])
```

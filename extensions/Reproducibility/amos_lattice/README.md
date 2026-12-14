# Binary alternatives for the AMOS22 comparison

## Reproduction

This post hoc extension uses the binary masks from the original hard-prediction run. The protocol was frozen locally before alternative-reference scoring. LOCK.json records its SHA-256 and local time, without a public timestamp service. The previous selected probability and logit replay has no role here.

Use the original Linux AMOS22 archive as ROOT below. Its expected layout includes analysis/, raw/amos22/, predictions/, outputs/amos22_scores.csv, amos22_inputs.json and amos22_predictions.json. The computation uses CPU only. The environment that generated the shards used Python 3.12.3, NumPy 2.2.6, SciPy 1.15.3 and NiBabel 5.5.0. With the source scripts and original input bytes in place, run

~~~sh
python -B -m unittest -v test_lattice
python -B run_amos.py "$ROOT" --workers 6 --output shards_new
python -B summarize.py "$ROOT/outputs/amos22_scores.csv" --shards shards_new --output results_new
~~~

The scripts test frozen SHA-256 digests, including the ledger, both manifests, four original evaluation scripts, and the protocol. Use the exact file bytes, preserving line endings and any UTF-8 marker. Each referenced label and prediction is verified against its manifest. The aligned arrays and cropped prediction masks are read-only. The job can resume complete, matching shards. Use a new output directory to force recomputation. Raw masks are never written by this extension. Without the masks, summary tables can still be regenerated from the shards and the matching original ledger using the last command.

## Margin weights

Let v be the native reference voxel volume and a_j and b_j the fractions of reference voxel j covered by fixed A and B. If the reference mass is fixed, the native Dice gap is the sum over foreground reference voxels of

\[
 c_j = 2v\left(\frac{a_j}{|R|+|A|}-\frac{b_j}{|R|+|B|}\right).
\]

The implementation uses the released signed permutation and native cell-overlap evaluator. Each modified binary mask is rescored separately using the released physical Dice routine. No candidate is interpolated or changed. Fixed A and B imply the same A, B and joint fractions at every coarse cell. The references have the same physical mass and lattice in every alternative.

## Shifted archive and inner witnesses

For phase p/8 the shifted coarse grid has edges congruent to p modulo 8 in quarter, quarter and half native-voxel units. Each shifted coarse z interval contains three complete native z intervals. At fixed x and y, changing the order of the three labels preserves their total contribution to every shifted cell. Runs touching either extreme foreground z slice are left unchanged, and foreground in each column stays in that column. Thus the bounding box and enclosing comparison grid are unchanged. Among three binary labels with a mixed count there is one minority bit, so a search over its admissible locations suffices. The choices are independent across runs.

The fraction family permits these permutations. The center family additionally preserves the shifted reference-center sample of every cell. The center_aligned family also forbids movement between different aligned z blocks within a column. This implies unchanged aligned 2×2×4 block totals. More permutations can preserve the same totals. For example, one column could compensate another. All three ranges are attainable inner endpoints under their stated archives. The masks can differ for different phases, labels and extrema. No simultaneous reconstruction across phases or labels, anatomical plausibility, or population frequency is implied.

For every endpoint an independent integer sweep sends each signed change to all intersected cells in units of 1/32 native voxel. The summed change must be exactly zero in every relevant cell. This covers all cells with changed contributions, including those outside the foreground. Extra center and block invariants are verified directly. The endpoint digest uses the lexicographically ordered changed global (x,y,z,new_label) tuples, each component encoded as little-endian signed 32-bit integer.

## Conditional bounds with both native predictions available

For a fixed phase use integer capacities w_ij in [0,32] and observed reference masses d_i in [0,512] in the units above. Each binary voxel x_j is shared across all cells it intersects. A pure cell fixes every shared variable it touches. All other locations beyond the field are zero. In a mixed cell let r_i denote the demand after fixed foreground is removed and s_i the sum of capacities of its remaining unknowns. Then w_ij > r_i implies x_j = 0, and w_ij > s_i − r_i implies x_j = 1. Iterate to a fixed point. The observed mask is used to verify forced values and evaluate their constant contribution C. Every variable declared fixed is forced by the archive and known field. Outside the padded work box the archive has zero foreground.

For any multipliers λ_i a lower bound on the margin is

\[
 C + \sum_i \lambda_i r_i/32 +
 \sum_{j\ \mathrm{unknown}}\min\!\left(0,c_j-\sum_i\lambda_i w_{ij}/32\right).
\]

This follows by adding zero in the form of the weighted residual equalities, then dropping those equalities and minimizing the remaining terms separately. Each multiplier is taken at the cumulative-capacity cutoff after sorting that cell's unknowns by increasing c_j. Negating the costs gives the upper bound. Intersect the resulting interval with the original joint interval. Scores and bounds use double precision and an extra guard at classification. A certificate here assumes the full native candidate masks, reference field and lattice are known. It cannot be attributed to the original fraction-only archive. The same valid outer bound is applied to all three shifted witness families, so extra constraints can still leave unresolved cases.

The aligned-only comparison retains both native candidate masks and the aligned 2×2×4 reference counts alone. Sort the costs of in-field voxels within each nontrivial block, then select the required number of smallest or largest costs. Independent blocks make both endpoints exact. Report this different archive once per included case-organ. It is separate from the shifted fractions.

## Integrity checks

The small-mask tests use direct 4×4×2 subdivision as an independent projection oracle. Exhaustive enumeration covers all 1,024 assignments of a 2×1×5 field and all 256 assignments of a 2×2×2 field across four phases. The conditional interval encloses the full set of matching assignments in each case, and aligned-only endpoints attain their brute-force optima. Another test enumerates all 64 assignments on two three-voxel columns for each phase and checks all six restricted extrema. An invalid exchange must be rejected.

The first draft of the two-column test allowed compensating cross-column movements between aligned blocks in its brute-force comparator. It exposed a larger feasible set in phase 5/8. The test oracle was corrected to follow the protocol's per-run partition by floor(z/4), while separately checking the full aligned block totals. No production optimizer, bounds or eligibility rule changed in response to that test.

## Output interpretation

- shifted.csv contains one row per event and witness family. The low and high endpoint fields report both Dice scores, their difference, the number of changed voxels, digest and discrepancy from the linear objective. The dual fields precede intersection with the published bound. Active counts are numbers of unknown reference voxels before and after the residual-capacity pass.
- aligned.csv contains one row per case-organ, independently of phase. Membership of its subgroups means at least one associated shifted event met the corresponding criterion.
- summary.csv gives group totals. by_phase.csv and cross.csv detail phases and original joint-certificate status. Each group is counted separately and the groups overlap.
- inputs.csv lists verified input hashes and per-scan shard digests. receipt.json records environment, source identities, maximum numerical discrepancies and table digests.

The four exclusive categories are an opposite strict endpoint, loss of the original strict order without an opposite strict endpoint, a guarantee in the stated stronger information setting, and unresolved. The sum of the first two is a lower bound on failure of strict identifiability. The auxiliary opposite-sign column uses a 1e−12 sign tolerance and can include gaps within the deadband. An unresolved observation supports neither a uniqueness claim nor a claim of ambiguity.


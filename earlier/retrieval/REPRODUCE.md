# Selective reference access for Dice evaluation

Internal author-review supplement, 8 December 2026. This analysis reuses existing predictions. All source arrays must stay subject to their original permissions. No redistribution clearance or author approval is implied. The workstation timestamp is used for plan order. The server clock disagreed with the workstation. No public preregistration was made.

## Study order

1. The earlier AMOS22 and expanded MRI and endoscopy results were known. PROTOCOL.md and LOCK.json set this experiment's subset, endpoints, comparisons, budgets, data and inherited geometric code before the retrieval runs. The new implementation was written after the local plan. The locked input digests cover 232 files, including 215 data files. Each AMOS22 label and both predictions for every scan were additionally matched against the 900 digests in the two input manifests.
2. The first run used the CPU on gzq2. See run.log and results/receipt.json for elapsed time, software, code digests, input count and 706 output digests. The work consists of voxel accounting, interval calculation and compression. No model training or new inference occurred. The results directory contains one compressed shard per scan, volume or frame. Each uid identifies one case, label and candidate pair in metadata.csv. Duplicate phases contribute only to the events stratum. Cases without any hard units remain in the AMOS22 bootstrap.
3. FOLLOWUP.md and FOLLOWUP_LOCK.json document a separate exploratory design after the first results were seen. The follow-up receipt, log and per-unit outputs are complete_receipt.json, complete.log and complete.csv. Do not use the exploratory policy to replace the original endpoint. Timings cover local processing including checks on a shared machine. No network-performance claim is supported.

## Replay from included records

Extract the reproducibility ZIP into an empty directory. Work from the directory containing code, inputs and results. Preserve the frozen copy. A separate scratch copy is recommended for regeneration. Install NumPy, SciPy, pandas, nibabel, Pillow and Matplotlib. Use Python with assertions enabled. See environment.json for the workstation versions and results/receipt.json for the server versions. Begin by checking the original locked follow-up inputs before replacing any tables.

    python code/finish_analysis.py
    python code/verify_tool.py
    python code/analyze.py
    python code/plot.py

finish_analysis.py verifies the first run, the follow-up, decision labels, payload sums and half-batch endpoints. It expects the original result and table digests. analyze.py recomputes primary.csv, budget.csv, frontier.csv, index_cost.csv, pairs25.csv and nine.csv. Byte-level hashes of CSVs can vary across platforms with line endings and float formatting. Check the original files before regenerating any. All reported estimates use the archived float64 records. The five policies, two sizes and seven independent budgets on 7,584 units yield 530,880 rows. These are repeated evaluations. The 30,336 exploratory rows correspond to four policies per unit. The confidence limits are paired stratified percentile intervals. The random strategy uses one frozen order per unit and size, without averaging over multiple seeds.

## Replay from images

Use Linux, the recorded server packages and a fresh working copy. Place the five archives and 210 KiTS19 masks at the data paths in LOCK.json. See public_inputs.csv for sources. The six frozen Task04 maps and associated split are included. The previous Extension_Reproducibility.zip contains training code and checkpoints. For AMOS22 set AMOS_ROOT to a directory containing raw/amos22/labelsTr, raw/amos22/labelsVa and predictions/{totalseg,swin}. Obtain the labels from the original release. The local submission/AMOS22_native_predictions.tar.gz has the recorded predictions. See submission/Reproducibility.zip for the original inference workflow and licenses to check. The prediction files, labels and scans are not bundled in this new ZIP.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WORKERS=22
    python -u code/run.py
    python -u code/verify_tool.py --amos
    python code/cli_test.py data

run.py writes replacement primary receipts, including run-specific timing and gzip file digests. Keep the original locked results/receipt.json, primary.csv and budget.csv in a second working copy for code/complete.py, which checks the original follow-up lock before its independent image replay. Run python -u code/complete.py in that copy with the same data and AMOS_ROOT. Compare the unit records by uid, side, method and budget where applicable. New runs need not reproduce compressed lengths across zlib versions. The recorded code used version 1.3 on the server. The primary run included no implementation restart or change of outcomes. The binary-interface check and the four-step KiTS19 demonstration are additional software checks.

## Use on a new aligned 3-D comparison

For a quick local demonstration with trusted NIfTI inputs, use the following command. The three codes are for the reference, first candidate and second candidate. The demo uses the exploratory policy with side eight, defaults to a tolerance-adjusted 0.005 band and returns A, B or within_deadband. Summary plus complementary replies are costed even when more expensive than direct access.

    python code/progressive_demo.py reference.nii.gz candidateA.nii.gz candidateB.nii.gz 12 9 13

For a fixed one-batch query, use a fresh scratch directory for each comparison. Set TOOL to the absolute path of code/audit.py. The following commands illustrate the separate roles for a sample label mapping. Replace filenames and codes as appropriate.

    python "$TOOL" index reference.nii.gz 12 --side 4
    python "$TOOL" select candidateA.nii.gz candidateB.nii.gz 9 13 --pct 25
    python "$TOOL" answer
    python "$TOOL" resolve candidateA.nii.gz candidateB.nii.gz 9 13 --pct 25

The archive keeps private.npy and the native label. It supplies summary.bin and pre-agreed geometry.json. The evaluator issues request.bin and receives reply.bin. The last step needs no private array or reference file. For a genuinely separate mock run, transfer only the files just described to the respective directories. An empty request and empty reply are valid. Scale, orientation, label mapping, coordinate frame, units and nonempty reference must be verified before use. The prototype assumes trusted files and a stateful archive. It provides no access control, authentication, de-identification or privacy guarantee. The command-line program recreates a decision, not a clinical endpoint.

## Supplementary fields

S8 contains the hard-set proportion and paired differences on a 0 to 1 scale. S9 lists fixed-budget outcomes. The ok field counts justified directions, n is the denominator, ratio is total divided by native, and cert_below_native counts strict savings with a certificate. In S10 the numbers at byte caps are retrospective maxima over the seven tested batches. S11 describes complete three-way decisions. Counts, half and full are mutually exclusive stopping stages. Best is the sum of the smaller complete representation per unit. S12 lists the nine reference-grid reversals and includes the full workflow. Payloads are bytes, costs for repeated events are event-weighted, and each pair is charged separately even when a reference could be cached. Use index_cost.csv to count unique reference indices. The method does not recover labels destroyed by irreversible coarsening.

Build the accompanying LaTeX archive in its own directory with latexmk -pdf -interaction=nonstopmode -halt-on-error media_submission.tex. The figures in the source are numerical or derived directly from the earlier masks and scans. The pending author fields in the PDF still require author review.


## Additional review analyses

The two new plans are local time-stamped records. The original geometry results and the four-panel retrieval results were known. See validation/PLAN.md with validation/LOCK.json and validation/CONDITIONAL.md with validation/CONDITIONAL_LOCK.json. The fixed policy and coefficient checks, the post hoc AMOS analyses and the later fixed-count comparator are distinguished in the paper. None of these plans is public preregistration.

For a replay of the extra analyses use a scratch copy of the reproducibility archive, with assertions enabled and the workstation versions in environment.json. PROJECT is the parent of the data, work_v2 and outputs directories, independent of where the analysis package is unpacked. Run from the package root.

    python -B validation/analysis_review.py PROJECT

The command reads the stored cortical outputs and the original compressed shards. It also requires PROJECT/data/Task04_Hippocampus.tar, PROJECT/data/kvasir-seg.zip and PROJECT/data/pranet-benchmark-map.zip. The global-count comparator uses exactly the same tight reference crop and global candidate denominators as the primary block rule. Only outside-zero support is imposed. It is a fixed-mass subproblem, with no optimization over reference volume. The resulting unit intervals are stored in validation/conditioning.csv. Join to results/metadata.csv on uid. The level field indicates a single total, local counts or local counts plus the quarter-budget replies. A zero direction denotes an unresolved strict preference. The last two levels come from the original paired records. validation/checks.json also reports the enumeration and decision checks.

To regenerate the Mindboggle replay from source arrays before running that command, place the original volume archives in PROJECT/work_v2/mindboggle_raw/*_volumes.tar.gz and the fixed predictions in PROJECT/outputs/mindboggle_run/mindboggle_native_predictions.tar.gz. SCRATCH is a separate writable staging directory.

    python -B -u validation/transfer.py PROJECT SCRATCH

The initial manifest check found an extra pilot output and stopped before evaluation. The input wrapper now verifies that file too. The analysis selects the 98 volumes in the locked score manifest and never selects the extra pilot. This is recorded in validation/initial_manifest_check.log. The original three orientation exclusions are preserved. Full volume archives and cortical prediction arrays are not bundled here. Original source identifiers and case keys are retained for internal checks. Clear rights and privacy before sharing anything outside the author team.

S13 gives post hoc AMOS gap strata, quarter-budget directions, counts only, discordances, full replies and bytes. The interval limits are shifted upward by 1e-9. S14 includes all five fixed-budget rules and all four completion policies on 196 cortical comparisons. For fixed budgets use ratio_native, for completion use ratio_best. S15 gives median interval widths in unscaled Dice units and directional certificates for Task04 and Kvasir-SEG. S16 gives additional exchanges and break-even overhead, together with counts of distinct references demanded in full by at least one pair. These are sensitivity calculations without transport simulation or shared caching. In S14 and S16 empty fields are inapplicable. The two completion cost ratios always use sums over units, never an average of individual ratios.

The reproducibility package extends the selective access study. The primary image and training workflows remain in the earlier packages named above. The manuscript, TeX sources and working submission documents are distributed separately in the internal author archive. Do not run code/author.py to regenerate revised editorial documents. It belongs to the prior locked workflow.

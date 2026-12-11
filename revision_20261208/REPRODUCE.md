# Reproducing the grid and ranking extension

This is a local research handoff for author review. It contains derived records. Check permissions and privacy before redistributing any part of it. The separate author bundle contains the revised PDF and matching LaTeX archive. The two ZIP files under submission/ inside this extension archive are frozen **earlier** inputs needed to verify the original data and the lock. Do not use those versions for submission.

## Packages and layout

Extract Extension_Reproducibility.zip into an empty directory. Run all commands from the directory containing data/, outputs/, submission/ and revision_20261208/. Keep the original archive as a reference and use a scratch copy for reruns. Python scripts replace result files. SHA256SUMS gives SHA-256 digests relative to the extraction root. Use Python 3.14 with assertions enabled. The process pool uses the Python 3.14 buffersize argument. See revision_20261208/environment.json for the measured Python, hardware and package versions. NumPy, pandas, SciPy, nibabel and Pillow support CPU scoring and checks. Matplotlib renders the figures. PyTorch with compatible CUDA and bfloat16 support is needed for GPU replay and training.

## Fast check without external images

Run the following command on the included score records.

    python revision_20261208/code/statistics_panels.py

Compare revision_20261208/results/{means,ranks,phase_means,coverage,cohort_bounds,amos_reference}.csv with the archived versions. The script checks eligibility, neutral outcomes, reversals and signed certificates against the earlier AMOS22 records. It also compares all 800 records for the two previously evaluated Kvasir maps. Results use 2,000 clustered resamples for the extension. The original organ-macro analysis remains in the frozen submission/Reproducibility.zip. That earlier archive contains its own documentation. The extension does not repeat AMOS22 inference.

## From the original inputs

Obtain the three original archives listed in data/inputs.csv under the listed access conditions. Place the exact bytes under data/ using the indicated filenames. See LOCK.json for hashes. Downloads can change and may require manual access. Retain both LOCK.json and split.csv. The following first command verifies that existing lock, the original archives, the AMOS22 table, the earlier submission inputs and the split. The local lock predates extension training and scoring. It covers only the listed files. It is not public preregistration.

    python revision_20261208/code/lock.py
    python revision_20261208/code/replay.py
    python revision_20261208/code/score.py MRI Kvasir
    python revision_20261208/code/statistics_panels.py
    python revision_20261208/code/cost.py
    python revision_20261208/code/check.py
    python revision_20261208/code/width.py
    python revision_20261208/code/plot.py
    python revision_20261208/code/example.py

CPU-only users can omit replay.py and use the archived MRI predictions. For a new training run, make a separate copy with empty revision_20261208/models/ and revision_20261208/predictions/ directories, keep results/ present, and run the following command after lock verification and before replay.

    python revision_20261208/code/train.py

Training skips any variant whose prediction NPZ already exists. Each variant has one seed and 800 updates. GPU training, runtime and compressed file hashes can vary with environment and timestamps. Compare the decoded arrays and numeric rows. The supplied 600 segmentations were re-created exactly from the six saved network states on the original machine. This does not establish reproducibility across seeds. Timings are specific to the recorded hardware.

## How to read the outputs

- PROTOCOL.md and LOCK.json record the scope and prior exposure to these datasets. The 160/100 split is by volume. All 15 MRI pairs and all six endoscopy pairs are retained.
- results/*_centers.csv.gz contains one row per case, label, grid, sampling origin and offset. Read phase as text. The 64 MRI origins at (2,2,4) weight 16 unique center patterns. They are dependent. results/*_rows.csv.gz gives paired native and sampled scores plus both intervals at four diagonal origins. Center-only factorial and diagonal certificate denominators differ.
- S4 reproduces ranks.csv, S5 coverage.csv, S6 cost.csv and S7 matched_cost_decisions.csv. S1–S3 are unchanged legacy supplements. The primary row in S4 uses MRI, 2x2x4, offset 0, factorial, overall and delta 0.005. Reverse counts have eligible comparisons as the denominator. Coverage uses all rows. Gains and their confidence limits are in percentage points. Unresolved rows are retained.
- check.py verifies center sampling using direct indexing, tests 72 interval problems with linear programs, rechecks the main counts, and generates S7. The matched decision counts in S7 and the width-identity verification are additional analyses. The AMOS22 strata are exploratory. An early audit compared signed certificate fields with absolute counts. The corrected audit compares signed directions. This correction changed no source score or decision rule.
- Figure 8 uses phase_means.csv and coverage.csv. Supplementary Figure S1 is an illustrative MRI reversal selected after analysis. The code reads original slices and overlays the saved contours. The image is not used to estimate reversal frequency.
- For the revised paper, extract the standalone Manuscript_LaTeX.zip at the top of the author bundle into its own directory. Run latexmk -pdf -interaction=nonstopmode -halt-on-error media_submission.tex from that directory. The delivered PDF was compiled this way. Author details and declarations still require completion.


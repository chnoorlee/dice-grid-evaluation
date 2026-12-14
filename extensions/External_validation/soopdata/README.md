# SOOP external imaging sample

[PROTOCOL.md](PROTOCOL.md) records the local selection and processing rules. [LOCK.json](LOCK.json) binds the original protocol, release reader, complete sampling frame, selected cases and expected compressed file contents. This lock addresses input selection only. It has no external timestamp.

The sampling frame counts exact path matches in [OpenNeuro ds004889 v1.1.2](https://doi.org/10.18112/openneuro.ds004889.v1.1.2). The [dataset paper](https://doi.org/10.1038/s41597-024-03667-5) describes the broader clinical cohort. A count of acute stroke diagnoses in the paper cannot substitute for the number of published triples. The sample targets cases with an acute TRACE-space reference and cannot describe false alarms in the full suspected-stroke population.

## Check the supplied records

Run from the directory containing `soopdata` and `eval`. The offline check uses only the Python standard library. It verifies the frozen order and manifest coverage, eligibility accounting, recorded geometry tolerance and internal duplicate handling.

```text
python soopdata/verify.py
```

To check the original ISLES arrays against SOOP, supply the original 250-record `geometry/results/input_audit.json` from the ISLES reproducibility bundle. Use `--cache private/soop` to verify the byte count and SHA-256 digest of every downloaded file. Either flag can be supplied independently.

```text
python soopdata/verify.py --audit ORIGINAL/geometry/results/input_audit.json --cache private/soop
```

## Recreate the input audit

Work on a separate copy to preserve the saved results. Replace ORIGINAL with the path to the original bundle. Preserve exact bytes including line endings for locked files and `eval/geometry/prepare.py`. The run used Python 3.14.3, NiBabel 5.5.0, NumPy 2.4.4, SciPy 1.17.1 and Requests 2.33.1.

```text
python soopdata/select_cases.py
python soopdata/fetch.py
python soopdata/qc.py ORIGINAL/geometry/results/input_audit.json
python soopdata/verify.py --audit ORIGINAL/geometry/results/input_audit.json --cache private/soop
```

The optional first command compares the committed public file index to the locked files. The second fetches 407,480,946 compressed bytes from OpenNeuro S3 and checks git-annex digests from the pinned revision. The cache resides under `private/soop` and is excluded from the analytic release. The third command rewrites `qc.csv`, `qc_summary.json` and the external `input_audit.json`. The original ISLES input audit and external input audit are separate files.

The inference program should use cases with `eligible=1` in `qc.csv`, in rank order. For each case, `soopdata.load.load_case(case)` returns numerical metadata, the native and world-frame images as contiguous float16 arrays in channel–z–y–x order (TRACE then ADC), and the positive-valued acute reference as a Boolean array in x–y–z order. The stored images remain compressed. Both image frames are constructed in memory on demand using the original preparation functions. No mask intensity enters an image channel.

Exact-array comparison checks canonical float32 TRACE and ADC bytes across all cases. This screen cannot identify every possible repeat examination. A result in SOOP addresses transfer to another geographic sample under these acquisition and preprocessing conditions. It does not quantify clinical benefit.

## Additional checks after acquisition

The transfer log in `transfer.txt` records 57 temporary network errors. All 768 files passed verification on retry or first attempt. The independent `verify.py` check with both flags also passed. All 256 selected cases met the original input rules. There were no replacements, empty masks or exact image-array matches within the sample or against the ISLES audit.

After input QC, run `python soopdata/header_check.py` to regenerate `headers.csv` and `headers_summary.json` from the compressed cache. This secondary analysis leaves the locked sample unchanged. Each row compares transforms at the eight voxel-box corners in the supplied image axes. The maximum across-image discrepancy from the mask was 0 mm for sform and 0.001477 mm for qform. In contrast, 14 subjects had a discrepancy above 0.005 mm between the two header transforms within at least one file. The single case above 1 mm had scanner (1) and aligned (2) codes on all three files. Both transforms carried code 2 on all files of the other 255 subjects. Code-pair counts are reported in TRACE, ADC, mask order. The original preparation uses the best affine selected by NiBabel. No alternate affine was chosen using scores.

Mask values were exactly {0, 1} in 254 cases and {0, 2} in two. All references therefore encoded two levels. The nonbinary flag in `qc_summary.json` reports a departure from 0/1 encoding. Native spacing along the third canonical axis, rounded to the nearest millimeter, was 6 mm in 255 cases and 5 mm in one.

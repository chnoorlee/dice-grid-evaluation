# Additional SOOP inputs for the paired preprocessing study

This block was planned after seeing results for the first SOOP sample. The new cases come from the same [external dataset](https://doi.org/10.18112/openneuro.ds004889.v1.1.2). They provide a disjoint follow-up test of a change in input preprocessing at that site. Keep both samples and analyses distinct. The [local protocol](PROTOCOL.md) applies to input selection and preparation. It lacks an independent timestamp. The decision to study brain extraction is motivated by a documented acquisition difference. [SOOP](https://doi.org/10.1038/s41597-024-03667-5) retains the scalp after defacing, while [ISLES 2022](https://doi.org/10.1038/s41597-022-01875-5) applied a registered brain mask to DWI and ADC. Other acquisition and annotation differences remain.

## Inputs and reproducibility

Keep the original `soopdata` directory, including its archived input audit, beside `soop_extra`. The secondary lock binds the exact primary records. Rerun input preparation in a separate working copy to preserve those records. The Python environment and required original ISLES records are described [here](../soopdata/README.md). Replace ORIGINAL with the extracted ISLES reproducibility bundle. Execute the following from the directory containing both SOOP directories.

```text
python soop_extra/verify.py
python soop_extra/select_cases.py
python soop_extra/fetch.py
python soop_extra/qc.py ORIGINAL/geometry/results/input_audit.json
python soop_extra/header_check.py
python soop_extra/verify.py --audit ORIGINAL/geometry/results/input_audit.json --cache private/soop_extra
```

The first command verifies the supplied records offline, including disjoint subject identifiers and exact-array screening against the earlier SOOP audit. The optional second command checks the fixed git-annex paths and expected contents for ranks 257 through 352. The remaining commands acquire compressed files, reapply input quality checks, audit transforms and verify every compressed file against the manifest. The final command also checks canonical float32 image hashes against the original 250-entry ISLES input audit. Hash comparison detects exact array matches only.

The raw cache resides under `private/soop_extra` and is excluded from the public analysis bundle. Use `soop_extra.load.load_case(case)` for the unmodified inputs, with case identifiers in rank order from `qc.csv` where eligible equals 1. Both the loader and downloader are byte-for-byte copies of their primary counterparts after substituting the cache directory name. The verification script enforces this identity. The paired image-only branch is separate from these source files. Standard preprocessing uses the same TRACE and ADC channels, reference grid, standardization, orientation and interpolation as the first SOOP sample.


## Acquisition record

All 288 compressed files (169,198,125 bytes) matched the release. The log in `transfer.txt` records 16 temporary network errors. No file remained missing after automatic retries. All 96 designated triples passed QC with no replacements. None of the 192 canonical image arrays matched another case in this block, the primary SOOP inputs or the original ISLES inputs. The compressed image file digests were also distinct across the comparisons. The full and offline verification commands both passed.

The follow-up header audit found a maximum discrepancy between image and mask of 0 mm for sform and 0.000273 mm or less for qform. Within individual files the maximum difference between these transforms exceeded 0.005 mm in two cases. Neither exceeded 1 mm. All three files for each case carried code 2 for both transforms. All 96 masks used 0/1 encoding. Native spacing along the third canonical axis rounded to 6 mm for all 96 cases.

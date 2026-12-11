# Mindboggle-101 external validation receipt

This receipt records the Mindboggle-101 inference and scoring executed for the revision. The archived protocol SHA receipt predates the archived score table. See the [provenance addendum](../../analysis/mindboggle_provenance_addendum.md) for limits on the timing and independence claims.

## Cohort and protocol

- Source release: Mindboggle-101 release 3, Zenodo record 22070005 (DOI 10.5281/zenodo.22070005).
- Volumetric files: Hugging Face mirror `MedOtter/Mindboggle-101`, revision `d7f19a94c8d93488d345bd36a3fa41ef39f8c589` (CC BY-NC-SA 3.0).
- Released labeled volumes: 101. Paired volumes: 98. Excluded before scoring: Afterthought-1, Twins-2-1, Twins-2-2 (rotated native frame relative to FastSurfer's conformed grid).
- Fixed protocol: [`analysis/external_protocol_mindboggle.md`](../../analysis/external_protocol_mindboggle.md), SHA-256 `4447880d8e081cf80f8741ea23349133b1b72ee9054dc9978ea84c61aee80675`.
- Input manifest: [`data/mindboggle_inputs.csv`](../../data/mindboggle_inputs.csv), SHA-256 `e5da511f6366808bcf1c8c3d7838d6eb947336653dc72a2ee3f4926e35960d1c` (202 files, sizes and SHA-256 digests).

## Models

| Candidate | Code | Weights | SHA-256 |
|---|---|---|---|
| A: SynthSeg v1.0 | commit `2a2aa3bbfccb83f8253a51ca8b329b9938a2646d` | `synthseg_1.0.h5` | `7d2e32d298fe38dc51ea38e6a8e8fc5c665d56b63cddb409e8b199535f8b5298` |
| B: FastSurferVINN | FastSurfer v2.6.1, commit `6fa0b027267b9557414d23d8986b3aaf1e22022c` | `aparc_vinn_axial_v2.0.0.pkl` | `81ab25ccbfc432cc41fb6089d11ff2a45b5a88e659092096cb1e067269f806b8` |
| | | `aparc_vinn_coronal_v2.0.0.pkl` | `73813957e83ec99d2c4e22f7854308916ec276d66ab7ed8ef8bf3998ba05e289` |
| | | `aparc_vinn_sagittal_v2.0.0.pkl` | `edae6262d69526fea39a019f2dfd8df75eb705f8f025b9b97166e3e17b917414` |

FastSurfer was run with `--seg_only --no_cc --no_cereb --no_hypothal --no_biasfield --device cuda --viewagg_device cpu` and the `aseg.auto_noCCseg` output. SynthSeg v1.0 was run with the official `--v1` configuration and the NumPy 1.26 compatibility overlay. FastSurfer used PyTorch 2.8.0+cu128 (host driver 570.211.01, CUDA 12.8) because the host cannot run the pinned PyTorch 2.14/CUDA 13 build; the released code and weights were unchanged. SynthSeg used TensorFlow 2.21.0.

## Hardware

NVIDIA GeForce RTX 4090, 49,140 MiB, driver 570.211.01; 88 CPU cores; 188 GB RAM. Inference and scoring ran on the `gzq2` LAN host.

## Prediction archive

`Mindboggle_native_predictions.tar.gz` (93 MB) contains 202 cohort hard-label files, one separately named unscored FastSurfer pilot mask, and `sha256sum.txt`. The masks use the grids written by the two pipelines. SHA-256 of the archive: `69ccc1339c2123c0785730d1440e3fe54b04a72d6fdb9782cd1c9d922097b436`.

## Scoring outputs

| File | SHA-256 |
|---|---|
| `mindboggle_scores.csv` (1,568 comparison rows) | `152ce6bf6bf4cf3a0ac10dcd4f9bae9eeb27aa5fe8cab5868cc3ae627a681ba6` |
| `mindboggle_geometry.json` | `3e75c3b412fb0b41ee8e4e63ee6cb81ad2aa14900fa2fe2cd0807bb6d8fec3e2` |
| `mindboggle_summary.json` | `ed1c6a3b8266ce5d5855f784f48893ffe89f340df5815621f3c5bf3fc7d48fe5` |
| `table_mindboggle.tex` | `dedb35fd13d9a81cdd19b8d23d3a010c530d5e4b859778fad3476e992f22d49d` |
| `mindboggle_views.pdf` | `a936f790967d861558843affbcc75cc0990f9c51e1bba8b083725afd1658eb8a` |
| `mindboggle_margins.pdf` | `b20ce60e2e4bf93861d29b88d55ebe8ce6c66f656e386782cd4b645e8f447b84` |

On 2026-12-03 (America/New_York), a separate full scoring replay on `gzq2` reproduced the score CSV, geometry JSON, summary JSON and Table 3 byte for byte. This replay reused the archived masks. The independent direct-intersection check on MMRR-21-1 is recorded in `mindboggle_direct_check.json` (SHA-256 `9ffb0246d8fd5a6df16963ad9b1c7f7afccdacdcb866b6965da2ff0e9187325a`).

Run the analysis from the package root with:

```sh
python -B -m unittest discover -s analysis -p 'test*.py' -v
python -B analysis/fetch_mindboggle.py --root mindboggle/raw
python -B analysis/mindboggle.py --inputs mindboggle/raw --predictions mindboggle/predictions --outputs outputs
python -B analysis/summarize_mindboggle.py --outputs outputs --table manuscript/table_mindboggle.tex
python -B analysis/mindboggle_figure.py --case HLN-12-1 --inputs mindboggle/raw --predictions mindboggle/predictions --target manuscript/figures/mindboggle_views.pdf
python -B analysis/mindboggle_margins_figure.py --scores outputs/mindboggle_scores.csv --target manuscript/figures/mindboggle_margins.pdf
python -B analysis/verify_mindboggle_direct.py --inputs mindboggle/raw --predictions mindboggle/predictions --scores outputs/mindboggle_scores.csv --geometry outputs/mindboggle_geometry.json
```

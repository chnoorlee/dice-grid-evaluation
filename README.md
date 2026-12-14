# When does the evaluation grid change a Dice ranking?

Study code and numerical results for evaluating medical image segmentation masks on different voxel grids. Yongzhi Li, Wenzhou-Kean University. This release accompanies the manuscript and its supplementary material.

## Version 1.1.0

[Download the release](https://github.com/chnoorlee/dice-grid-evaluation/releases/tag/v1.1.0) or browse the [additional analyses](extensions/README.md). The repository now includes the native binary archive tests, endoscopy comparisons, held-out ISLES study, SOOP transfer and post hoc follow-up, FLARE22 recomputation experiment and additional plotting inputs. The [original tag](https://github.com/chnoorlee/dice-grid-evaluation/releases/tag/v1.0.0) remains available. Tables S1–S16 are in [supplement_files](supplement_files/).

Run both commands below from the repository root. The first checks the full manifest and selected original results. The second checks the additional numerical outcomes from stored records.

    python -B verify_release.py
    python -B extensions/verify_extensions.py

To rerun the analysis from image data, obtain the respective datasets and model assets from their original distributors. The environment and input manifests record the versions and file digests used in the experiments. Model inference has additional dependencies specific to each model. Historical protocols retain their original paths, machine labels and timing records. The frozen AMOS22 batch runner includes a host check specific to the original run.

| Directory | Contents |
| --- | --- |
| analysis, data, outputs | Native-grid Dice and coarse summaries, core evaluation and figure programs, original protocols, numerical outputs, and input and prediction manifests |
| revision_20261208 | Additional model pairs, training and case splits, and grid comparisons |
| revision_20261209 | Interpolation, oblique polyhedron intersection and numerical controls |
| revision_round2_20261209 | Nine-target AMOS22 continuous-output replay, independent oblique integration and self-copy controls |
| earlier/retrieval | Selective retrieval protocol, boundary-cell summaries, measured costs and per-pair results |
| figure_sources | Scripts and numeric sources for the hippocampal interpolation and oblique mechanism figures |
| supplement_files | Machine-readable supplementary Tables S1–S16 |

The full AMOS22 ledger is in [amos22_scores.csv](outputs/amos22_run/amos22_scores.csv). The [replay ledger](revision_round2_20261209/amos/results/paired_targets.csv) contains the nine historically selected case–organ pairs. The [other replay rows](revision_round2_20261209/amos/results/all_organs_selected_cases.csv) cover the other reference-positive organs on the same scans as well. These scans were selected by outcome. For the six oblique hemispheres, see the [polyhedron margins](revision_20261209/oblique/polyhedron_margins.csv), [independent midpoint scores](revision_round2_20261209/independent/scores.csv) and [self-copy controls](revision_round2_20261209/oblique/self_sampling_control.csv).

To reproduce the AMOS22 figure from verified native inputs, run the following from the root, replacing the two directory names with the paths to the images/labels and the frozen hard predictions:

    python analysis/amos22_figure.py --case amos_0132 --organ "left adrenal gland" --inputs INPUT_ROOT --predictions PREDICTION_ROOT --outputs outputs/amos22_run --target figure1.pdf

## Data access and terms

The public release contains original analysis code, numerical results, dataset identifiers and checksums. Obtain source images and annotations, voxelwise prediction fields and model weights separately under their respective terms. Public input locators accompany the corresponding cohorts and protocols. Existing public scores can be checked without acquiring those inputs.

Ji et al. released AMOS22 under Zenodo record 7262581. The record metadata specifies CC BY 4.0. The distributed dataset.json specifies CC BY-SA 4.0. The [original dataset paper, Supplement B.3](https://papers.nips.cc/paper_files/paper/2022/file/ee604e1bedbd069d9fc9328b7b9584be-Supplemental-Datasets_and_Benchmarks.pdf) specifies CC BY-NC-SA. This repository distributes numerical comparison results for AMOS22. For image or label reuse and any redistribution of derived voxelwise data, consult the original distributors and the terms accompanying the files. See the [AMOS22 record](https://doi.org/10.5281/zenodo.7262581), the [archived dataset descriptor](outputs/amos22_run/dataset.json) and the [benchmark publication](https://proceedings.neurips.cc/paper_files/paper/2022/hash/ee604e1bedbd069d9fc9328b7b9584be-Abstract-Datasets_and_Benchmarks.html).

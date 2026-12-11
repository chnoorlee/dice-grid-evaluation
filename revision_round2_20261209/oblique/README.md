# Oblique-grid figure and self-sampling controls

`oblique_overlays.pdf` is the final vector-contour figure with real T1 backgrounds. `oblique_overlays.png` is its 300 dpi version. The three rows show Afterthought-1, Twins-2-1, and Twins-2-2. The four columns show both models on an axial and a coronal plane. The figure was rendered from the final PDF and inspected. The scale bars represent 20 mm.

**Suggested caption.** Axial and coronal sections through the bilateral manual cortical centroid for the three Mindboggle-101 volumes with oblique grids. Yellow dashes outline the manual cortical ribbon. Cyan lines outline each model's native hard mask on the same physical plane. T1 intensities are trilinearly interpolated. Labels are sampled directly on each native lattice at 0.25 mm display spacing. Each axial/coronal pair shares one contrast window. T1 intensity outside the convex hull of the manual cortex on each section is suppressed for display. L indicates anatomical left. Scale bars represent 20 mm. T1 and manual labels adapted from the Mindboggle-101 release of Klein and Tourville.

All twelve archived NIfTI inputs matched the project's per-file SHA-256 digests. T1 and SynthSeg used coded sform and qform. Their largest qform/sform difference at a field-of-view corner was 0.001343 mm. Manual and FastSurfer headers had coded sform only. The manual unit is unspecified. The T1, stored in millimetres, matched the manual lattice to within 0.000025 mm across the eight field-of-view corners. For each case, SynthSeg matched the T1 in orientation and position to the precision of the stored manual affine. The voxel bases of FastSurfer and the manual reference differed by 7.24°, 18.35° and 23.16°, respectively, after reorientation to a common axis order.

The archived FastSurfer output grid was independently reconstructed as a 256-cube with 1 mm voxels, LIA orientation and its index (128,128,128) at the world coordinate of the source T1 index shape/2. Maximum corner discrepancies were 0.00000475, 0.00000146 and 0.00000315 mm. The conversion script passes the original MGZ affine directly into its NIfTI constructor. The original per-case MGZ intermediates were unavailable for direct binary comparison. These checks address the stored grid convention. The source images do not provide an independent registration standard or the historical sequence of transformations that generated the manual labels.

For each hemisphere, we sampled a model's binary mask at manual lattice centres and treated the resulting mask as a constructed reference. Its reference-centre Dice against the original is one by construction. The numerical polyhedral Dice of this pair ranged from 0.880834 to 0.883001 for FastSurfer and from 0.99999759 to 1 for SynthSeg. For FastSurfer, independently integrating the intersection with 16³ midpoints per reference voxel agreed with clipping within 0.00014 Dice. The eight-per-axis estimates are also retained. Two of the near-aligned SynthSeg midpoint estimates exceed one by 0.000000066 owing to unresolved boundary slivers. The raw values, the subsequent clipping refinement and its rationale are recorded. A high centre agreement can therefore coexist with loss of overlap in the thin cortical ribbon even when both masks come from a single prediction.

The original `PROTOCOL.md` states the audit plan. `CONTROL_REFINEMENT.md` records the subsequent numerical check. `self_sampling_control.csv` includes centroid estimates in world coordinates, in addition to all twelve control scores. `frame_checks.csv` and `header_audit.json` report the grid measurements. `display_slices.json` records the selected planes, display extents and contrast windows. Each case uses the pooled 0.5th and 99.5th intensity percentiles within the two displayed hulls. These display transforms are independent of the 3D scores.

## Source and attribution

The archived OSF download log and the input manifests identify the release-3 Extra-18 cohort file. Its local byte count and CRC-32 match the central-directory entry in the later dataset record's release-3 ZIP. This is a file-length and checksum comparison. The SHA-256 in `source_archive_receipt.json` was measured on the local cohort file. The current record labels this release CC BY 4.0. The 2012 source note bundled with the project labels the data CC BY-NC-SA 3.0. These source details support author review of attribution and permitted reuse of the adapted slices. [Current dataset record](https://zenodo.org/records/22070005) · [Original source note](https://huggingface.co/datasets/MedOtter/Mindboggle-101/blob/main/subject_sources_Mindboggle101.txt) · [Klein and Tourville, 2012](https://doi.org/10.3389/fnins.2012.00171)

## Reproduction

Run the following from the project root with Python 3.14.3, NumPy 2.4.4, SciPy 1.17.1, nibabel 5.5.0, Numba 0.65.1 and Matplotlib 3.10.8. The relative paths and subject list are inherited from the original oblique replay. Raw T1s, manual labels and predictions are extracted into a temporary directory during execution.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -B revision_round2_20261209/oblique/audit_overlays.py --threads 7
```

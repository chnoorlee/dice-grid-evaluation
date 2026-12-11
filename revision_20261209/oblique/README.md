# Native Dice on the three Mindboggle volumes with rotated grids

This exploratory extension reuses the two archived prediction files and the release-3 manual cortical reference for each originally excluded volume. It adds six paired hemispheric contrasts for these three selected volumes. Participants, repeated observations and earlier overlap with training or labeling pipelines preclude a prevalence estimate.

## Methods and results

We interpreted each foreground voxel as its affine-transformed physical cell and used both native foreground volumes in the denominator. All reference spatial-unit fields were unspecified. We interpreted their coordinates in the same millimetre frame as the predictions and checked reference shape and affine against the original T1 header. The reference-lattice comparator uses nearest-centre lookup on the full support, including foreground outside the field of view of the other mask.

For the prespecified calculation in this exploratory addendum, we subdivided each manual foreground voxel into octants. An axis-aligned bounding box of a transformed octant in prediction coordinates encloses the entire octant. If every prediction cell touched by that box carries foreground, its volume enters both bounds. If every such cell is background, its volume contributes zero. Otherwise, the octant is subdivided, and at depth four its remaining volume enters only the upper bound. Zero extension applies outside the prediction lattice. Subtracting opposite endpoints gives the paired difference interval. At depth four all six paired intervals included zero, with widths from 0.04280 to 0.06305. No strict direction was certified by this calculation.

We subsequently refined **all twelve** scores using deterministic numerical intersection of the native voxel polyhedra. We clipped a source voxel's faces against the six half-spaces of each potentially intersecting target voxel, triangulated the resulting convex polyhedron faces, and summed the tetrahedral volumes from an interior point. On uniform foreground/background neighborhoods the full/zero volume is available directly. We evaluated each score again after exchanging the two masks. All twelve forward and reverse estimates lay inside their corresponding depth-four intervals; the largest forward/reverse difference was 9.99e-16 Dice units. The point estimates are floating-point computations, and the forward/reverse difference measures agreement only.

| Volume | Hemisphere | Depth-four geometric margin interval | Refined geometric margin | Reference-centre margin | Strict reversal |
| --- | --- | --- | ---: | ---: | --- |
| Afterthought-1 | Left | [−0.02798, +0.03193] | +0.007745 | −0.087319 | Yes |
| Afterthought-1 | Right | [−0.02879, +0.03114] | +0.007077 | −0.085376 | Yes |
| Twins-2-1 | Left | [−0.03125, +0.03181] | +0.006555 | −0.089464 | Yes |
| Twins-2-1 | Right | [−0.03553, +0.02710] | +0.001573 | −0.091836 | Ineligible |
| Twins-2-2 | Left | [−0.01437, +0.02844] | +0.006135 | −0.086327 | Yes |
| Twins-2-2 | Right | [−0.01498, +0.02860] | +0.005902 | −0.086310 | Yes |

Margins are SynthSeg minus FastSurferVINN. Displayed interval endpoints round outwards. The geometric margin on the right cortex of Twins-2-1 fell within the 0.005 deadband. The other five margins were eligible and opposite in sign to their reference-centre estimates. These findings are specific to the three selected volumes, six non-independent hemispheric contrasts, the two fixed models, and the common physical-frame assumption. The 98-volume historical results remain separate. The oblique experiment evaluated native overlap and reference-centre sampling. It supplied no rotated-grid occupancy/retrieval experiments or registration accuracy assessment.

## Reproduction

From the research project root in PowerShell, with Python 3.14.3, NumPy 2.4.4, nibabel 5.5.0 and Numba 0.65.1 installed, run

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -B revision_20261209/oblique/check_phantoms.py
python -B revision_20261209/oblique/run_oblique.py --threads 8
python -B revision_20261209/oblique/refine.py --threads 8
```

The final two commands accept `--project PATH` to locate the files below and `--out PATH` to select the results directory. The refinement reads the depth-four score table in that results directory. The archive members are extracted into a temporary directory and verified individually against the original manifests. The manual T1 files are used only for checking their headers.

| Required input path relative to the research project | SHA-256 |
| --- | --- |
| `work_v2/mindboggle_raw/Extra-18_volumes.tar.gz` | `0346e3e78f9e79c2f0770e88aa9ac63aa94ee48c81d7ea6e3e059db0cfba4484` |
| `outputs/mindboggle_run/mindboggle_native_predictions.tar.gz` | `69ccc1339c2123c0785730d1440e3fe54b04a72d6fdb9782cd1c9d922097b436` |
| `data/mindboggle_inputs.csv` | `e5da511f6366808bcf1c8c3d7838d6eb947336653dc72a2ee3f4926e35960d1c` |
| `outputs/mindboggle_run/predictions.sha256` | `3a84d4ce7964660f664b2312dffb45fb7c37038f684e67a92eabd1c93f1088b0` |

The primary addendum is recorded in `PROTOCOL.md` (SHA-256 `7886358eef64f64f3d616c1e12838829eb562752ba08c978acd3d49ac8eec4ad`). The refinement is recorded in `REFINEMENT.md` (SHA-256 `ad03f7990ed906d5e723a92b00f3e09c546c376e11b7e54147a9e3f4d5a81ad8`). Both are local records. Historical cohort definitions, release information and prediction provenance appear in `analysis/external_protocol_mindboggle.md`, `analysis/mindboggle_provenance_addendum.md` and `outputs/mindboggle_run/README.md` in the project.

`native_scores.csv` and `paired_margins.csv` hold the primary score bounds and paired intervals. `polyhedron_scores.csv` and `polyhedron_margins.csv` hold the numerical refinement and its decisions. `headers.json` identifies the nine masks and records the native affine, shape, units and SHA-256. `phantoms.json` records eight analytic examples, each tested at depths zero through four, including aligned/translated/rotated/disjoint, anisotropic and empty inputs. Both clipping directions agreed with every analytic Dice within 4.5e-16. The project-level companion `revision_20261209/validation/check_oblique_polyhedra.py` uses a different half-space-vertex and convex-hull calculation on 24 small mask pairs with independent 3D rotations, translations, anisotropy and optional reflection (SciPy 1.17.1); its numerical references lay within the forward and reverse interval estimates in all 24 cases.

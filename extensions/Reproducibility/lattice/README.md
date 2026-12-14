# Binary native-lattice audit of Task04

## Scope and interpretation

The population consists of the complete original 100 held-out volumes, two binary foreground labels, 15 unordered classifier pairs and four diagonal phases (1,3,5,7)/8 on the (2,2,4) coarse grid. Each of the 12,000 queries concerns only one exact archive. It contains the fractions of the reference, both candidates and their intersection in every coarse cell, the common finite native unit grid and known empty space outside it. Repeated phases, pairs and labels are dependent. None of the proportions below estimates an independent-subject prevalence. The analysis introduces no new training or test subjects.

The tables use the strict threshold 0.005000001 for the signed difference Dice(A,R) minus Dice(B,R). The deadband includes both boundaries. Native eligibility requires a strict native difference. Reversal requires a strict center-sampled difference in the opposite direction. Near requires native eligibility and an absolute difference at most 0.020000001. These strata overlap.

The conclusion concerns a fixed, single-phase binary observation model. Additional labels, phases, known candidates, anatomy or image intensities may change identifiability. The feasible alternatives need not be plausible segmentations or compatible with the other label. A proof of ambiguity concerns the information in this archive. It makes no clinical accuracy claim and does not establish a change in cohort ranking. Exact masses are essential to the parity step. Its behavior on rounded fractions is outside the analysis.

## Design and evidence

- PROTOCOL.md and LOCK.sha256 preserve the primary local plan and source hashes. Existing baseline outcomes were known. The input audit matches keys, native and sampled scores and joint interval endpoints against the original release. The maximum absolute discrepancy was below 2e-16.
- results/ledger.csv.gz records every primary event, including exact integer numerators, classifications and SHA-256 commitments to the two reference examples. results/summary.csv contains phase and label breakdowns. results/receipt.json records the platform, versions, elapsed time and hashes.
- FOLLOWUP.md and FOLLOWUP.sha256 were written after inspecting the primary table and before solving the residual queries. All 799 primary unresolved events entered this data-informed methodological follow-up.
- ORDERS.md and ORDERS.sha256 record the later exploratory split of non-certifiable queries. The search includes every event with one demonstrated strict sign and room for the other sign in the primary enclosure. This gives 1,880 tests, including redundant cross-checks of strict decisions subsequently made in the first follow-up.
- The separate finite field-of-view control in fov.py only replaces the continuous cell capacity of 512 with the exact in-field capacity. Both endpoints matched the original baseline for every event, with zero width reduction and the same single uniform strict decision. Its ledger and receipt are in fov/.
- proof.tex gives the mathematical argument. The four historical phase settings allow exact integer arithmetic in units of 1/32 of a native voxel. The primary method uses parity recovery and propagation for outer bounds, and verified rearrangements within identical footprint groups for attained scores. Only the latter use original masks beyond archive construction and validation. The two methods give an enclosure and feasible examples. They need not yield globally sharp endpoints.
- In the retrospective decision search the original strict direction selects the sign to test. The original masks are never imposed to support an impossibility claim. For an anonymous archive one can obtain an arbitrary feasible assignment and query its strict sign, or test both signs. Any feasible deadband example already excludes a uniform strict decision. In the two-order follow-up the direction is the strict sign of a verified within-group example, also when the original margin is neutral.

## Numerical safeguards

The decision problem uses one-hot local patterns or an equivalent integer epigraph. Both formulations keep every feasible count vector. Sorting the local class costs attains the least directed numerator. A feasible epigraph solution can overstate this least cost, so feasibility is accepted only after constructing actual binary masks and checking every archived mass and the signed score in integer arithmetic.

Strict exclusions use integer bounds or a completed infeasibility determination by the finite-domain CP-SAT solver. All feasibility constraints and cutoffs are integers. The one-hot search disables linear relaxation. The compact search enables linear relaxation with use_exact_lp_reason set to true. It uses integer reasons for propagation. See the [solver parameter definition](https://github.com/google/or-tools/blob/v9.15/ortools/sat/sat_parameters.proto#L1384-L1388) and [infeasible relaxation handling](https://github.com/google/or-tools/blob/v9.15/ortools/sat/linear_programming_constraint.cc#L1025-L1046). A time limit, a real-valued relaxation bound, a rounded optimizer score or a failed heuristic never certifies a decision. These are computational results subject to solver and implementation correctness. No independent formal proof trace of each CP-SAT infeasibility is provided.

Every follow-up receipt records code hashes, number of workers, budget, previous pass if any, elapsed seconds and event hash. Each worker uses one solver thread. A deterministic time budget is in CP-SAT units, except the three witness-only SciPy/HiGHS passes and one Z3 pass, which use a wall-clock limit per event. Their CP time column is zero. The Boolean Z3 5.0.0 search had a 160-second limit for the last outstanding decision event and returned unknown. The HiGHS solver statuses have no evidentiary role. They may supply counts only if those counts lead to an exactly verified binary witness. With oversized finite substitutes for unbounded sides, the first two versions failed even on a feasible diagnostic instance. These unsuccessful passes remain visible as unresolved. The third version uses true infinite bounds. The later independent raster audit verifies every retained witness using a separate 4 by 4 by 2 subvoxel binning procedure.

## Environment and rerun

Primary and follow-up runs used Python 3.14.3 on Windows, NumPy 2.4.4, SciPy 1.17.1, nibabel 5.5.0 and OR-Tools 9.15.6755. Z3 5.0.0 is only needed to rerun follow15. The process-pool runner uses the Python 3.14 buffersize option. Preserve file bytes when checking SHA-256 digests. The original tar, predicted masks and frozen release ledger must occupy the relative paths listed in LOCK.sha256 for a complete rerun. No raw or reconstructed masks are included in the public audit. File indices are zero-based in the expanded primary ledger. The follow-up counterexample byte commitment is SHA-256 of three consecutive NumPy packbits arrays, in R,A,B order with C-order rasterization, big-endian bit order and per-mask trailing zero padding.

A public audit uses the Python standard library to recompute decision classifications and strata from the recorded numerators and to check ledger, plan and code hashes. It does not regenerate masks or re-solve infeasibility queries. A complete private rerun requires the original inputs. Keep the frozen results/ directory intact since its receipt includes machine-dependent timestamps and is committed in FOLLOWUP.sha256. Generate a new primary output with a different directory name and compare event fields. Follow-up scripts always read the frozen primary ledger. When rerunning the historical sequence in a separate copy, preserve all frozen inputs, including the first three follow-up receipts referenced by ORDERS.sha256. Use a distinct output path such as rerun/follow1 to avoid overwriting tables. A private mask directory is keyed by the final directory name, so perform replays in an isolated copy. Deterministic solver budgets may lead to different unresolved sets or feasible witnesses on other builds. Compare exact outcomes and audit all returned masks.


Run from this directory. A complete audit can use the following commands.

```text
python verify.py
python -m unittest -v test_lattice test_exact test_refined
python verify.py --private
python verify.py --private --out regenerated
python replay.py all
python replay.py results fov --execute
python replay.py all --execute
```

The first command performs the public audit, with no external packages or original masks. The second exercises small exhaustive cases and alternate formulations. The third and fourth require local source masks and retained private realizations. The fifth prints the historical commands. The final two require the source inputs. Use one execution command in a fresh copy. The last reruns all historical searches with their original caps and selections. Prior stage selections are read from their frozen event ledgers so the originally requested subset is always audited, even if a new runtime changes a timeout. Each replay writes its own fresh ledger. The original private examples are unnecessary for this type of replay. An exact comparison of the regenerated scores and all four archived vectors takes place before a feasible search result is written. A public digest of a mask by itself cannot establish feasibility without the mask.

## Stage guide

- follow1 used the full one-hot pattern model and follow2 independently tested all 799 events with the compact model. The latter agreed with all 535 conclusions reached by the former, including the 71 direct lower bounds. follow3 and follow4 increased the deterministic budget on the outstanding queries.
- follow5 tried hints from the native masks, follow6 through follow8 used HiGHS only to construct proposals, follow9 returned to archive-only search, and follow10 attempted a restricted construction with native candidate group counts. The hinted and restricted searches have no authority to exclude any candidate order. follow11 tested the compact integer objective with the threshold imposed as a constraint. This pass settled two further strict exclusions.
- follow12 added pairwise cell consistency. For every pair of cells, project their finite weighted-sum solutions onto their overlapping count variables, and remove a tuple when no tuple in the other cell agrees on all those counts. Every global solution has a matching tuple in both cells, so these deletions are safe. follow13 and follow14 also excluded locally unsupported pairs of counts and added valid bounds on their sums and differences. follow15 translated the one-hot model to a Boolean pseudo-Boolean problem. follow16 added the primary intersection bounds to the compact formulation and represented the positive parts by integer maxima.
- orders1 began from all 1,880 primary two-sign candidates. orders2 and orders3 independently continued from orders1 timeouts. orders4 considered all orders2 timeouts with the projected cuts. Later orders passes used increased compact-model limits across every remaining timeout of the preceding pass. Results from distinct models or overlapping passes are reconciled by zero-based event index. Any contradiction stops verification.
- The frozen per-stage code copies retain their original SHA-256 digests for replay. Read lattice.py, exact.py, compact.py and proof.tex for the main algorithm. Read verify.py for the independent ledger and witness checks.

## Reading the final tables

- final/follow_ledger.csv gives all 799 residual decisions, their pass histories, one source and, if found, a verified alternative numerator and commitment. final/follow_summary.csv gives the corresponding strata. final/final_summary.csv updates all 12,000 decision classifications. Its both column still counts only strict-sign examples available before the dedicated two-order stage.
- final/orders_ledger.csv and final/orders_summary.csv are the subsequent full decomposition. Baseline and added denote uniform strict decisions. Both means two strict signs have explicit realizations. One plus deadband means one strict sign is attainable, a deadband example exists, and the opposite strict sign was excluded. Opposite unresolved means a uniform strict order is already disproved and the second strict sign is still underdetermined computationally. Decision unresolved means the search did not establish whether a uniform strict order is forced.
- Interval-width columns in the primary summary describe only the enclosing and attained ranges of the first pass. None of the later feasibility searches estimates new widths.


## Observed results

The original first pass gave the following counts. Both signs is a subset of no uniform order.

| Event stratum | Events | Continuous strict | Additional strict | No uniform order | Unresolved | Both signs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 12,000 | 1 | 895 | 10,305 | 799 | 7,089 |
| Native eligible | 8,540 | 1 | 895 | 6,845 | 799 | 3,718 |
| Strict reversal | 1,064 | 0 | 18 | 986 | 60 | 618 |
| Near | 6,184 | 0 | 61 | 5,984 | 139 | 3,588 |
| Native deadband | 3,460 | 0 | 0 | 3,460 | 0 | 3,371 |

The first-pass mean widths across all 12,000 queries were 0.0850644 for the continuous interval, 0.0396596 for the lattice enclosure and 0.0317984 between the two constructed scores. Of 799 unresolved decisions, the subsequent search identified 496 additional uniform strict decisions and 302 counterexamples. One remained unresolved. The two-order analysis then gave the following disjoint partition within each row.

| Event stratum | Events | Continuous strict | Additional strict | Both signs | One sign plus deadband | Opposite unresolved | Decision unresolved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 12,000 | 1 | 1,391 | 7,844 | 2,752 | 11 | 1 |
| Native eligible | 8,540 | 1 | 1,391 | 4,438 | 2,698 | 11 | 1 |
| Strict reversal | 1,064 | 0 | 56 | 718 | 288 | 2 | 0 |
| Near | 6,184 | 0 | 126 | 4,189 | 1,863 | 6 | 0 |
| Native deadband | 3,460 | 0 | 0 | 3,406 | 54 | 0 | 0 |

Of 11,999 continuous abstentions, 1,391 can be resolved by the native binary constraints, across 75 volumes. For at least 10,607 abstentions a verified counterexample rules out any uniform strict decision even under these constraints. In 11 of those cases the availability of a second strict order remains unknown. Index 9950 is a separate unresolved decision. All 100 volumes had at least one query with two attainable strict signs. A query with both signs can also have a deadband realization. The table does not count all such realizations.

The primary witness hashes encode sorted foreground flat indices of the constructed reference in C order as little-endian signed 64-bit integers. With the original inputs, run `python check_primary.py` to reconstruct both references without the primary sparse overlap matrix. This check recovered all 24,000 hashes and verified archive equality by subvoxel rasterization with the candidates fixed. The private audit also verified all 456 recorded feasible outputs of the decision passes and 825 of the two-order passes by rasterization. These totals count repeated searches of some queries. The 12 tests and the three audit logs are included.


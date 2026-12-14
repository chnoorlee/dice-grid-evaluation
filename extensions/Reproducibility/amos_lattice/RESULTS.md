# What can still be learned from the AMOS22 archive?

The frozen post hoc audit selected 1,619 distinct scan–label–phase events from 563 scan–label pairs on 233 scans. The strata overlap. Each alternative reference is binary on the actual native lattice, has the original foreground volume, and matches the archived R, A, B and A∩B fractions exactly at the selected phase. Both full native predictions are held fixed.

| Stratum | Events | Opposite strict | Additional loss of strict order | Guaranteed with native A and B | Unresolved | Original joint certificate |
|---|---:|---:|---:|---:|---:|---:|
| Union | 1,619 | 769 | 467 | 57 | 326 | 3 |
| Coarse reversal | 451 | 199 | 59 | 30 | 163 | 3 |
| Close native gap | 1,336 | 679 | 440 | 29 | 188 | 0 |
| Both | 168 | 109 | 32 | 2 | 25 | 0 |
| Reference-grid reversal, four phases each | 36 | 22 | 0 | 0 | 14 | 0 |

The first four outcome columns partition each group. All original joint certificates are among the conditional guarantees. Of the 448 previously uncertified coarse reversals, 258 admit a binary witness against the original strict order, 27 gain a guarantee when native A and B are supplied, and 163 remain unresolved. Among 1,336 close comparisons the corresponding counts are 1,119, 29 and 188. Thus even a perfect binary-lattice procedure restricted to these records could not certify the observed strict order for the witnessed cases.

The 199 strictly opposite coarse-reversal witnesses span 160 scan–label pairs on 116 scans. Requiring unchanged reference center samples still allows 189 strict opposites. Also requiring unchanged aligned block counts via a per-column restriction allows 97. The analogous counts among close comparisons are 679, 616 and 338. Of nine reference-center reversals, eight admit at least one opposite strict witness in the four shifted archives. This last result concerns retaining a shifted archive for those cases. It does not demonstrate ambiguity if the full native reference is retained.

For the separate aligned-only count archive, exact conditional extrema allow an opposite strict order for 540 of 563 scan–label pairs, loss alone for 14 and a guarantee for nine. Both native predictions remain fixed. This record is distinct from each shifted archive.

These are constructive finite-sample lower bounds on ambiguity, conditional on the chosen records. Alternative masks need not be anatomically plausible. A separate construction is made for each phase and organ. Neither independent replicates nor a change of leaderboard winner can be inferred from these counts.

## Reproduction checks

The original run used six single-threaded CPU workers on Linux. Both native Dice values matched the frozen ledger exactly. All 10,840 endpoint rescoring checks passed. The maximum discrepancy between the physical gap and its linear objective was 1.055 × 10⁻¹² or smaller. The integer projection of the original reference matched the physical fractional projection exactly, and every signed integer change summed to zero per retained cell. All four test methods passed on Linux and Windows. Rebuilding the six result tables from the per-scan shards and the released score ledger on Windows gave byte-identical CSV files. JSON receipts agreed after line-ending normalization.


# Direction of clipping and measured runtime

This additional timing check was designed after observing substantial oversegmentation by U-W on the first 256 SOOP cases. It is exploratory. Keep the original endpoint, thresholds, cohort, masks and classifier fixed. Directional alternatives can improve the baseline when one mask is much smaller. The primary timing experiment stays unchanged.

Use loaded masks, one processor with six Numba threads and one OpenBLAS thread. For every U-W versus P-N comparison recompute P-N on the common grid and score U-W with each of the following methods.

- Forward. Traverse the U-W foreground to clip against the reference, as in the main study.
- Reverse. Traverse the reference foreground to clip against U-W.
- Smaller. Count both foregrounds and traverse the one with fewer cells, defaulting to forward for equal counts. Charge the extra counts. Cell count ignores cell size and orientation, so this is a heuristic choice of traversal for full clipping.
- Hybrid. Use the unchanged 4 by 4 by 4 midpoint rule on reference cells with forward clipping if the absolute margin is at most 0.010000001.
- Reverse hybrid. Use the same midpoint rule and threshold with reverse clipping on fallback.

Warm up each method on the first scan of each cohort. Rotate starting method by one position on every repeat and every new case. Record three repetitions per method and sum the within-case medians separately for 52 ISLES development and 256 SOOP external cases. Exclude loading, JIT compilation and reporting. Check all case IDs, forward and hybrid margins and fallback flags against the first timing run. Verify agreement of full-clipping margins within 1e-7. Count three-state discrepancies relative to forward clipping for all strategies. This experiment measures scoring time on one machine under current system load. It cannot predict full pipeline time.

To recalculate the summary from numerical records only, run python eval/reverse.py. For a fresh measurement after preparing the inputs for timing.py and completing the prior timings, run python eval/reverse.py --measure with NUMBA_NUM_THREADS=6 and OPENBLAS_NUM_THREADS=1. New measurements overwrite only the reverse timing files in the working copy.
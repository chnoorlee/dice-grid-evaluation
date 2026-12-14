# When does the evaluation grid change a Dice ranking?

Supporting calculations for the revision of 12 December 2026. Keep the distributed results intact and work on a copy. The initial code, score ledgers, supplementary CSV tables and frozen replay analyses are in [release v1.0.0](https://github.com/chnoorlee/dice-grid-evaluation/releases/tag/v1.0.0). This companion archive adds the analyses listed below. It was prepared for review and is separate from that tag.

This archive includes code, dataset-relative identifiers, hashes and numerical measurements. The individual data providers set the terms for obtaining images, labels, checkpoints and prediction maps. No source images, mask arrays, weights, logits or private reconstruction bundles are included. The protocols and hashes are local records. They do not establish independent registration or priority. Host clocks differed, so do not order experiments across machines by timestamps. The analytical sequence, including post hoc work, is described in the manuscript and local plans.

## Index of evidence

| Analysis | Primary records | Check on a working copy |
| --- | --- | --- |
| Original panels, leader and margin sensitivity | ranks/results, ranks/PROTOCOL.md | From ranks run python check_results.py --release PATH_TO_V1 --output results. Point to the directory holding outputs and revision_20261209. |
| Polyp maps, square grids, integer strides and count pooling | competition/results, including alternate inputs and sensitivity analyses | From competition run python verify.py. The optional image checks require reacquiring the inputs identified in SOURCES.json. See the README there. |
| Center-held-out ISLES comparison | geometry/results/{scores,pairs,models}.csv, accuracy.json | See geometry/README.md and the seed checks below. Scope all, seed avg and pair UW-PN identify the primary ensemble in pairs.csv. |
| Native binary feasibility for hippocampal MRI | lattice/final, stage ledgers and receipts | From lattice run python verify.py with the standard library. See its README for direct mask checks and solver replays. Timeouts remain open. Contradiction checks on the ledgers are distinct from independently certified proofs of infeasibility. |
| Reference alternatives with fixed AMOS22 masks | amos_lattice/results/summary.csv, results/shifted.csv and shards | From amos_lattice run python summarize.py PATH_TO_V1/outputs/amos22_run/amos22_scores.csv --shards shards --output rerun. See README there for the full replay. |
| Worst-case separation and lossless coding | universal/DESIGN.md, sizes.csv and receipt.json | From this root run python universal/check.py using NumPy. Add --archive PATH_TO_Task04_Hippocampus.tar --split PATH_TO_V1/revision_20261208/split.csv for the full mask round trip with NiBabel. |

## Stroke model sensitivity

Each batch uses the same 52 test entries and the same initial training split. Seeds 20261212 and 20261213 form the original pair. The two later pairs were fixed after the original scores were inspected. See geometry/REPEAT.md. Bootstrap draws always use seed 20261212. Each of four architectures and grid combinations has six fits. Each consecutive pair yields one additional ensemble per combination. These ensembles share cases with the individual runs. No scores from the sensitivity extension enter the primary ensemble.

For a CPU check use the versions in geometry/README.md. Run in the root of a working copy with native file endings.

~~~sh
python geometry/analyze.py
python repeat14/geometry/analyze.py
python repeat16/geometry/analyze.py
python seed_summary.py
python stroke_figures.py --output rendered
~~~

The summary rechecks 52-case paired shifts and their intervals, individual reversals, six mean comparisons and the leader under each rule. Fit 12/13 denotes the original two-seed ensemble. Rates use the eligible count for that row. The figure command uses Matplotlib 3.10.8 and computes the scatter and interval panels from the original ledger. To reproduce the spatial panel add --replay private/testout using the original matching private bundles. New fits may differ slightly and will have their own file hashes.

For a full refit follow geometry/README.md. The repeat directories are already populated. To verify their generation, place make_repeats.py and the original geometry directory in a separate empty folder, then run python make_repeats.py. Only the training and sampler seed tokens and the corresponding locks change. For each additional pair on the training host use its directory as working root, linking the original cache and input audit into that directory. For example, after the original preparation and with the same GPU environment, run from the parent of repeat14 and repeat16 in a fresh training workspace.

~~~bash
set -e
export CUDA_VISIBLE_DEVICES=0  # choose an available GPU
export PYTHON=python  # use the prepared training environment
for s in 14 16
do
  (
    cd "repeat$s"
    ln -s ../cache cache
    ln -s ../input_audit.json input_audit.json
    t=$((s+1))
    bash geometry/queue.sh UW-202612$s UN-202612$s UW-202612$t UN-202612$t &
    up=$!
    bash geometry/queue.sh PN-202612$s PW-202612$s PN-202612$t PW-202612$t &
    pp=$!
    wait "$up"
    wait "$pp"
    python geometry/sample.py
  )
done
~~~

Score each repeat using the CPU instructions in geometry/README.md with its own geometry directory and testout. For the optional post hoc check of residual midpoint disagreements, place the three matching testout directories under private/testout, private/testout14 and private/testout16 at this root. Run python seed_summary.py --refine. This uses both 32 and 64 subintervals per axis for each world-grid mask in each residual pair and writes midpoint_followup.json. The original adaptive comparison uses 8 or 16 subintervals for each mask separately. Clipping determines the reported score throughout.

## Interpretation

A case, a label, a pair of predictions and an origin define a comparison. These units are repeated within scans. Strict reversal requires two opposite strict margins. Entering the neutral band suffices to refute a guaranteed strict order. Separate phase archives allow separate alternatives. The experiments provide no estimate of the prevalence of official leaderboard changes or of anatomical truth. Published data licenses, including the differing AMOS22 notices recorded in the manuscript, continue to apply.

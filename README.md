# UHN surgery planning: factorial retrospective experiment

One common cohort and feature representation. Booked, uncapped Accuracy-trained (AT), original Decision-aware (DA-0), refined Decision-aware (DA-1), Perfect advice and Hindsight. DA-1 removes the regret contribution of components whose feasible assignment is unique, but retains every case in displayed accuracy loss. No cross-validation or test-based configuration selection.

## Run

Use Python 3.12 and a full Gurobi license. Existing paper_v2 context pickles are compatible; the new run uses artifacts/paper_v3 and must not overwrite previous results.

```bash
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
python -m pytest -q
# Only if the existing context is unavailable:
# python -m experiments.prepare --workbook /path/to/UHNOperating_RoomScheduling2011-2013.xlsx
python -m experiments.run --stage all --cores 15
python -m analysis.report
```

Stages: train, evaluate, stress, all. The same command resumes an interrupted run. Evaluation results are partitioned by scenario, response setting, planner and policy; completed partitions are skipped. Training checkpoints and cache files are reused. To run a development subset, specify a new --out directory and --scenarios, --ties, --at-lambdas, --da-lambdas, --mus. For longer retries of unresolved evaluation components, use --extra-retry-seconds 3600. The training MM budget and primary solver defaults are unchanged. --secondary-seconds defaults to 5 seconds; no secondary optimality proof is required. This is a best-effort wall-clock budget, including setup before the solve, not a hard operating-system deadline.

## Matrix and scientific specification

- 78 training and 26 test weeks; features, response function, fixed roster, costs and regularization unchanged.
- AT: lambda = 0.05, 0.1, 0.5, 1, 5. One LAD fit per lambda across all scenarios and rules.
- DA-0 and DA-1: lambda = 0.05, 0.1, 0.5, 1; mu = 0, 0.125, 0.5, 2. Initialize both with the AT coefficients at the same lambda; each rule is used in both MM and evaluation.
- T0: primary only; T1: deterministic SHA-derived linear assignment score; T2: maximum predicted block load; T3: sum of squared predicted block loads. Each secondary solve starts from the certified primary optimum, preserves its cost to numerical tolerance, and falls back to it if no feasible improvement is found. Secondary ranking uses planning durations only (actual durations only for the explicitly infeasible-in-practice Hindsight reference). Cache primary solutions separately from secondary solutions, and do not solve secondaries on invariant assignments.
- DA-1 excludes unique-assignment components from planned overtime and underestimation, retains the original week denominator and accuracy loss across all cases, and skips their planner calls. MM certificates account for the selected primary-cost gap. The unpenalized bound decrease diagnostic subtracts regularization and accuracy penalty changes.
- 10 scenarios, 40 configurations per planner per scenario, 1,600 nominal evaluations and 1,280 DA fits (plus 5 shared AT fits). Existing frozen-response stress settings are retained for the learned policies, Booked and Hindsight; 2,964 additional stress evaluations. These are evaluations of existing policies, not new fits.
- Retrospective evidence: earlier test outcomes have been inspected. Report the grid transparently rather than selecting the best test configuration.

## Outputs

- policies/ — coefficients, per-iteration MM checkpoints and training diagnostics.
- plans_primary/ and plans_secondary/ — content-addressed scheduling results including bounds and assignments; secondary keys include rule and time budget.
- evaluation/nominal/ and evaluation/stress/ — compressed case, block and component CSVs per configuration, plus a completion marker. Case files include eligible and selected blocks, original and Booked blocks, raw/displayed/reviewed durations and behavioral regime; component files include original and refined regret bounds, absolute correction sums, primary and secondary solver information.
- analysis.report — coverage-checked weekly, site and overall tables, paired differences relative to Booked and matched DA variants, disturbance-regret plots, and training trajectories. Use --main-only to report before stress completes; optional --bootstrap uses saved weekly observations.

## Code

- surgery/: data, instances, features, costs, learning, schedule and solver.
- experiments/: prepare, config, run, cache and stress settings.
- analysis/: report, comparisons and operational audit.
- tests/: mathematical and workflow regression tests.

The two-line surgery.weekly_data compatibility import is retained solely for older Week pickles. Keep data and generated artifacts outside Git.

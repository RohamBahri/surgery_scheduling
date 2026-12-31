# Decision-aware operating-room scheduling

This repository implements the empirical study of decision-aware surgical
duration recommendations. Booked, accuracy-trained (AT), and decision-aware
(DA) policies share the same cases, features, response assumptions, and planner.
Perfect advice and Hindsight are nondeployable reference benchmarks.

## Code reading order

| File | Purpose |
|---|---|
| surgery/data.py | Cohort and historical features |
| surgery/instances.py | Weekly room-day eligibility and components |
| surgery/features.py | Structural features and scaling |
| experiments/prepare.py | Training and test context |
| surgery/costs.py | Cost weights |
| surgery/schedule.py | Assignment feasibility and objective |
| surgery/solver.py | Certified scheduling optimization |
| surgery/learning.py | Behavioral response, LAD, DC objective, pDCA and MM |
| experiments/cache.py | Reuse scheduling solutions |
| experiments/run.py | Training and evaluation |
| analysis/paper.py | Empirical tables and figures |

## Reproduce the study

Use Python 3.12 and a Gurobi license sufficient for the training QPs.
The UHN workbook and generated data/results are not tracked in Git.

```bash
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
python -m pytest -q
python -m experiments.prepare --workbook /path/to/UHNOperating_RoomScheduling2011-2013.xlsx
python -m experiments.run --dry-run
python -m experiments.run --cores 15
python -m analysis.paper
```

The fixed-roster planner uses 480-minute capacity, no turnover, and eligible
case-to-room assignments without requiring every observed surgeon-day to
remain occupied. Idle and overtime weights are 1 and 1.5. The chronological
split, features, and behavioral scenarios are defined in the source.
Response parameters are scenario assumptions, not estimates.
The selected settings are AT lambda=1 and DA lambda=0.1, mu=0.5.
The hyperparameters were chosen on the training weeks. Candidates were fitted on the first 80% of the weeks and compared on the last 20%.

The default context is artifacts/context/context.pkl and the experiment is
stored under artifacts/experiment. The runner supports resumption with the
same contract, separate train/evaluate stages and additional solver retry
budgets. Do not run concurrent writers against the same output. Reports are
written to artifacts/paper. No results are hard-coded.

## Reproduce the completed empirical results without retraining

For the existing completed results, extract the experiment archive into
a separate directory. Prepare the retained cohort from the same workbook
as above if it is not already available, then run:

```bash
python -m analysis.paper --archive --run /path/to/extracted/archive \
    --cohort artifacts/context/retained_cases.csv --out artifacts/paper
```

The archive reader checks partition identities, coverage, certification and
cost identities and never writes into the input directory. The original
experiment-producing source is available at
[commit 64d759f](https://github.com/RohamBahri/surgery_scheduling/tree/64d759f3edefd49d76fd23ef53a366fd032c7b29).
No old context pickle or scheduling cache is needed to report frozen results.

## Extended experiment with nonlinear accuracy benchmarks

Use the installation and context preparation above. Keep the original context
when resuming a current run. The separate grid command preserves the original
paper workflow. It crosses alpha in {0.3, 0.5, 0.8, 1} with h in
{15, 30, 45, 60, 75, 90}. At alpha=1 the adopted magnitude saturates at h
under the existing response rule. It does not decay beyond h.

Start a fresh grid for the selected penalties. Leave the earlier grid intact
and omit both `--archive` and `--reuse`.

```bash
python -m experiments.grid --out artifacts/grid_v2 --cores 15
```

Every scenario uses linear AT at lambda 1 and DA at lambda 0.1 and mu 0.5.
DA starts from a shared linear fit at its own lambda 0.1. This fit is used
only for initialization. A complete grid has 144 evaluations (24 scenarios
times 6 policies).
Repeat the run command after interruption. Completed policy evaluations
are skipped, unfinished evaluations reuse local fits and planner caches.
Add `--extra-retry-seconds 1800 3600` for unresolved evaluation solves.
Use one writer per output directory.

XGBoost predicts actual minus booked minutes on the same
features as linear AT. The final fifth of training weeks selects settings
by displayed MAE after the one-minute floor. Historical features and scaling
are rebuilt from the earlier weeks. XGBoost varies loss, depth and tree count.
The selected model is refit on
all training weeks and its frozen predictions are shared across scenarios.
XGBoost does not use response or scheduling outcomes for selection.
Report all scenarios, including those where XGBoost outperforms DA.
The test weeks are shared across scenarios and were used in prior analyses.

Under `artifacts/grid_v2/tables/` start with `accuracy_vs_da.csv`. Each row
compares one accuracy policy with DA at lambda 0.1 and mu 0.5.
Columns ending in `_minus_da` are positive when DA has lower error or cost.
Displayed MAE measures prediction accuracy. MAE measures error after review.
The remaining tables give all configurations, site and weekly breakdowns,
weekly paired cost savings and source paths. Follow `sources.csv` to each
partition's cases, blocks and components CSV files. The file
`artifacts/grid_v2/policies/AT_XGB/policy.json` contains validation
scores, selected settings and frozen corrections. Keep patient-level outputs
and contexts private.

### Unknown surgeon behavior

From the repository root, with the completed grid and its original context
available, run

```bash
python -m experiments.unknown --grid artifacts/grid_v2 --cores 15
```

The runner reads the source path from `grid.json`. For a nondefault context,
supply `--context PATH`. It fits DA_FULL once under full acceptance and
reuses the grid's frozen XGBoost scores, weekly references and planner cache.
Repeat the command to resume. The 112 new evaluations cover the 24 scenarios
and 20 surgeon-level draws. Known-behavior DA applies only to the scenarios.

See `unknown/tables/` inside the grid for `weekly.csv`, `summary.csv` and
`recommendations.csv`. Positive paired differences favor the first policy.
Standard errors use 26 weekly averages, with settings paired within week.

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
The representative settings are AT lambda=0.1 and DA lambda=1, mu=0.125;
the remaining configured settings support sensitivity analysis. Selection
is retrospective rather than independently validated.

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

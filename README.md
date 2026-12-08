# Decision-aware operating-room scheduling

Final retrospective UHN experiment. The active comparison is Booked, accuracy-trained
(AT), and decision-aware (DA), with Perfect advice and Hindsight as nondeployable
references. All policies use the same cohort, features and primary scheduling
model. The nominal and behavioral-misspecification results are retained.

## Review order

1. `surgery/data.py`: cohort construction and the historical feature encoder.
2. `surgery/instances.py`: weekly staffed room-days, eligibility and independent components.
3. `surgery/features.py`: six structural features and training-only scaling.
4. `experiments/prepare.py`: assemble train/test context.
5. `experiments/config.py` and `surgery/costs.py`: fixed experimental settings.
6. `surgery/schedule.py` and `surgery/solver.py`: scheduling objective, MILP,
   feasibility, primary optimality bounds, and analytic special cases.
7. `surgery/learning.py`: behavioral response, capped displays, DC objective,
   convex QP, proximal DCA, outer MM and the AT LAD fit.
8. `experiments/cache.py`, `experiments/run.py`, and `experiments/reduced.py`:
   workflow, saved policies, compatible cache, evaluation and resume contract.
9. `experiments/stress.py`, `analysis/report.py`, and `analysis/comparisons.py`:
   frozen-policy stress tests, reporting and paired weekly comparisons.
   `analysis/audit.py` is an optional workload-feasibility diagnostic, not a
   competing planner or part of the nominal experiment.

## Reproduce or resume

Use Python 3.12 and a Gurobi license sufficient for the training QPs.
Keep the workbook, context, generated results and caches outside Git.

```bash
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
python -m pytest -q

# Prepare only if the existing context is unavailable:
# python -m experiments.prepare --workbook /path/to/UHNOperating_RoomScheduling2011-2013.xlsx

python -m experiments.reduced --dry-run
python -m experiments.reduced --stage all --cores 15
python -m analysis.report
```

The same command resumes a partial run. Use `--stage train`, `evaluate`, or
`stress` for individual stages, `--extra-retry-seconds 3600` for additional
primary evaluation retries, and `--main-only` on the reporting command to
report nominal results before stress is complete. `--run` on reporting and
`--out` on the runner select the artifact root (default artifacts/paper_v3);
`--context` selects the prepared context. A clean output directory starts a
new run; an existing run must have a matching contract. Do not run two writers
against the same artifact tree.

## Frozen scientific design

- 78 earlier training weeks (24,484 cases), 26 later evaluation weeks (8,796
  cases), common 34-feature design, training-derived scaling.
- Fixed room-day capacity 480 minutes, turnover zero, historical observed days
  not required to remain occupied. Costs: idle 1, overtime 1.5.
- Ten (alpha, h) scenarios: (0.3,15), (0.5,20), (0.5,30), (0.5,60),
  (0.5,90), (0.8,20), (0.8,30), (0.8,45), (0.8,60), (0.8,90).
  These are assumptions, not estimated responses.
- AT: lambda = 0.1, 1, 5. DA: lambda = 0.1, 1 and mu = 0.125, 0.5;
  initialize from matched-lambda AT coefficients. The paper's representative
  configurations are AT lambda = 0.1 and DA lambda = 1, mu = 0.125.
- Primary-optimal scheduling only, with no secondary objective. 40 DA fits,
  3 shared AT fits, 100 nominal partitions and 171 stress partitions.
- The design was reduced after examining earlier outcomes, so this is a
  retrospective sensitivity study rather than independent validation selection.

## Preserving the completed experiment

The experiment-producing source is preserved in the history of `main` at
[commit `64d759f`](https://github.com/RohamBahri/surgery_scheduling/tree/64d759f3edefd49d76fd23ef53a366fd032c7b29).
Earlier exploratory methods remain in Git history, not in the active workflow. No artifacts are deleted.
The original experiment contract, if present, is checked before reuse; the
final study uses `experiment_contract_reduced.json`. Old policy IDs
(`DA-0`, `T0`), the historical contract field for the unused secondary
budget, primary cache signatures and existing CSV diagnostic columns are
retained solely for compatibility. `surgery/weekly_data.py` supports loading
older pickled Week objects. The old `python -m experiments.run` command is an
alias of the final runner, and `analysis.report --reduced` remains accepted.

Existing complete policies and evaluation partitions are reused; the report
checks coverage and component certification. The report is stored under
`publication_reduced` (or `publication_reduced_main`), independently of old
full-grid reports. The cleanup does not change the retained objective, model
constraints, learning algorithm, feature construction, response or solver
parameters. The regression tests cover the final mathematical and workflow
paths, including historical contract and cache compatibility.

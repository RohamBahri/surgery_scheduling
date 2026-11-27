# UHN surgery planning: revised retrospective experiment

One dataset, three learned policies (Accuracy-trained, Response-aware, Decision-aware), and three references (Booked, Perfect advice, Hindsight). The fixed roster, eligibility reconstruction, hash tie rule and common structural features are unchanged.

## Run

Use Python and the dependencies in requirements-lock.txt, with a working full Gurobi license for the real study. Keep the workbook and all generated artifacts outside version control.

```bash
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
python -m pytest -q
python -m pilot.prepare_data --workbook /path/to/UHNOperating_RoomScheduling2011-2013.xlsx
python -m pilot.experiment --stage cv --cores 15
python -m pilot.experiment --stage train --cores 15
python -m pilot.experiment --stage evaluate --cores 15
python -m pilot.experiment --stage stress --cores 15
python -m analysis.report
```

Use `--stage all` to combine the four experiment stages. `--help` lists the settings. Keep the same settings and output directory when resuming. The default directory is `artifacts/paper_v2`; old contexts and checkpoints are incompatible. Time a development run in a separate directory with a small candidate grid before committing to the full search. The final test outcomes must not select settings.

## Scientific specification

- Chronological 75/25 by complete calendar weeks (78/26); five contiguous training-only CV folds. Each training fold fits statistical features offline, excluding the case's own date; validation and test features use the fitting sample only. The structural scaler is fitted on the fitting sample.
- All methods use the same feature definitions (28 case plus 6 structural features in the full cohort; fold dimensions may differ when a service is absent).
- Accuracy-trained: one regularized LAD LP per context and candidate, uncapped displayed correction except positivity; final coefficients are shared across all scenarios and initialize both other methods. The LP fits raw booking errors; the validation score uses the actual positive displayed duration.
- Response-aware: ordinary post-review MAE plus coefficient and displayed-accuracy penalties.
- Decision-aware: the normalized VF core (planned overtime plus total post-review underestimation) plus the same types of penalties; direct MM/pDCA with normalized planner-gap certificates.
- No fixed empirical accuracy budget. Tune lambda and mu using method-specific held-out criteria, with one behavioral scenario (0.8,60). Screening uses two folds for DA, then five for finalists; CV uses reduced MM budgets. Initial grids are in the CLI.
- Response-aware, Decision-aware and Perfect advice cap displayed corrections at the credibility radius, with case-specific lower bound ensuring positive durations. Every learned policy faces the same three-regime actual response, rho=1. AT is never re-clipped to credibility, including in stress tests.
- Costs: overtime 1.5, idle 1; core training losses averaged by calendar week.
- Ten nominal scenarios, shared Booked and Hindsight references, frozen-display adoption and credibility tests. No extra benchmarks or planner sensitivity experiments.

## Outputs

The experiment writes candidate scores, selected hyperparameters, policy coefficients, MM trajectories, and complete case/block/component results. Planner checkpoints are content-based and shared across stages. Evaluation retries uncertified components and stops rather than silently discarding weeks. The reporting command writes weekly, hospital and overall summaries, booking-error threshold tables, paired differences, stability diagnostics and figures. Optional `--bootstrap` computes conditional paired weekly and moving-block intervals from saved observations only.

The cohort and evaluation are retrospective. Historical results have been examined during development; the later weeks are not an untouched prospective sample.


## Resume an incomplete evaluation

Keep the original run directory, context, and options. For a component still uncertified after the original 900-second retry, use an extra time limit without changing the experiment contract:

```bash
python -m pilot.experiment --stage evaluate --extra-retry-seconds 3600
python -m pilot.experiment --stage stress --extra-retry-seconds 3600
python -m analysis.report
```

Already certified plans at the original limits are reused; only unresolved components reach the extra limit. For a complete main evaluation with unfinished stress tests, use `python -m analysis.report --main-only`, which writes to `publication_main`. Main coverage is always checked. No change to the planning objective, tie rule, or training settings is made.

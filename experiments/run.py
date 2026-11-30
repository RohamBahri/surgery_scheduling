"""Train and evaluate the three recommendation policies on the UHN cohort."""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import cache as plan_cache
from experiments.config import DEFAULT_CONTEXT, configure_model
from surgery.learning import (lad_start, DCObjective, ResponseDC, accuracy_display,
                              perfect_display, response, pdca, mm_vf)
from surgery.costs import C_OVER, C_UNDER, KAPPA
from surgery.features import structural_features, standardize_features
from surgery.schedule import CAPACITY, evaluate, loads

METHODS = ("BOOKED", "ACCURACY_TRAINED", "RESPONSE_AWARE", "DECISION_AWARE",
           "PERFECT_ADVICE", "HINDSIGHT")
METHOD_NAMES = dict(zip(METHODS, ("Booked", "Accuracy-trained", "Response-aware",
                                 "Decision-aware", "Perfect advice", "Hindsight")))
LEARNED = METHODS[1:4]
DEFAULT_SCENARIOS = [(0.3, 15), (0.5, 20), (0.5, 30), (0.5, 60), (0.5, 90),
                     (0.8, 20), (0.8, 30), (0.8, 45), (0.8, 60), (0.8, 90)]
TUNING_SCENARIO = (.8, 60.)
save = plan_cache.save


def scenario_id(alpha, h):
    return f"a{alpha:g}_h{h:g}"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["all", "cv", "train", "evaluate", "stress"], default="all")
    p.add_argument("--context", type=Path, default=DEFAULT_CONTEXT)
    p.add_argument("--out", type=Path, default=Path("artifacts/paper_v2"))
    p.add_argument("--cores", type=int, default=15)
    p.add_argument("--plan-seconds", type=float, default=300)
    p.add_argument("--retry-seconds", type=float, default=900)
    p.add_argument("--extra-retry-seconds", nargs="+", type=float, default=[],
                   help="Additional increasing time limits for unresolved evaluation components only")
    p.add_argument("--case-steps", type=int, default=200)
    p.add_argument("--vf-outers", type=int, default=30)
    p.add_argument("--vf-pdca-steps", type=int, default=50)
    p.add_argument("--cv-outers", type=int, default=6)
    p.add_argument("--cv-pdca-steps", type=int, default=20)
    p.add_argument("--radius", type=float, default=100.)
    p.add_argument("--lambdas", nargs="+", type=float, default=[0., .1, .3, 1., 3., 10.])
    p.add_argument("--mus", nargs="+", type=float, default=[0., .125, .5, 2., 8.])
    p.add_argument("--scenarios", nargs="+", help="Optional alpha:h pairs for a development run")
    a = p.parse_args(argv)
    a.scenarios = (DEFAULT_SCENARIOS if a.scenarios is None else
                   [tuple(map(float, s.split(":"))) for s in a.scenarios])
    if (any(len(s) != 2 or not 0 < s[0] < 1 or s[1] <= 0 for s in a.scenarios)
            or len(set(a.scenarios)) != len(a.scenarios)
            or any(v < 0 or not np.isfinite(v) for v in a.lambdas + a.mus)
            or min(a.cores, a.case_steps, a.vf_outers, a.vf_pdca_steps,
                   a.cv_outers, a.cv_pdca_steps, a.radius, a.plan_seconds) <= 0
            or a.retry_seconds < a.plan_seconds):
        p.error("Invalid experimental configuration")
    if a.extra_retry_seconds and (a.stage not in ("evaluate", "stress") or
            any(not np.isfinite(v) for v in a.extra_retry_seconds) or
            any(y <= x for x, y in zip([a.retry_seconds] + a.extra_retry_seconds,
                                       a.extra_retry_seconds))):
        p.error("Extra retries must be increasing, above --retry-seconds, for evaluate or stress")
    return a


def prepare_output(args):
    spec = {k: v for k, v in vars(args).items() if k not in ("stage", "context", "out", "extra_retry_seconds")}
    spec["scenarios"] = [list(s) for s in args.scenarios]
    spec.update(schema="paper_v2", context_sha256=plan_cache.sha(args.context.read_bytes()),
                costs=[C_UNDER, C_OVER], tuning_scenario=list(TUNING_SCENARIO),
                rho=1, normalization="week", minimum_display=1)
    path = args.out / "experiment_contract.json"
    if path.exists():
        old = json.loads(path.read_text())
        protocol = old.pop("evaluation_planner", None)
        tuning = old.pop("tuning_planner", None)
        if old != spec:
            raise ValueError("Experiment settings changed; use a new output directory")
        if protocol is None:
            if args.stage not in ("evaluate", "stress"):
                raise ValueError("Existing hash-era run: resume evaluate/stress, or use a fresh directory")
            required = [args.out/"selected_hyperparameters.json", args.out/"accuracy"/"policy.json"]
            required += [policy_root(args, scenario, method)/"policy.json"
                         for scenario in args.scenarios for method in LEARNED[1:]]
            if not all(p.is_file() for p in required):
                raise ValueError("Migration requires completed tuning and all final policies")
            archive = args.out/"archive_hash_evaluation"
            archive.mkdir(exist_ok=True)
            save(archive/"experiment_contract.json", old)
            for name in ("component_results.csv", "block_results.csv.gz", "case_results.csv.gz",
                         "stress_component_results.csv", "main_results.csv", "weekly_results.csv",
                         "hospital_results.csv", "scenario_contrasts.csv", "stress_weekly.csv",
                         "stress_summary.csv", "publication", "publication_main"):
                source = args.out/name
                if source.exists():
                    source.rename(archive/name)
            tuning = "hash"
            print("Archived old evaluation; reusing frozen policies and selected hyperparameters", flush=True)
        elif protocol != "primary_only" or tuning not in ("hash", "primary_only"):
            raise ValueError("Unknown evaluation/tuning protocol")
        if tuning == "hash" and args.stage not in ("evaluate", "stress"):
            raise ValueError("Migrated run has frozen hash-era tuning; use a fresh directory to retune")
    else:
        tuning = "primary_only"
    spec.update(evaluation_planner="primary_only", tuning_planner=tuning)
    save(path, spec)


def feature_matrices(ctx):
    """Fit structural scaling on training cases, then reuse it for evaluation."""
    train_raw = structural_features(ctx["train"], ctx["fit"]["booked"], ctx["H"])
    held_raw = structural_features(ctx["eval"], ctx["held"]["booked"], ctx["H_eval"])
    train, scaler = standardize_features(train_raw)
    held, _ = standardize_features(held_raw, scaler)
    return (np.column_stack([ctx["fit"]["X"], train]),
            np.column_stack([ctx["held"]["X"], held]))


def week_count(items):
    return len({str(c.monday) for _, c, _ in items})


def fit_accuracy(ctx, X, lam, args, root):
    path = root / "policy.json"
    if path.exists():
        return np.asarray(json.loads(path.read_text())["weights"], float)
    data = ctx["fit"]
    w, status = lad_start(X, data["actual"]-data["booked"], lam,
                                   week_count(ctx["train"]), args.radius)
    if w is None:
        raise RuntimeError(f"LAD failed: {status}")
    save(path, dict(weights=w.tolist(), lam=lam, status=status,
                    features=X.shape[1]))
    return w


def fit_policy(ctx, X, method, scenario, lam, mu, start, args, root, cv=False,
               training_hindsight=None):
    path = root / "policy.json"
    if path.exists():
        return np.asarray(json.loads(path.read_text())["weights"], float)
    data = ctx["fit"]
    b, actual = data["booked"], data["actual"]
    mapping = ResponseDC(b, *scenario)
    if method == "RESPONSE_AWARE":
        objective = DCObjective(b, X, np.zeros_like(b), mapping, mode="POST",
                                actual=actual, weeks=week_count(ctx["train"]),
                                lam=lam, accuracy_mu=mu)
        result = pdca(objective, start, radius=args.radius, outer=args.case_steps)
        w = np.asarray(result["weights"], float)
        save(root / "training.json", result)
    elif method == "DECISION_AWARE":
        cache = plan_cache.PlannerCache(args.out, args.cores, args.plan_seconds)
        def oracle(items, durations, k):
            return cache.solve(items, durations, f"{root.name}_mm{k}")
        result = mm_vf(ctx["train"], b, X, mapping, actual, start=start, root=root,
                       lam=lam, accuracy_mu=mu, radius=args.radius,
                       iterations=args.cv_outers if cv else args.vf_outers,
                       pdca_steps=args.cv_pdca_steps if cv else args.vf_pdca_steps,
                       solve_plans=oracle)
        w = np.asarray(result["theta"], float)
        if not cv:
            reviewed = mapping.reviewed(X @ w)
            plans = oracle(ctx["train"], reviewed, "final")
            error = actual - reviewed
            shown_error = actual - b - mapping.display(X @ w)
            planned = sum(evaluate(c, plans[key]["assignment"], reviewed[rows])["overtime"]
                          for key, c, rows in ctx["train"])
            realized = sum(evaluate(c, plans[key]["assignment"], c.actual)["overtime"]
                           for key, c, _ in ctx["train"])
            gap = sum(max(0., plans[key]["cost"] - plans[key]["bound"])
                      for key, _, _ in ctx["train"])
            weeks = week_count(ctx["train"])
            under = float(np.maximum(error, 0).sum())
            final = dict(weights=w.tolist(), planned_overtime=planned,
                         realized_overtime=realized, underestimation=under,
                         overestimation=float(np.maximum(-error, 0).sum()),
                         displayed_mae=float(np.abs(shown_error).mean()),
                         post_review_mae=float(np.abs(error).mean()),
                         lambda_penalty=float(lam*np.abs(w[1:]).sum()),
                         mu_penalty=float(mu*np.abs(shown_error).sum()/weeks),
                         certified_planner_gap=gap/(KAPPA*weeks),
                         surrogate_upper_per_week=(planned+under)/weeks)
            final["penalized_objective_upper"] = (final["surrogate_upper_per_week"]
                + final["lambda_penalty"] + final["mu_penalty"])
            result["final"] = final
            if training_hindsight is not None:
                for row in result["history"] + [final]:
                    row["realized_regret"] = row["realized_overtime"] - training_hindsight
                    row["regret_bound"] = (row["planned_overtime"]
                                           + row["underestimation"] - training_hindsight)
            save(root / "training.json", result)
    else:
        raise ValueError(method)
    save(path, dict(weights=w.tolist(), lam=lam, mu=mu, status=result["status"],
                    features=X.shape[1]))
    return w


def solve_with_retry(cache, items, durations, tag, args):
    plans = cache.solve(items, durations, tag)
    limits = ([args.retry_seconds] if args.retry_seconds > args.plan_seconds else [])
    limits += getattr(args, "extra_retry_seconds", [])
    for seconds in limits:
        unresolved = [(key, c, rows) for key, c, rows in items if not plans[key]["complete"]]
        if not unresolved:
            break
        retry = plan_cache.PlannerCache(args.out, args.cores, seconds)
        plans.update(retry.solve(unresolved, durations, f"{tag}_retry_{seconds:g}s"))
    failed = [key for key, _, _ in items if not plans[key]["complete"]]
    if failed:
        details = {key: {field: plans[key].get(field) for field in
                   ("status", "primary_status", "primary_configuration", "cost", "bound")}
                   for key in failed[:3]}
        raise RuntimeError(f"{tag}: {len(failed)} uncertified components; first={details}")
    return plans


def accuracy_weights(args):
    return np.asarray(json.loads((args.out/"accuracy"/"policy.json").read_text())["weights"])


def policy_root(args, scenario, method):
    return args.out / "scenarios" / scenario_id(*scenario) / method


def train_all(ctx, X, args, selected):
    at = fit_accuracy(ctx, X, selected["ACCURACY_TRAINED"]["lam"], args, args.out/"accuracy")
    cache = plan_cache.PlannerCache(args.out, args.cores, args.plan_seconds)
    actual = ctx["fit"]["actual"]
    plans = solve_with_retry(cache, ctx["train"], actual, "training_hindsight", args)
    hindsight = sum(evaluate(c, plans[key]["assignment"], c.actual)["overtime"]
                    for key, c, _ in ctx["train"])
    for scenario in args.scenarios:
        for method in LEARNED[1:]:
            hp = selected[method]
            fit_policy(ctx, X, method, scenario, hp["lam"], hp["mu"], at, args,
                       policy_root(args, scenario, method), training_hindsight=hindsight)


def frozen_displays(ctx, X, args, scenario):
    b, actual = ctx["held"]["booked"], ctx["held"]["actual"]
    nominal = ResponseDC(b, *scenario)
    scores = {"ACCURACY_TRAINED": X @ accuracy_weights(args)}
    for method in LEARNED[1:]:
        w = np.asarray(json.loads((policy_root(args, scenario, method)/
                                    "policy.json").read_text())["weights"])
        scores[method] = X @ w
    displays = {method: nominal.display(scores[method]) for method in LEARNED[1:]}
    displays["ACCURACY_TRAINED"] = accuracy_display(b, scores["ACCURACY_TRAINED"])
    scores["PERFECT_ADVICE"] = (actual-b)/scenario[0]
    displays["PERFECT_ADVICE"] = perfect_display(b, actual, *scenario)
    scores["BOOKED"] = displays["BOOKED"] = np.zeros_like(b)
    scores["HINDSIGHT"] = displays["HINDSIGHT"] = actual-b
    return scores, displays


def evaluation_rows(ctx, args, scenario, scores, displays, actual_response, cache,
                    label="nominal", detailed=True):
    alpha, h = actual_response
    b, actual = ctx["held"]["booked"], ctx["held"]["actual"]
    sid = scenario_id(*scenario)
    items = ctx["eval"]
    durations = {m: b+response(d, alpha, h) for m, d in displays.items()}
    durations["HINDSIGHT"] = actual
    plans = {m: solve_with_retry(cache, items, d, f"{sid}_{label}_{m}", args)
             for m, d in durations.items()}
    components, blocks, cases = [], [], []
    frame = ctx.get("evaluation_frame")
    procedures = frame.procedure.astype(str).to_numpy() if frame is not None else None
    for key, c, rows in items:
        booked_z = np.asarray(plans["BOOKED"][key]["assignment"])
        hindsight = evaluate(c, plans["HINDSIGHT"][key]["assignment"], c.actual)["overtime"]
        for m, d in durations.items():
            plan = plans[m][key]
            z = np.asarray(plan["assignment"], int)
            p = d[rows]
            shown = b[rows] + displays[m][rows]
            raw = scores[m][rows]
            error = c.actual-p
            block_error = np.bincount(z, weights=error, minlength=c.k)
            abs_error = np.abs(error)
            block_abs = np.bincount(z, weights=abs_error, minlength=c.k)
            planned = evaluate(c, z, p)
            realized = evaluate(c, z, c.actual)
            planned_load = loads(c, z, p)
            real_load = loads(c, z, c.actual)
            under = float(np.maximum(error, 0.).sum())
            over = float(np.maximum(-error, 0.).sum())
            positive_blocks = float(np.maximum(block_error, 0.).sum())
            cancellation = under-positive_blocks
            slack = planned["overtime"]+positive_blocks-realized["overtime"]
            bound = planned["cost"]+C_OVER*under+C_UNDER*over
            if not np.isclose(bound-realized["cost"], KAPPA*(cancellation+slack), atol=1e-6):
                raise AssertionError("Surrogate decomposition mismatch")
            common = dict(scenario=sid, alpha=scenario[0], h=scenario[1], stress=label,
                          actual_alpha=alpha, actual_h=h, method=m,
                          component=key, group=c.group, week=str(c.monday))
            size = np.abs(displays[m][rows])
            adopted = np.abs(p-b[rows])
            regime = np.where(size <= 1e-8, "no_advice",
                      np.where(size <= h+1e-8, "acceptance",
                      np.where(adopted <= 1e-8, "discard", "decay")))
            if m == "HINDSIGHT":
                regime[:] = "reference"
            components.append(dict(**common, cases=c.n, blocks=c.k,
                surgeons=len(c.surgeon_ids), capacity=c.k*CAPACITY,
                booked_minutes=float(c.booked.sum()), reviewed_minutes=float(p.sum()),
                realized_minutes=float(c.actual.sum()), cost=realized["cost"],
                overtime=realized["overtime"], idle=realized["idle"],
                planned_cost=planned["cost"], planned_overtime=planned["overtime"],
                planned_idle=planned["idle"], mae=float(abs_error.sum()),
                displayed_mae=float(np.abs(c.actual-shown).sum()),
                bias=float((p-c.actual).sum()), displayed_bias=float((shown-c.actual).sum()),
                underestimation=under, overestimation=over,
                abs_block_error=float(np.abs(block_error).sum()),
                cancellation=cancellation, slack_absorption=slack, loss_bound=bound,
                loss_bound_lower=plan["bound"]+C_OVER*under+C_UNDER*over,
                overtime_regret=realized["overtime"]-hindsight,
                regret_bound=planned["overtime"]+under-hindsight,
                moved_cases=int((z != booked_z).sum()),
                shortened=int((p < c.booked-1e-8).sum()),
                displayed_correction=float(displays[m][rows].sum()),
                implemented_correction=float((p-c.booked).sum()),
                accepted_cases=int((regime=="acceptance").sum()),
                decay_cases=int((regime=="decay").sum()),
                discarded_cases=int((regime=="discard").sum()),
                complete=plan["complete"], solver_bound=plan["bound"], status=plan["status"],
                solver_seconds=plan.get("seconds")))
            if not detailed:
                continue
            booked_load = loads(c, z, c.booked)
            for k, (day, room) in enumerate(c.slots):
                blocks.append(dict(**common, block=k, weekday=day, room=room,
                    capacity=CAPACITY, cases=int((z==k).sum()), booked_load=booked_load[k],
                    planned_load=planned_load[k], realized_load=real_load[k],
                    error=block_error[k], absolute_case_error=block_abs[k],
                    planned_overtime=max(0., planned_load[k]-CAPACITY),
                    planned_idle=max(0., CAPACITY-planned_load[k]),
                    realized_overtime=max(0., real_load[k]-CAPACITY),
                    realized_idle=max(0., CAPACITY-real_load[k])))
            for i, pos in enumerate(rows):
                lo = max(-scenario[1], 1.-b[pos])
                bounded = m in ("RESPONSE_AWARE", "DECISION_AWARE", "PERFECT_ADVICE")
                cases.append(dict(**common, case_id=int(c.case_ids[i]),
                    surgeon=c.surgeon_ids[int(c.surgeon[i])],
                    procedure=procedures[pos] if procedures is not None else "",
                    booked=b[pos], actual=c.actual[i], raw_correction=raw[i],
                    displayed_correction=displays[m][pos], displayed=shown[i],
                    implemented_correction=p[i]-b[pos], reviewed=p[i],
                    displayed_error=c.actual[i]-shown[i], post_review_error=error[i],
                    lower_bound=lo if bounded else 1.-b[pos] if m=="ACCURACY_TRAINED" else None,
                    upper_bound=scenario[1] if bounded else None,
                    at_lower_bound=bool(bounded and abs(displays[m][pos]-lo)<1e-8),
                    at_upper_bound=bool(bounded and abs(displays[m][pos]-scenario[1])<1e-8),
                    positive_floor=bool(abs(shown[i]-1.)<1e-8), regime=regime[i],
                    effective_adoption=float((p[i]-b[pos])/displays[m][pos])
                        if size[i]>1e-8 and m!="HINDSIGHT" else None,
                    block=int(z[i]), booked_block=int(booked_z[i]),
                    original_block=int(c.original[i]), moved=bool(z[i]!=booked_z[i])))
    return components, blocks, cases


def write_rows(path, rows, append=False):
    if rows:
        pd.DataFrame(rows).to_csv(path, index=False, mode="a" if append else "w",
                                  header=not append)


def evaluate_all(ctx, X, args):
    cache = plan_cache.PlannerCache(args.out, args.cores, args.plan_seconds)
    for j, scenario in enumerate(args.scenarios):
        scores, displays = frozen_displays(ctx, X, args, scenario)
        rows = evaluation_rows(ctx, args, scenario, scores, displays, scenario, cache)
        for file, records in zip(("component_results.csv", "block_results.csv.gz",
                                  "case_results.csv.gz"), rows):
            write_rows(args.out/file, records, append=j>0)


def main(argv=None):
    args = parse_args(argv)
    configure_model()
    prepare_output(args)
    with args.context.open("rb") as stream:
        ctx = pickle.load(stream)
    if ctx["metadata"].get("schema") != "paper_v2":
        raise ValueError("Prepare a fresh paper_v2 context")
    X, held = feature_matrices(ctx)
    if args.stage in ("all", "cv"):
        from experiments.tune import tune
        tune(ctx, args)
    if args.stage in ("all", "train"):
        selected = json.loads((args.out/"selected_hyperparameters.json").read_text())
        train_all(ctx, X, args, selected)
    if args.stage in ("all", "evaluate"):
        evaluate_all(ctx, held, args)
    if args.stage in ("all", "stress"):
        from experiments.stress import stress
        stress(ctx, held, args)


if __name__ == "__main__":
    main()

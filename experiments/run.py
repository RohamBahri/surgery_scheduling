"""Training and evaluation for the final retrospective study."""
from __future__ import annotations

import argparse
import json
import pickle
from contextlib import nullcontext
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import cache as plan_cache
from experiments.config import DEFAULT_CONTEXT, configure_model
from surgery.learning import lad_start, ResponseDC, accuracy_display, perfect_display, response, mm_vf
from surgery.costs import C_OVER, C_UNDER, KAPPA
from surgery.features import structural_features, standardize_features
from surgery.schedule import CAPACITY, evaluate, loads
from surgery.solver import invariant

# DA-0 is the frozen on-disk identifier for the paper's DA method.
METHODS = ("BOOKED", "ACCURACY_TRAINED", "DA-0", "PERFECT_ADVICE", "HINDSIGHT")
METHOD_NAMES = dict(zip(METHODS, ("Booked", "Accuracy-trained", "Decision-aware", "Perfect advice", "Hindsight")))
DEFAULT_SCENARIOS = [(0.3, 15), (0.5, 20), (0.5, 30), (0.5, 60), (0.5, 90),
                     (0.8, 20), (0.8, 30), (0.8, 45), (0.8, 60), (0.8, 90)]
save = plan_cache.save


def scenario_id(alpha, h):
    return f"a{alpha:g}_h{h:g}"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["all", "train", "evaluate", "stress"], default="all")
    p.add_argument("--context", type=Path, default=DEFAULT_CONTEXT)
    p.add_argument("--out", type=Path, default=Path("artifacts/paper_v3"))
    p.add_argument("--cores", type=int, default=15)
    p.add_argument("--plan-seconds", type=float, default=300)
    p.add_argument("--retry-seconds", type=float, default=900)
    p.add_argument("--extra-retry-seconds", nargs="+", type=float, default=[])
    p.add_argument("--vf-outers", type=int, default=30)
    p.add_argument("--vf-pdca-steps", type=int, default=50)
    p.add_argument("--radius", type=float, default=100.)
    p.add_argument("--at-lambdas", nargs="+", type=float, default=[.1,1.,5.])
    p.add_argument("--da-lambdas", nargs="+", type=float, default=[.1,1.])
    p.add_argument("--mus", nargs="+", type=float, default=[.125,.5])
    p.add_argument("--ties", nargs="+", choices=["T0"], default=["T0"])
    # Historical contract field only. No secondary optimization is executed.
    p.add_argument("--secondary-seconds", type=float, default=5., help=argparse.SUPPRESS)
    p.add_argument("--scenarios", nargs="+", help="Optional alpha:h pairs for development")
    a = p.parse_args(argv)
    a.scenarios = DEFAULT_SCENARIOS if a.scenarios is None else [tuple(map(float,s.split(":"))) for s in a.scenarios]
    if (any(len(s)!=2 or not 0<s[0]<1 or not np.isfinite(s[1]) or s[1]<=0 for s in a.scenarios)
            or len(set(a.scenarios))!=len(a.scenarios)
            or any(not np.isfinite(v) or v<0 for v in a.at_lambdas+a.da_lambdas+a.mus)
            or any(len(set(v))!=len(v) for v in (a.at_lambdas,a.da_lambdas,a.mus,a.ties))
            or min(a.cores,a.vf_outers,a.vf_pdca_steps,a.radius,a.plan_seconds,a.secondary_seconds)<=0
            or not all(np.isfinite(v) for v in (a.radius,a.plan_seconds,a.retry_seconds,a.secondary_seconds))
            or a.retry_seconds<a.plan_seconds):
        p.error("Invalid experimental configuration")
    if (a.extra_retry_seconds and (any(not np.isfinite(v) for v in a.extra_retry_seconds)
            or any(y<=x for x,y in zip([a.retry_seconds]+a.extra_retry_seconds,a.extra_retry_seconds)))):
        p.error("Extra retry limits must increase above --retry-seconds")
    return a


def build_contract(args):
    spec = {k:v for k,v in vars(args).items() if k not in ("stage","context","out","extra_retry_seconds","cores","executor")}
    spec["scenarios"] = [list(s) for s in args.scenarios]
    spec.update(schema="paper_v3", context_sha256=plan_cache.sha(args.context.read_bytes()),
                costs=[C_UNDER,C_OVER], rho=1, normalization="week", minimum_display=1,
                initialization="AT with same lambda", validation="none")
    return spec


def prepare_output(args, contract_name="experiment_contract.json"):
    spec = build_contract(args)
    path = args.out/contract_name
    if path.exists() and json.loads(path.read_text()) != spec:
        raise ValueError("Experiment settings changed; use a new output directory")
    save(path,spec)


def policy_id(method, lam=None, mu=None):
    if method == "ACCURACY_TRAINED":
        return f"AT_l{lam:g}"
    if method == "DA-0":
        return f"{method}_l{lam:g}_m{mu:g}"
    return method


def configurations(args):
    yield "BOOKED", None, None
    for lam in args.at_lambdas:
        yield "ACCURACY_TRAINED", lam, None
    for lam in args.da_lambdas:
        for mu in args.mus:
            yield "DA-0", lam, mu
    yield "PERFECT_ADVICE", None, None
    yield "HINDSIGHT", None, None


def planner(args, tie="T0", seconds=None):
    if tie != "T0":
        raise ValueError("The final study uses the primary planner only")
    return plan_cache.PlannerCache(args.out,args.cores,
        args.plan_seconds if seconds is None else seconds,
        getattr(args,"executor",None))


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


def policy_root(args, scenario, method, lam, mu=None, tie="T0"):
    pid = policy_id(method,lam,mu)
    if method == "ACCURACY_TRAINED":
        return args.out/"policies"/pid
    return args.out/"policies"/scenario_id(*scenario)/tie/pid


def fit_policy(ctx, X, method, scenario, lam, mu, start, args, root, cache, hindsight):
    path = root/"policy.json"
    if path.exists():
        return np.asarray(json.loads(path.read_text())["weights"],float)
    data = ctx["fit"]
    b, actual = data["booked"], data["actual"]
    mapping = ResponseDC(b,*scenario)
    if method != "DA-0":
        raise ValueError("Only decision-aware training is supported")
    active_items = ctx["train"]
    def oracle(items,durations,k):
        return cache.solve(items,durations,f"{root.parent.name}/{root.name}_mm{k}")
    result = mm_vf(ctx["train"],b,X,mapping,actual,start=start,root=root,lam=lam,
                   accuracy_mu=mu,radius=args.radius,iterations=args.vf_outers,
                   pdca_steps=args.vf_pdca_steps,solve_plans=oracle)
    w = np.asarray(result["theta"],float)
    reviewed = mapping.reviewed(X @ w)
    displayed = mapping.display(X @ w)
    plans = oracle(active_items,reviewed,"final") if active_items else {}
    error = actual-reviewed
    active = np.zeros(len(b),bool)
    planned = realized = full_planned = full_realized = gap = 0.
    certified = 0
    for key,c,rows in ctx["train"]:
        plan = plans.get(key)
        z = plan["assignment"] if plan is not None else c.original
        p = evaluate(c,z,reviewed[rows])["overtime"]
        a = evaluate(c,z,c.actual)["overtime"]
        full_planned += p
        full_realized += a
        if plan is not None:
            active[rows] = True
            planned += p
            realized += a
            gap += max(0.,plan["cost"]-plan["bound"])
            certified += int(plan["complete"])
    weeks = week_count(ctx["train"])
    active_oracle = sum(hindsight[key] for key,_,_ in active_items)
    under = float(np.maximum(error[active],0).sum())
    final = dict(weights=w.tolist(), planned_overtime=planned, realized_overtime=realized,
        all_planned_overtime=full_planned, all_realized_overtime=full_realized,
        underestimation=under, all_underestimation=float(np.maximum(error,0).sum()),
        overestimation=float(np.maximum(-error,0).sum()),
        displayed_mae=float(np.abs(actual-b-displayed).mean()),
        post_review_mae=float(np.abs(error).mean()),
        displayed_disturbance=float(np.abs(displayed).mean()),
        implemented_disturbance=float(np.abs(reviewed-b).mean()),
        lambda_penalty=float(lam*np.abs(w[1:]).sum()),
        mu_penalty=float(mu*np.abs(actual-b-displayed).sum()/weeks),
        certified_planner_gap=gap/(KAPPA*weeks),
        surrogate_upper_per_week=(planned+under)/weeks,
        active_cases=int(active.sum()), active_components=len(active_items),
        certified_components=certified)
    final["penalized_objective_upper"] = final["surrogate_upper_per_week"]+final["lambda_penalty"]+final["mu_penalty"]
    for row in result["history"]+[final]:
        row["realized_regret"] = row["realized_overtime"]-active_oracle
        row["regret_bound"] = row["planned_overtime"]+row["underestimation"]-active_oracle
    result["final"] = final
    save(root/"training.json",result)
    save(path,dict(weights=w.tolist(),lam=lam,mu=mu,method=method,
                   tie=cache.tie,status=result["status"],features=X.shape[1]))
    return w


def solve_with_retry(cache, items, durations, tag, args):
    plans = cache.solve(items, durations, tag)
    limits = ([args.retry_seconds] if args.retry_seconds > args.plan_seconds else [])
    limits += getattr(args, "extra_retry_seconds", [])
    for seconds in limits:
        unresolved = [(key, c, rows) for key, c, rows in items if not plans[key]["complete"]]
        if not unresolved:
            break
        retry = planner(args, getattr(cache,"tie","T0"), seconds)
        plans.update(retry.solve(unresolved, durations, f"{tag}_retry_{seconds:g}s"))
    failed = [key for key, _, _ in items if not plans[key]["complete"]]
    if failed:
        details = {key: {field: plans[key].get(field) for field in
                   ("status", "primary_status", "primary_configuration", "cost", "bound")}
                   for key in failed[:3]}
        raise RuntimeError(f"{tag}: {len(failed)} uncertified components; first={details}")
    return plans


def train_all(ctx,X,args):
    # AT is independent of surgeon response and scheduling. Initialize DA
    # with the LAD coefficients at the same lambda.
    at = {lam:fit_accuracy(ctx,X,lam,args,policy_root(args,None,"ACCURACY_TRAINED",lam))
          for lam in sorted(set(args.at_lambdas+args.da_lambdas))}
    base = planner(args)
    actual = ctx["fit"]["actual"]
    plans = solve_with_retry(base,ctx["train"],actual,"training_hindsight",args)
    hindsight = {key:evaluate(c,plans[key]["assignment"],c.actual)["overtime"]
                 for key,c,_ in ctx["train"]}
    for scenario in args.scenarios:
        for tie in args.ties:
            cache = planner(args,tie)
            for method,lam,mu in configurations(args):
                if method == "DA-0":
                    root = policy_root(args,scenario,method,lam,mu,tie)
                    print(f"Training {scenario_id(*scenario)}/{tie}/{root.name}",flush=True)
                    fit_policy(ctx,X,method,scenario,lam,mu,at[lam],args,root,cache,hindsight)


def frozen_display(ctx,X,args,scenario,method,lam,mu,tie):
    b,actual = ctx["held"]["booked"],ctx["held"]["actual"]
    if method=="BOOKED":
        raw = shown = np.zeros_like(b)
    elif method=="HINDSIGHT":
        raw = shown = actual-b
    elif method=="PERFECT_ADVICE":
        raw = (actual-b)/scenario[0]
        shown = perfect_display(b,actual,*scenario)
    else:
        path = policy_root(args,scenario,method,lam,mu,tie)/"policy.json"
        raw = X @ np.asarray(json.loads(path.read_text())["weights"],float)
        shown = (accuracy_display(b,raw) if method=="ACCURACY_TRAINED"
                 else ResponseDC(b,*scenario).display(raw))
    return raw,shown


def evaluation_rows(ctx, args, scenario, scores, displays, actual_response, cache,
                    label="nominal", detailed=True, reference_plans=None, metadata=None):
    alpha, h = actual_response
    b, actual = ctx["held"]["booked"], ctx["held"]["actual"]
    sid = scenario_id(*scenario)
    items = ctx["eval"]
    durations = {m: b+response(d, alpha, h) for m, d in displays.items()}
    if "HINDSIGHT" in durations:
        durations["HINDSIGHT"] = actual
    plans = dict(reference_plans or {})
    for m,d in durations.items():
        if m not in plans:
            plans[m] = solve_with_retry(cache,items,d,f"{sid}_{label}_{m}",args)
    components, blocks, cases = [], [], []
    frame = ctx.get("evaluation_frame")
    procedures = frame.procedure.astype(str).to_numpy() if frame is not None else None
    for key, c, rows in items:
        booked_z = np.asarray(plans["BOOKED"][key]["assignment"])
        oracle = plans["HINDSIGHT"][key]
        constant = C_UNDER*(c.k*CAPACITY-float(c.actual.sum()))
        hindsight = max(0.,(oracle.get("primary_cost",oracle.get("cost",evaluate(c,oracle["assignment"],c.actual)["cost"]))-constant)/KAPPA)
        hindsight_lower = max(0.,(oracle["bound"]-constant)/KAPPA)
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
                          component=key, group=c.group, week=str(c.monday), **(metadata or {}))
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
                invariant=invariant(c),
                overtime_regret=realized["overtime"]-hindsight,
                refined_regret_bound=0. if invariant(c) else planned["overtime"]+under-hindsight_lower,
                hindsight_overtime=hindsight, hindsight_overtime_lower=hindsight_lower,
                regret_bound=planned["overtime"]+under-hindsight_lower,
                moved_cases=int((z != booked_z).sum()),
                shortened=int((p < c.booked-1e-8).sum()),
                displayed_correction=float(displays[m][rows].sum()),
                absolute_displayed_correction=float(size.sum()),
                absolute_implemented_correction=float(adopted.sum()),
                implemented_correction=float((p-c.booked).sum()),
                accepted_cases=int((regime=="acceptance").sum()),
                decay_cases=int((regime=="decay").sum()),
                discarded_cases=int((regime=="discard").sum()),
                complete=plan["complete"], solver_bound=plan["bound"], status=plan["status"],
                solver_seconds=plan.get("seconds"),
                primary_cost=plan.get("primary_cost",planned["cost"]),
                primary_configuration=plan.get("primary_configuration"),
                secondary_seconds=plan.get("secondary_seconds",0.),
                secondary_status=plan.get("secondary_status","NONE"),
                secondary_before=plan.get("secondary_before"), secondary_after=plan.get("secondary_after"),
                secondary_accepted=plan.get("secondary_accepted",False),
                primary_cost_increase=plan.get("primary_cost_increase",0.)))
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
                bounded = m in ("DA-0", "PERFECT_ADVICE")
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
                    eligible_blocks=";".join(map(str,c.allowed[int(c.surgeon[i])])),
                    block=int(z[i]), booked_block=int(booked_z[i]),
                    original_block=int(c.original[i]), moved=bool(z[i]!=booked_z[i])))
    return components, blocks, cases


def result_root(args,scenario,tie,method,lam,mu,label="nominal"):
    return args.out/"evaluation"/("nominal" if label=="nominal" else "stress")/scenario_id(*scenario)/label/tie/policy_id(method,lam,mu)


RESULT_FILES = ("components.csv.gz","blocks.csv.gz","cases.csv.gz")


def result_complete(root):
    return (root/"complete.json").is_file() and all((root/file).is_file() for file in RESULT_FILES)


def evaluation_settings(args,stress=False):
    if stress:
        from experiments.stress import stress_settings
        yield from stress_settings(args.scenarios)
    else:
        for scenario in args.scenarios:
            yield scenario,[("nominal",*scenario)]


def evaluate_all(ctx,X,args,stress=False):
    b,actual = ctx["held"]["booked"],ctx["held"]["actual"]
    for tie in args.ties:
        cache = planner(args,tie)
        references = {m:solve_with_retry(cache,ctx["eval"],d,m,args)
                      for m,d in (("BOOKED",b),("HINDSIGHT",actual))}
        for scenario,settings in evaluation_settings(args,stress):
            for method,lam,mu in configurations(args):
                if stress and method=="PERFECT_ADVICE":
                    continue
                raw,shown = frozen_display(ctx,X,args,scenario,method,lam,mu,tie)
                for label,a,h in settings:
                    root = result_root(args,scenario,tie,method,lam,mu,label)
                    if result_complete(root):
                        continue
                    (root/"complete.json").unlink(missing_ok=True)
                    meta = dict(tie=tie,policy=policy_id(method,lam,mu),lam=lam,mu=mu)
                    rows = evaluation_rows(ctx,args,scenario,{method:raw},{method:shown},
                            (a,h),cache,label=label,reference_plans=references,metadata=meta)
                    root.mkdir(parents=True,exist_ok=True)
                    for file,records in zip(RESULT_FILES,rows):
                        pd.DataFrame(records).to_csv(root/file,index=False)
                    save(root/"complete.json",dict(**meta,scenario=scenario_id(*scenario),stress=label,
                                                   components=len(rows[0]),blocks=len(rows[1]),cases=len(rows[2])))


def execute(args, contract_name="experiment_contract_reduced.json"):
    if args.ties != ["T0"] or getattr(args, "da_methods", ["DA-0"]) != ["DA-0"]:
        raise ValueError("Only the final DA / T0 design is supported")
    configure_model()
    prepare_output(args, contract_name)
    with args.context.open("rb") as stream:
        ctx = pickle.load(stream)
    if ctx["metadata"].get("schema") != "paper_v2":
        raise ValueError("Prepare a paper_v2 context")
    X,held = feature_matrices(ctx)
    pool = (ProcessPoolExecutor(max_workers=args.cores,mp_context=get_context("spawn"))
            if args.cores>1 else nullcontext(None))
    with pool as executor:
        args.executor = executor
        if args.stage in ("all","train"):
            train_all(ctx,X,args)
        if args.stage in ("all","evaluate"):
            evaluate_all(ctx,held,args)
        if args.stage in ("all","stress"):
            evaluate_all(ctx,held,args,stress=True)


def main(argv=None):
    # Preserve the command name without permitting an accidental full-grid run.
    from experiments.reduced import main as reduced_main
    reduced_main(argv)


if __name__ == "__main__":
    main()

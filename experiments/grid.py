"""Extend the published study to 24 scenarios, optionally reading existing results."""
import argparse
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.paper import check_coverage, read_partition, summarize
from experiments import predict, run
from experiments.config import AT_ID, AT_LAMBDA, DA_ID, DA_LAMBDA, DA_MU
from surgery.learning import accuracy_display

GRID = list(product((.3, .5, .8, 1.), (15, 30, 45, 60, 75, 90)))


def compatible(previous, spec):
    """Accept wider policy grids while preserving all other contract checks."""
    previous = previous.copy()
    for key in ("at_lambdas", "da_lambdas", "mus"):
        if not set(spec[key]).issubset(previous.get(key, [])):
            return False
        previous[key] = spec[key]
    return previous == spec


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=Path, default=run.DEFAULT_CONTEXT)
    parser.add_argument("--out", type=Path, default=Path("artifacts/grid"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--reuse", type=Path, help="Current experiments.run output")
    source.add_argument("--archive", type=Path, help="Original nominal/T0 archive root")
    parser.add_argument("--cores", type=int, default=15)
    parser.add_argument("--extra-retry-seconds", nargs="+", default=[])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    opt = parser.parse_args(argv)
    retry = ["--extra-retry-seconds", *opt.extra_retry_seconds] if opt.extra_retry_seconds else []
    args = run.parse_args(["--cores", str(opt.cores), *retry])
    args.context, args.out, args.scenarios = opt.context, opt.out, GRID
    args.at_lambdas, args.da_lambdas, args.mus = [AT_LAMBDA], [DA_LAMBDA], [DA_MU]
    source = opt.archive or opt.reuse
    path = args.out/"grid.json"
    spec = run.build_contract(args)
    if source:
        if not (source/"evaluation").is_dir() or args.out.resolve().is_relative_to(source.resolve()):
            parser.error("Expected a separate source directory containing evaluation/")
        if opt.reuse:
            old = json.loads((source/"experiment_contract.json").read_text())
            if not compatible(dict(old, scenarios=spec["scenarios"]), spec):
                parser.error("Source context or experiment settings differ")
    spec.update(source=str(source.resolve()) if source else None,
                archive=bool(opt.archive), predictors=[predict.MODEL], version=1)
    if path.exists():
        previous = json.loads(path.read_text())
        # Older grids also evaluated Extra Trees. Keep those files outside the report.
        if previous.get("predictors") == ["AT_XGB", "AT_EXTRA"]:
            previous["predictors"] = [predict.MODEL]
        if not compatible(previous, spec):
            parser.error("Grid context or source changed. Reuse the original options.")
    elif args.out.exists() and any(args.out.iterdir()):
        parser.error("Expected an empty grid directory")
    elif not (opt.dry_run or opt.report_only):
        run.save(path, spec)
    return opt, args


def partitions(opt, args, ctx):
    frames, pending = [], []
    configs = list(run.configurations(args)) + [(predict.MODEL, None, None)]
    expected = pd.DataFrame({k: ctx["held"][k] for k in ("case_id","booked","actual")})
    expected = expected.set_index("case_id").sort_index()
    for s, (m, lam, mu) in product(GRID, configs):
        root = run.result_root(args, s, m, lam, mu)
        legacy = False
        if not run.result_complete(root) and (opt.reuse or opt.archive) and m != predict.MODEL:
            sid = run.scenario_id(*s)
            if opt.archive:
                pid = root.name.replace("DA_l", "DA-0_l", 1)
                root = opt.archive/"evaluation"/"nominal"/sid/"nominal"/"T0"/pid
                legacy = True
            else:
                root = opt.reuse/"evaluation"/sid/root.name
        if not run.result_complete(root):
            pending.append((s, m, lam, mu))
            continue
        frame = read_partition(root, s, m, lam, mu, legacy)
        cases = pd.read_csv(root/"cases.csv.gz", usecols=["case_id","booked","actual"])
        cases = cases.set_index("case_id").sort_index()
        if not cases.index.equals(expected.index) or not np.allclose(
                cases[expected.columns], expected, atol=1e-8, rtol=0):
            raise ValueError(f"Case mismatch in {root}")
        frames.append(frame.astype({"lam": float, "mu": float}).assign(source_path=str(root)))
    if frames:
        check_coverage(pd.concat(frames, ignore_index=True))
    print(f"{len(frames)} complete, {len(pending)} pending", flush=True)
    return frames, pending


def compute(ctx, args, pending):
    X, held = run.feature_matrices(ctx)
    policy = args.out/"policies"/predict.MODEL/"policy.json"
    if not policy.exists() and any(m == predict.MODEL for _, m, _, _ in pending):
        predict.train(ctx, X, held, args)
    cache = run.planner(args)
    hindsight = None
    references = {}
    for s, m, lam, mu in pending:
        root = run.policy_root(args, s, m, lam, mu)
        if m == "ACCURACY_TRAINED":
            run.fit_accuracy(ctx, X, lam, args, root)
        if m == "DA" and not (root/"policy.json").exists():
            if hindsight is None:
                plans = run.solve_with_retry(cache, ctx["train"], ctx["fit"]["actual"],
                                             "training_hindsight", args)
                hindsight = {k: run.evaluate(c, plans[k]["assignment"], c.actual)["overtime"]
                             for k, c, _ in ctx["train"]}
            at = run.policy_root(args, None, "ACCURACY_TRAINED", lam)
            start = run.fit_accuracy(ctx, X, lam, args, at)
            run.fit_policy(ctx, X, m, s, lam, mu, start, args, root, cache, hindsight)
        if m == predict.MODEL:
            raw = np.asarray(json.loads(policy.read_text())["raw"])
            shown = accuracy_display(ctx["held"]["booked"], raw)
        else:
            raw, shown = run.frozen_display(ctx, held, args, s, m, lam, mu)
        if m in ("BOOKED", "HINDSIGHT") and m not in references:
            d = ctx["held"]["booked" if m == "BOOKED" else "actual"]
            references[m] = run.solve_with_retry(cache, ctx["eval"], d, m, args)
        run.write_result(ctx, args, s, m, lam, mu, raw, shown, cache, references)


def report(frames, out):
    data = pd.concat(frames, ignore_index=True)
    weekly, summary = summarize(data)
    _, sites = summarize(data, by_site=True)
    costs = weekly.pivot(index=["scenario","week"], columns="policy", values="cost")
    comparisons = costs[[AT_ID, predict.MODEL]].sub(costs[DA_ID], axis=0)
    metrics = ["displayed_mae_per_case", "mae_per_case", "cost_per_week", "overtime_per_week"]
    da = summary.loc[summary.policy == DA_ID, ["scenario", *metrics]]
    accuracy = summary[summary.method.isin(["ACCURACY_TRAINED", predict.MODEL])]
    paired = accuracy.merge(da, on="scenario", suffixes=("", "_da"), validate="many_to_one")
    for metric in metrics:
        paired[metric + "_minus_da"] = paired[metric] - paired[metric + "_da"]
    out.mkdir(parents=True, exist_ok=True)
    paired.sort_values(["alpha", "h", "policy"]).to_csv(out/"accuracy_vs_da.csv", index=False)
    for name, table in [("all_configurations", summary), ("weekly_results", weekly),
                        ("site_results", sites), ("paired_savings", comparisons.reset_index()),
                        ("sources", data[["scenario","policy","source_path"]].drop_duplicates())]:
        table.to_csv(out/f"{name}.csv", index=False)


def main(argv=None):
    opt, args = options(argv)
    with args.context.open("rb") as stream:
        ctx = pickle.load(stream)
    if ctx["metadata"]["schema"] != "uhn_context":
        raise ValueError("Expected the UHN study context")
    frames, pending = partitions(opt, args, ctx)
    if opt.dry_run:
        return
    if pending:
        if opt.report_only:
            raise ValueError("Incomplete grid")
        pool = (ProcessPoolExecutor(args.cores, mp_context=get_context("spawn"))
                if args.cores > 1 else nullcontext(None))
        with pool as args.executor:
            compute(ctx, args, pending)
        frames, pending = partitions(opt, args, ctx)
        if pending:
            raise RuntimeError("Incomplete grid")
    report(frames, args.out/"tables")


if __name__ == "__main__":
    main()

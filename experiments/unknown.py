"""Evaluate frozen recommendations under unknown surgeon behavior."""
import argparse
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import grid, run
from experiments.config import DA_ID, DA_LAMBDA, DA_MU
from surgery.learning import accuracy_display, response


def recommendations(ctx, args, cache, out):
    X, held = run.feature_matrices(ctx)
    root = out/"policies"/"DA_FULL"
    tree = args.out/"policies"/"AT_XGB"/"policy.json"
    raw = np.asarray(json.loads(tree.read_text())["raw"], float)
    booked = ctx["held"]["booked"]
    if raw.shape != booked.shape or not np.isfinite(raw).all():
        raise ValueError("Invalid grid XGBoost predictions")
    if (root/"policy.json").exists():
        w = np.asarray(json.loads((root/"policy.json").read_text())["weights"])
    else:
        at = run.policy_root(args, None, "ACCURACY_TRAINED", DA_LAMBDA)
        start = run.fit_accuracy(ctx, X, DA_LAMBDA, args, at)
        plans = run.solve_with_retry(cache, ctx["train"], ctx["fit"]["actual"],
                                     "training_hindsight", args)
        hindsight = {k: run.evaluate(c, plans[k]["assignment"], c.actual)["overtime"]
                     for k, c, _ in ctx["train"]}
        w = run.fit_policy(ctx, X, "DA", (1., np.inf), DA_LAMBDA, DA_MU, start, args,
                           root, cache, hindsight)
    return {"DA_FULL": accuracy_display(booked, held @ w),
            "AT_XGB": accuracy_display(booked, raw)}


def mixed_response(display, index):
    correction = np.empty_like(display)
    for j, (alpha, h) in enumerate(grid.GRID):
        mask = index == j
        correction[mask] = response(display[mask], alpha, h)
    return correction


def evaluate(ctx, args, cache, out, displays, baseline):
    booked = ctx["held"]["booked"]
    weeks = sorted({str(c.monday) for _, c, _ in ctx["eval"]})
    refs = baseline.pivot(index=["scenario", "week"], columns="policy", values="overtime")
    scenarios = [run.scenario_id(*s) for s in grid.GRID]
    refs = refs.reindex(pd.MultiIndex.from_product([scenarios, weeks]))
    if len(weeks) != 26 or refs[["BOOKED", "AT_XGB", DA_ID]].isna().any().any():
        raise ValueError("Expected a complete 24-scenario, 26-week grid")
    booked_ot = refs.BOOKED.unstack()
    if not booked_ot.eq(booked_ot.iloc[0]).all().all():
        raise ValueError("Inconsistent BOOKED overtime across scenarios")

    def overtime(policy, setting, rho, review):
        tag = f"{policy}_{setting}_rho{rho}"
        path = out/"evaluations"/f"{tag}.json"
        if not path.exists():
            d = booked + review(displays[policy])
            plans = run.solve_with_retry(cache, ctx["eval"], d, tag, args)
            totals = dict.fromkeys(weeks, 0.)
            for k, c, _ in ctx["eval"]:
                totals[str(c.monday)] += run.evaluate(c, plans[k]["assignment"], c.actual)["overtime"]
            run.save(path, totals)
        return pd.Series(json.loads(path.read_text())).loc[weeks]

    frames = []
    for rho in (1, 2):
        for sid, (alpha, h) in zip(scenarios, grid.GRID):
            ref = refs.loc[sid]
            review = partial(response, alpha=alpha, h=h, rho=rho)

            frames.append(pd.DataFrame({
                "BOOKED": ref.BOOKED, "DA_KNOWN": ref[DA_ID],
                "DA_FULL": overtime("DA_FULL", sid, rho, review),
                "AT_XGB": ref.AT_XGB if rho == 1 else overtime("AT_XGB", sid, rho, review)
            }).assign(setting=sid, rho=rho))

    surgeon = ctx["evaluation_frame"].surgeon.to_numpy()
    names, inverse = np.unique(surgeon, return_inverse=True)
    for r in range(20):
        setting = f"draw_{r:02d}"
        draw = np.random.default_rng(100 + r).integers(0, len(grid.GRID), len(names))
        review = partial(mixed_response, index=draw[inverse])
        values = {p: overtime(p, setting, 1, review)
                  for p in displays}
        frames.append(pd.DataFrame(values).assign(BOOKED=booked_ot.iloc[0], setting=setting, rho=1))
    wide = pd.concat(frames).rename_axis("week").reset_index()
    weekly = wide.melt(["week", "setting", "rho"], var_name="policy", value_name="overtime")
    weekly = weekly.loc[weekly.overtime.notna()].copy()
    if len(weekly) != 26 * (48 * 4 + 20 * 3):
        raise ValueError("Incomplete weekly evaluation")
    weekly["overtime_avoided"] = weekly.week.map(booked_ot.iloc[0]) - weekly.overtime
    return weekly


def summary(weekly):
    rows = []
    mixed = weekly.setting.str.startswith("draw_")
    for (is_mixed, rho), group in weekly.groupby([mixed, "rho"]):
        means = group.groupby(["week", "policy"]).overtime_avoided.mean().unstack()
        means["DA_FULL_minus_AT_XGB"] = means.DA_FULL - means.AT_XGB
        if not is_mixed:
            means["DA_KNOWN_minus_DA_FULL"] = means.DA_KNOWN - means.DA_FULL
        for policy, values in means.items():
            rows.append(dict(setting="mixed" if is_mixed else "scenarios", rho=rho,
                             policy=policy, mean_overtime_avoided=values.mean(), se=values.sem()))
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, default=Path("artifacts/grid"))
    parser.add_argument("--cores", type=int, default=15)
    parser.add_argument("--context", type=Path, default=run.DEFAULT_CONTEXT)
    opt = parser.parse_args(argv)
    spec = json.loads((opt.grid/"grid.json").read_text())
    options = ["--out", str(opt.grid), "--cores", str(opt.cores), "--context", str(opt.context)]
    if spec["source"]:
        options += ["--archive" if spec["archive"] else "--reuse", spec["source"]]
    _, args = grid.options(options)
    with args.context.open("rb") as stream:
        ctx = pickle.load(stream)
    baseline = pd.read_csv(args.out/"tables"/"weekly_results.csv", dtype={"week": str})
    out = args.out/"unknown"
    pool = (ProcessPoolExecutor(args.cores, mp_context=get_context("spawn"))
            if args.cores > 1 else nullcontext(None))
    with pool as args.executor:
        cache = run.planner(args)
        displays = recommendations(ctx, args, cache, out)
        weekly = evaluate(ctx, args, cache, out, displays, baseline)

    tables = out/"tables"
    tables.mkdir(parents=True, exist_ok=True)
    weekly.to_csv(tables/"weekly.csv", index=False)
    summary(weekly).to_csv(tables/"summary.csv", index=False)
    error = ctx["held"]["actual"] - ctx["held"]["booked"]
    pd.DataFrame([dict(policy=p, displayed_mae=np.abs(error-d).mean(),
                       mean_absolute_displayed_correction=np.abs(d).mean())
                  for p, d in displays.items()]).to_csv(tables/"recommendations.csv", index=False)


if __name__ == "__main__":
    main()

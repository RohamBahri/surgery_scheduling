"""Five contiguous offline folds; one behavioral scenario; staged parameter search."""
from __future__ import annotations

import json
import pickle
import sys

import numpy as np
import pandas as pd

from pilot import experiment as exp
from pilot import policy_training as training
from pilot.prepare_data import make_context
from surgery.learning import accuracy_display, ResponseDC
from surgery.weekly_planner import evaluate


def fold_contexts(ctx, folder):
    folder.mkdir(parents=True, exist_ok=True)
    weeks = ctx["metadata"]["train_weeks"]
    frame = ctx["training_frame"]
    folds = np.array_split(weeks, 5)
    for index, fold in enumerate(folds):
        file = folder/f"fold{index}.pkl"
        if not file.exists():
            held_weeks = set(fold)
            monday = (frame.date - pd.to_timedelta(frame.date.dt.weekday, unit="D")).dt.strftime("%Y-%m-%d")
            held = monday.isin(held_weeks)
            fit_frame = frame.loc[~held].reset_index(drop=True)
            held_frame = frame.loc[held].reset_index(drop=True)
            def select(part, is_held):
                positions = {int(case): i for i, case in enumerate(part.case_id)}
                return [(key, c, np.array([positions[int(i)] for i in c.case_ids]))
                        for key, c, _ in ctx["train"] if (str(c.monday) in held_weeks) == is_held]
            result = make_context(fit_frame, held_frame, select(fit_frame, False),
                                  select(held_frame, True))
            temp = file.with_suffix(".tmp")
            with temp.open("wb") as stream:
                pickle.dump(result, stream, protocol=pickle.HIGHEST_PROTOCOL)
            temp.replace(file)
        with file.open("rb") as stream:
            result = pickle.load(stream)
        yield result


def tune(ctx, args):
    directory = args.out/"cv"
    folds = list(fold_contexts(ctx, directory))
    matrices = [exp.feature_matrices(c) for c in folds]
    scenario = exp.TUNING_SCENARIO
    cache = training.PlannerCache(args.out, args.cores, args.plan_seconds)
    selected, records, starts, scores = {}, [], {}, {}

    def candidate(method, lam, mu, index):
        key = (method, float(lam), float(mu), index)
        if key in scores:
            return scores[key]
        c = folds[index]
        X, held = matrices[index]
        root = directory/f"fold{index}"/method/f"l{lam:g}_m{mu:g}"
        if method == "ACCURACY_TRAINED":
            w = exp.fit_accuracy(c, X, lam, args, root)
            error = c["held"]["actual"]-c["held"]["booked"]
            score = float(np.abs(error-accuracy_display(c["held"]["booked"], held@w)).mean())
        else:
            w = exp.fit_policy(c, X, method, scenario, lam, mu, starts[index],
                               args, root, cv=True)
            b, actual = c["held"]["booked"], c["held"]["actual"]
            reviewed = ResponseDC(b, *scenario).reviewed(held@w)
            if method == "RESPONSE_AWARE":
                score = float(np.abs(actual-reviewed).mean())
            else:
                plans = exp.solve_with_retry(cache, c["eval"], reviewed, str(root), args)
                score = sum(evaluate(comp, plans[k]["assignment"], comp.actual)["overtime"]
                            for k, comp, _ in c["eval"])/exp.week_count(c["eval"])
        weight = (exp.week_count(c["eval"]) if method=="DECISION_AWARE"
                  else len(c["held"]["actual"]))
        scores[key] = (score, weight)
        records.append(dict(method=method, lam=lam, mu=mu, fold=index+1,
                            score=score, weight=weight))
        exp.write_rows(args.out/"cv_results.csv", records)
        print(f"CV {method}, fold {index+1}, lambda={lam:g}, mu={mu:g}: {score:.4f}", flush=True)
        return score, weight

    def rank(method, pairs, indices):
        def objective(pair):
            values = [candidate(method, *pair, i) for i in indices]
            return sum(s*w for s,w in values)/sum(w for _,w in values)
        return sorted(set(pairs), key=lambda pair: (objective(pair), pair))

    all_folds = list(range(5))
    at = rank("ACCURACY_TRAINED", [(l, 0.) for l in args.lambdas], all_folds)[0]
    selected["ACCURACY_TRAINED"] = dict(lam=at[0])
    for i in all_folds:
        starts[i] = np.asarray(json.loads(
            (directory/f"fold{i}"/"ACCURACY_TRAINED"/f"l{at[0]:g}_m0"/"policy.json").read_text())["weights"])
    for method in exp.LEARNED[1:]:
        screening = [0, 4] if method == "DECISION_AWARE" else all_folds
        initial_mu = min(args.mus, key=lambda mu: abs(mu-.5))
        first = rank(method, [(l, initial_mu) for l in args.lambdas], screening)[:2]
        best_lam = first[0][0]
        second = rank(method, [(best_lam, mu) for mu in args.mus], screening)[:2]
        pairs = first + second + [(l, second[0][1]) for l, _ in first]
        finalists = rank(method, pairs, screening)[:2]
        lam, mu = rank(method, finalists, all_folds)[0]
        selected[method] = dict(lam=lam, mu=mu)
    exp.save(args.out/"selected_hyperparameters.json", selected)
    return selected


if __name__ == "__main__":
    exp.main(["--stage", "cv", *sys.argv[1:]])

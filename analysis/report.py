"""Turn frozen component results into paper tables, figures, and numbers.json.

Run after training and evaluation; no optimizer is imported or invoked here.
All scheduling costs are reported as calendar-week totals.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from experiments.run import METHODS, METHOD_NAMES, configurations, evaluation_settings, result_root, result_complete, policy_root
from experiments.config import DEFAULT_CONTEXT
from analysis.comparisons import paired_analysis


def json_safe(value):
    """Convert pandas/numpy scalars and missing values to strict JSON."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing frozen result {path}")
    return pd.read_csv(path)


def save_figure(fig, folder, name):
    folder.mkdir(exist_ok=True, parents=True)
    for suffix in ("svg", "png"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=220, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


def descriptive_statistics(cases, tables, figures):
    booked = cases.booked.to_numpy(float)
    actual = cases.actual.to_numpy(float)
    discrepancy = booked - actual
    overbooked = discrepancy[discrepancy > 0]
    underbooked = -discrepancy[discrepancy < 0]
    output = {
        "cases": int(len(cases)),
        "overbooking_share": float(np.mean(discrepancy > 0)),
        "conditional_mean_overbooking_minutes": float(overbooked.mean()),
        "conditional_mean_underbooking_minutes": float(underbooked.mean()),
        "underbooking_share": float(np.mean(discrepancy < 0)),
        "mean_absolute_error_minutes": float(np.abs(discrepancy).mean()),
        "median_absolute_error_minutes": float(np.median(np.abs(discrepancy))),
        "mean_booked_minutes": float(booked.mean()),
        "mean_realized_minutes": float(actual.mean()),
        "rounded_30_minute_bookings_share": float(np.mean(
            np.isclose(booked % 30, 0))),
    }
    booking_error_table(cases).to_csv(tables / "booking_error_thresholds.csv", index=False)
    output["scope"] = "All retained UHN cases, July 2011 through June 2013"
    table = cases.groupby(["group"], as_index=False).agg(
        cases=("case_id", "count"), mean_booked=("booked", "mean"),
        mean_realized=("actual", "mean"))
    table.to_csv(tables / "cohort_by_site.csv", index=False)
    cases.groupby(["group", "split"], as_index=False).agg(
        cases=("case_id", "count"), mean_booked=("booked", "mean"),
        mean_realized=("actual", "mean")).to_csv(
            tables / "cohort_by_site_and_period.csv", index=False)

    # Use retained bookings, exactly as in the model.
    quartiles = pd.qcut(cases.booked, 4, labels=False, duplicates="drop")
    detail = cases.assign(quartile=quartiles,
        absolute_error=np.abs(discrepancy)).groupby(
            "quartile", as_index=False).agg(
                cases=("case_id", "count"), mean_absolute_error=("absolute_error", "mean"),
                mean_booking=("booked", "mean"))
    detail.to_csv(tables / "booking_error_by_quartile.csv", index=False)

    # Temporal stability diagnostic only; headline statistics use all cases.
    train = cases.loc[cases.split.eq("train")].copy()
    test = cases.loc[cases.split.eq("test")].copy()
    for frame in (train, test):
        frame["signed_error"] = frame.booked - frame.actual
    key = ["surgeon", "procedure"]
    earlier = train.groupby(key).signed_error.agg(["mean", "size"]).reset_index()
    later = test.groupby(key).signed_error.agg(["mean", "size"]).reset_index()
    pairs = earlier.merge(later, on=key, suffixes=("_train", "_test"))
    pairs = pairs[(pairs.size_train >= 3) & (pairs.size_test >= 3)]
    output["surgeon_procedure_pairs_for_persistence"] = int(len(pairs))
    if len(pairs) >= 2:
        output["surgeon_procedure_error_correlation"] = float(
            pairs.mean_train.corr(pairs.mean_test))
        output["surgeon_procedure_same_sign_share"] = float(np.mean(
            np.sign(pairs.mean_train) == np.sign(pairs.mean_test)))
    pd.DataFrame([dict(metric=key, value=value) for key, value in output.items()
                  ]).to_csv(tables / "data_statistics.csv", index=False)

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.8, 3.7))
    ax.hist(actual - booked, bins=70)
    ax.axvline(0, color="black", linewidth=1)
    ax.set(xlabel="Realized minus booked duration (minutes)", ylabel="Cases",
           title="Booking error distribution")
    save_figure(fig, figures, "booking_errors")
    return output


def booking_error_table(cases):
    """Absolute thresholds in minutes and relative thresholds in percent."""
    booked = cases.booked.to_numpy(float)
    error = np.abs(cases.actual.to_numpy(float)-booked)
    if np.any(booked <= 0):
        raise ValueError("Booking durations must be positive")
    return pd.DataFrame([
        dict(threshold_minutes=t, share_error_gt_minutes=float((error>t).mean()),
             threshold_percent=t, share_error_gt_percent=float((100*error/booked>t).mean()),
             median_threshold_as_percent_of_booking=float(np.median(100*t/booked)))
        for t in (10, 20, 30, 60, 90)])


ADDITIVE = ["cases", "blocks", "capacity", "booked_minutes", "reviewed_minutes",
            "realized_minutes", "cost", "overtime", "idle", "planned_cost",
            "planned_overtime", "planned_idle", "mae", "displayed_mae", "bias",
            "displayed_bias", "underestimation", "overestimation", "abs_block_error",
            "cancellation", "slack_absorption", "loss_bound", "loss_bound_lower",
            "overtime_regret", "regret_bound", "moved_cases", "shortened",
            "displayed_correction", "implemented_correction", "accepted_cases",
            "decay_cases", "discarded_cases", "absolute_displayed_correction",
            "absolute_implemented_correction", "refined_regret_bound",
            "secondary_seconds", "secondary_accepted", "primary_cost_increase"]


def check_coverage(components):
    if components.empty or not components.complete.all():
        raise ValueError("Missing certified component results")
    expected = set(components.component)
    identity = ["scenario","stress","tie","policy"] if "policy" in components else ["scenario","stress","method"]
    for _, rows in components.groupby(identity):
        if rows.component.duplicated().any() or set(rows.component) != expected:
            raise ValueError("Inconsistent evaluation component coverage")
    expected_methods = set(components.method)
    for _, rows in components.groupby(["scenario", "stress"]+(["tie"] if "tie" in components else [])):
        if set(rows.method) != expected_methods:
            raise ValueError("Missing evaluation method")


def summarize(components, by_site=False):
    keys = ["scenario", "alpha", "h", "stress", "actual_alpha", "actual_h"]
    if "tie" in components:
        keys += ["tie"]
    if by_site:
        keys += ["group"]
    identity = keys+["method"]+(["policy"] if "policy" in components else [])
    weekly = components.groupby(identity+["week"], as_index=False)[ADDITIVE].sum()
    summary = weekly.groupby(identity, as_index=False)[ADDITIVE].sum()
    counts = weekly.groupby(identity).week.nunique().rename("weeks").reset_index()
    summary = summary.merge(counts,on=identity)
    if "policy" in components:
        hp = components[["policy","lam","mu"]].drop_duplicates()
        summary = summary.merge(hp,on="policy",validate="many_to_one")
        weekly = weekly.merge(hp,on="policy",validate="many_to_one")
    booked = summary[summary.method=="BOOKED"][keys+["overtime"]].rename(
        columns={"overtime":"booked_overtime"})
    oracle = summary[summary.method=="HINDSIGHT"][keys+["overtime"]].rename(
        columns={"overtime":"hindsight_overtime"})
    summary = summary.merge(booked, on=keys).merge(oracle, on=keys)
    summary["overtime_saved_per_week"] = (summary.booked_overtime-summary.overtime)/summary.weeks
    gap = summary.booked_overtime-summary.hindsight_overtime
    summary["gap_closed_fraction"] = np.where(gap>1e-8,
        (summary.booked_overtime-summary.overtime)/gap, np.nan)
    for col in ("cost", "overtime", "idle", "planned_overtime", "overtime_regret",
                "regret_bound", "refined_regret_bound", "underestimation", "overestimation"):
        summary[col+"_per_week"] = summary[col]/summary.weeks
    for col in ("mae", "displayed_mae", "bias", "displayed_bias", "absolute_displayed_correction", "absolute_implemented_correction"):
        summary[col+"_per_case"] = summary[col]/summary.cases
    for col in ("moved_cases", "shortened", "accepted_cases", "decay_cases", "discarded_cases"):
        summary[col+"_share"] = summary[col]/summary.cases
    summary["error_cancellation_index"] = np.where(summary.mae>1e-8,
        1-summary.abs_block_error/summary.mae, 0.)
    return weekly, summary


def main_figures(summary, figures):
    import matplotlib.pyplot as plt
    for (scenario,tie), group in summary.groupby(["scenario","tie"]):
        fig, ax = plt.subplots(figsize=(6.8,4))
        for method in METHODS[:-1]:
            data = group[group.method==method]
            if not data.empty:
                ax.scatter(data.absolute_displayed_correction_per_case,
                           data.overtime_regret_per_week,label=METHOD_NAMES[method])
        ax.axhline(0.,color="gray",linewidth=.7,label="Hindsight lower bound")
        ax.set(xlabel="Mean absolute displayed correction (min)",
               ylabel="Realized regret (min/week)",title=f"{scenario} / {tie}")
        ax.legend(fontsize=8)
        save_figure(fig,figures,f"disturbance_regret_{scenario}_{tie}")


def report(run: Path, context: Path, output: Path, bootstrap=False, main_only=False, reduced=False):
    from experiments.reduced import CONTRACT
    contract = json.loads((run/(CONTRACT if reduced else "experiment_contract.json")).read_text())
    if reduced and contract.get("da_methods") != ["DA-0"]:
        raise ValueError("Expected the approved reduced DA-0 experiment")
    report_root = output if reduced else run
    if contract.get("schema")!="paper_v3":
        raise ValueError("Expected a paper_v3 factorial run")
    args = SimpleNamespace(**contract,out=run)
    args.scenarios = [tuple(s) for s in args.scenarios]
    tables,figures = output/"tables",output/"figures"
    tables.mkdir(parents=True,exist_ok=True)
    figures.mkdir(parents=True,exist_ok=True)
    with context.open("rb") as stream:
        ctx = pickle.load(stream)
    from experiments.cache import sha
    if sha(context.read_bytes()) != contract["context_sha256"]:
        raise ValueError("Context does not match the experiment contract")
    expected = {key for key,_,_ in ctx["eval"]}
    def aggregate(stress):
        weekly,summary,hospital = [],[],[]
        for scenario,settings in evaluation_settings(args,stress):
            for label,_,_ in settings:
                for tie in args.ties:
                    parts = []
                    for method,lam,mu in configurations(args):
                        if stress and method=="PERFECT_ADVICE":
                            continue
                        root = result_root(args,scenario,tie,method,lam,mu,label)
                        if not result_complete(root):
                            raise ValueError(f"Incomplete evaluation: {root}")
                        part = read_csv(root/"components.csv.gz")
                        if set(part.component)!=expected or part.component.duplicated().any():
                            raise ValueError(f"Component coverage mismatch: {root}")
                        marker=json.loads((root/"complete.json").read_text())
                        if (marker["components"]!=len(part) or marker["blocks"]!=int(part.blocks.sum())
                                or marker["cases"]!=int(part.cases.sum())):
                            raise ValueError(f"Result counts mismatch: {root}")
                        parts.append(part)
                    components = pd.concat(parts,ignore_index=True)
                    check_coverage(components)
                    w,s = summarize(components)
                    _,h = summarize(components,by_site=True)
                    weekly.append(w); summary.append(s); hospital.append(h)
        return tuple(pd.concat(rows,ignore_index=True) if rows else pd.DataFrame()
                     for rows in (weekly,summary,hospital))
    weekly,summary,hospital = aggregate(False)
    for name,table in (("weekly_results",weekly),("main_results",summary),("hospital_results",hospital)):
        table.to_csv(report_root/f"{name}.csv",index=False)
        table.to_csv(tables/f"{name}.csv",index=False)
    paired_analysis(weekly,tables,bootstrap)
    main_figures(summary,figures)
    retained = context.parent/"retained_cases.csv"
    data = descriptive_statistics(pd.read_csv(retained),tables,figures) if retained.exists() else {}
    numbers = dict(data=data,evaluation="retrospective; outcomes inspected during development",
                   configurations=summary.to_dict("records"),stress_status="not requested")
    if not main_only:
        w,s,h = aggregate(True)
        for name,table in (("stress_weekly",w),("stress_summary",s),("stress_hospital",h)):
            if not table.empty:
                table.to_csv(report_root/f"{name}.csv",index=False)
        numbers["stress_status"]="complete"
    trajectory=[]
    paths = [policy_root(args, scenario, method, lam, mu, tie)/"training.json"
             for scenario in args.scenarios for tie in args.ties
             for method, lam, mu in configurations(args) if method in ("DA-0", "DA-1")]
    for path in sorted(paths):
        if not path.is_file():
            raise ValueError(f"Missing training history: {path}")
        result=json.loads(path.read_text())
        for row in result["history"]+[dict(result["final"],outer=len(result["history"])+1)]:
            trajectory.append(dict(scenario=path.parents[2].name,tie=path.parents[1].name,
                policy=path.parent.name,**{k:v for k,v in row.items() if k not in ("inner","weights")}))
    if trajectory:
        pd.DataFrame(trajectory).to_csv(report_root/"training_trajectories.csv",index=False)
    (output/"numbers.json").write_text(json.dumps(json_safe(numbers),indent=2,allow_nan=False))
    print(f"Generated tables and figures in {output}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=Path("artifacts/paper_v3"))
    parser.add_argument("--context",type=Path,default=DEFAULT_CONTEXT)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--bootstrap",action="store_true")
    parser.add_argument("--main-only",action="store_true")
    parser.add_argument("--reduced",action="store_true",help="Report only the reduced contract")
    args=parser.parse_args()
    default = ("publication_reduced" if args.reduced else "publication") + ("_main" if args.main_only else "")
    report(args.run,args.context,args.out or args.run/default,
           args.bootstrap,args.main_only,args.reduced)


if __name__=="__main__":
    main()

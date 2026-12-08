"""Generate the paper's empirical tables and figures from certified frozen results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from experiments.config import DEFAULT_CONTEXT, DEFAULT_RUN
from experiments.run import METHODS, METHOD_NAMES, configurations, policy_id, scenario_id, result_root, parse_args
from surgery.costs import C_OVER, C_UNDER, KAPPA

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
    ax.set(xlabel="Realized minus booked duration (minutes)", ylabel="Cases")
    ax.text(.97,.95,f"{output['overbooking_share']:.1%} overbooked",transform=ax.transAxes,ha="right",va="top")
    save_figure(fig, figures, "figure1_booking_errors")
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



ADDITIVE = ["cases", "blocks", "capacity", "booked_minutes", "realized_minutes",
            "cost", "overtime", "idle", "planned_cost", "planned_overtime",
            "mae", "displayed_mae", "underestimation",
            "absolute_displayed_correction", "absolute_implemented_correction",
            "decay_cases", "discarded_cases"]
IDENTITY = ["scenario", "alpha", "h", "method", "policy"]


def check_coverage(components):
    if components.empty or not components.complete.eq(True).all():
        raise ValueError("Missing certified component results")
    expected = components[["component","week","group","cases","blocks","capacity",
                            "booked_minutes","realized_minutes"]].drop_duplicates()
    if expected.component.duplicated().any():
        raise ValueError("Inconsistent component cohort")
    for _, rows in components.groupby(["scenario","policy"]):
        if rows.component.duplicated().any() or set(rows.component)!=set(expected.component):
            raise ValueError("Inconsistent evaluation coverage")
    if not np.allclose(components.cost, C_UNDER*components.idle+C_OVER*components.overtime,
                       rtol=0,atol=1e-6):
        raise ValueError("Cost identity mismatch")
    if not np.allclose(components.idle-components.overtime,
                       components.capacity-components.realized_minutes,rtol=0,atol=1e-6):
        raise ValueError("Workload conservation mismatch")


def summarize(components, by_site=False):
    keys = IDENTITY + (["group"] if by_site else [])
    weekly = components.groupby(keys+["week"],as_index=False)[ADDITIVE].sum()
    summary = weekly.groupby(keys,as_index=False)[ADDITIVE].sum()
    summary = summary.merge(weekly.groupby(keys).week.nunique().rename("weeks").reset_index(),
                            on=keys,validate="one_to_one")
    hp = components[["policy","lam","mu"]].drop_duplicates()
    summary = summary.merge(hp,on="policy",validate="many_to_one")
    weekly = weekly.merge(hp,on="policy",validate="many_to_one")
    ref = ["scenario"] + (["group"] if by_site else [])
    for method,name in (("BOOKED","booked"),("HINDSIGHT","hindsight")):
        other = summary.loc[summary.method.eq(method),ref+["cost","overtime"]].rename(
                columns={"cost":name+"_cost","overtime":name+"_overtime"})
        summary = summary.merge(other,on=ref,validate="many_to_one")
    gap = summary.booked_cost-summary.hindsight_cost
    summary["gap_closed_fraction"] = np.where(gap>1e-8,
        (summary.booked_cost-summary.cost)/gap,np.nan)
    summary["cost_saved_per_week"] = (summary.booked_cost-summary.cost)/summary.weeks
    summary["overtime_saved_per_week"] = (summary.booked_overtime-summary.overtime)/summary.weeks
    for col in ("cost","overtime","idle","planned_overtime","underestimation"):
        summary[col+"_per_week"] = summary[col]/summary.weeks
    for col in ("mae","displayed_mae","absolute_displayed_correction","absolute_implemented_correction"):
        summary[col+"_per_case"] = summary[col]/summary.cases
    summary["outside_credible_share"] = (summary.decay_cases+summary.discarded_cases)/summary.cases
    return weekly,summary


def read_partition(root, scenario, method, lam, mu, archive=False):
    marker = json.loads((root/"complete.json").read_text())
    frame = pd.read_csv(root/"components.csv.gz")
    pid = policy_id(method,lam,mu)
    # The archive adapter is read-only; scientific methods use the current names.
    source_method = "DA-0" if archive and method=="DA" else method
    source_pid = pid.replace("DA_l","DA-0_l",1) if archive and method=="DA" else pid
    if (marker["scenario"]!=scenario_id(*scenario) or marker["policy"]!=source_pid
            or marker["lam"]!=lam or marker["mu"]!=mu
            or not frame.method.eq(source_method).all()
            or not frame.policy.eq(source_pid).all()
            or not frame.scenario.eq(scenario_id(*scenario)).all()
            or not frame.alpha.eq(scenario[0]).all() or not frame.h.eq(scenario[1]).all()
            or not (frame.lam.isna().all() if lam is None else frame.lam.eq(lam).all())
            or not (frame.mu.isna().all() if mu is None else frame.mu.eq(mu).all())
            or marker["components"]!=len(frame) or marker["cases"]!=int(frame.cases.sum())
            or marker["blocks"]!=int(frame.blocks.sum())):
        raise ValueError(f"Partition identity or counts mismatch: {root}")
    if not frame.complete.eq(True).all():
        raise ValueError(f"Uncertified partition: {root}")
    if not np.allclose(frame.planned_cost,frame.solver_bound,rtol=0,atol=1e-5):
        raise ValueError(f"Planner bound mismatch: {root}")
    return frame.assign(method=method,policy=pid,lam=lam,mu=mu)


def selected_policies(frame):
    return frame[frame.policy.isin(["BOOKED","AT_l0.1","DA_l1_m0.125",
                                    "HINDSIGHT","PERFECT_ADVICE"])].copy()


def paired_weekly(weekly):
    selected = selected_policies(weekly)
    panel = selected.pivot(index=["scenario","week"],columns="method",values="cost")
    if panel.isna().any().any():
        raise ValueError("Incomplete paired weekly data")
    columns = {}
    for reference in ("BOOKED","ACCURACY_TRAINED"):
        columns[reference] = panel[reference]-panel["DA"]
    differences = pd.DataFrame(columns)
    averages = differences.groupby("week").mean()
    rows = []
    for reference,values in averages.items():
        rows.append(dict(reference=reference,weeks=len(values),mean_cost_saving=values.mean(),
                         descriptive_se=values.std(ddof=1)/np.sqrt(len(values)),
                         weeks_improved=int((values>1e-8).sum()),
                         share_improved=float((values>1e-8).mean())))
    return differences.reset_index(),pd.DataFrame(rows)


TABLE_METRICS = ["cost_per_week","overtime_per_week","idle_per_week","gap_closed_fraction",
                 "absolute_displayed_correction_per_case","absolute_implemented_correction_per_case",
                 "displayed_mae_per_case","mae_per_case","planned_overtime_per_week",
                 "underestimation_per_week"]


def paper_outputs(summary, weekly, tables, figures):
    selected = selected_policies(summary)
    counts = selected.groupby("method").scenario.nunique()
    if set(counts.index)!=set(METHODS) or counts.nunique()!=1:
        raise ValueError("Representative settings missing from results")
    main = selected[selected.method.isin(["BOOKED","ACCURACY_TRAINED","DA"])]
    table = main.groupby("method")[TABLE_METRICS].mean().T
    table[["BOOKED","ACCURACY_TRAINED","DA"]].rename(columns=METHOD_NAMES).to_csv(tables/"table1.csv")
    diffs,paired = paired_weekly(weekly)
    paired.to_csv(tables/"weekly_cost_comparisons.csv",index=False)
    diffs.to_csv(tables/"paired_weekly_cost_savings.csv",index=False)
    selected.to_csv(tables/"representative_scenarios.csv",index=False)

    import matplotlib.pyplot as plt
    scenario_order = main[["scenario","alpha","h"]].drop_duplicates().sort_values(["alpha","h"])
    x=np.arange(len(scenario_order))
    fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True)
    for method,color,offset in (("ACCURACY_TRAINED","#777777",-.18),("DA","#2878A8",.18)):
        rows = main[main.method.eq(method)].set_index("scenario").loc[scenario_order.scenario]
        axes[0].bar(x+offset,rows.cost_saved_per_week,width=.36,color=color,label=METHOD_NAMES[method])
        if method=="ACCURACY_TRAINED":
            axes[1].axhline(rows.absolute_displayed_correction_per_case.iloc[0],color=color,
                            linestyle="--",label=METHOD_NAMES[method])
        else:
            for _,group in scenario_order.groupby("alpha",sort=False):
                positions = np.flatnonzero(scenario_order.alpha.to_numpy()==group.alpha.iloc[0])
                axes[1].plot(positions,rows.absolute_displayed_correction_per_case.iloc[positions],
                             marker="o",color=color,label=METHOD_NAMES[method] if positions[0]==0 else None)
    axes[0].axhline(0,color="black",linewidth=.7)
    axes[0].set_ylabel("Cost savings per week")
    axes[1].set_ylabel("Displayed correction (min/case)")
    axes[1].set_xticks(x,[f"{a:g}/{h:g}" for a,h in zip(scenario_order.alpha,scenario_order.h)])
    axes[1].set_xlabel("Behavioral scenario (alpha / h)")
    for ax in axes:
        ax.legend(frameon=False)
        for i in range(1,len(x)):
            if scenario_order.alpha.iloc[i]!=scenario_order.alpha.iloc[i-1]:
                ax.axvline(i-.5,color=".8",linewidth=.7)
    fig.tight_layout()
    save_figure(fig,figures,"figure2_cost_and_disturbance")


def report(run, output, cohort=None, archive=False):
    """Aggregate the entire configured grid; no training or planner is invoked."""
    if archive:
        if output.resolve()==run.resolve() or run.resolve() in output.resolve().parents:
            raise ValueError("Report output must be outside the input archive")
        args = parse_args([])
        args.out = run
    else:
        contract=json.loads((run/"experiment_contract.json").read_text())
        if contract.get("schema")!="uhn_experiment":
            raise ValueError("Expected the study contract")
        args=SimpleNamespace(**contract,out=run)
    frames=[]
    histories=[]
    booked_cases_path=None
    for scenario in args.scenarios:
        for method,lam,mu in configurations(args):
            pid=policy_id(method,lam,mu)
            if archive:
                source_pid=pid.replace("DA_l","DA-0_l",1) if method=="DA" else pid
                root=run/"evaluation"/"nominal"/scenario_id(*scenario)/"nominal"/"T0"/source_pid
                train_root=run/"policies"/scenario_id(*scenario)/"T0"/source_pid
            else:
                root=result_root(args,scenario,method,lam,mu)
                train_root=run/"policies"/scenario_id(*scenario)/pid
            frames.append(read_partition(root,scenario,method,lam,mu,archive))
            if method=="BOOKED" and booked_cases_path is None:
                booked_cases_path=root/"cases.csv.gz"
            if method=="DA":
                history=json.loads((train_root/"training.json").read_text())
                for row in history["history"]+[dict(history["final"],outer=len(history["history"])+1)]:
                    histories.append(dict(scenario=scenario_id(*scenario),policy=pid,
                        **{k:row[k] for k in ("outer","realized_overtime","regret_bound",
                          "planned_overtime","underestimation","displayed_mae","post_review_mae")
                          if k in row}))
    components=pd.concat(frames,ignore_index=True)
    check_coverage(components)
    weekly,summary=summarize(components)
    _,sites=summarize(components,by_site=True)
    tables,figures=output/"tables",output/"figures"
    tables.mkdir(parents=True,exist_ok=True)
    figures.mkdir(parents=True,exist_ok=True)
    summary.to_csv(tables/"all_configurations.csv",index=False)
    weekly.to_csv(tables/"weekly_results.csv",index=False)
    sites.to_csv(tables/"site_results.csv",index=False)
    pd.DataFrame(histories).to_csv(tables/"training_convergence.csv",index=False)
    # Development subsets need not contain the paper's representative settings.
    if {"AT_l0.1","DA_l1_m0.125"}.issubset(set(summary.policy)):
        paper_outputs(summary,weekly,tables,figures)
    if cohort is not None:
        cases=pd.read_csv(cohort)
        expected=components.drop_duplicates("component")
        retained=cases.loc[cases.split.eq("test"),["case_id","booked","actual"]].set_index("case_id").sort_index()
        booked=pd.read_csv(booked_cases_path,usecols=["case_id","booked","actual"]).set_index("case_id").sort_index()
        if (len(retained)!=int(expected.cases.sum()) or not retained.index.is_unique
                or not booked.index.is_unique or not retained.index.equals(booked.index)
                or not np.allclose(retained[["booked","actual"]],booked[["booked","actual"]],rtol=0,atol=1e-8)):
            raise ValueError("Retained cohort does not match the evaluated cases")
        descriptive_statistics(cases,tables,figures)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=DEFAULT_RUN)
    p.add_argument("--out",type=Path,default=Path("artifacts/paper"))
    p.add_argument("--cohort",type=Path,default=DEFAULT_CONTEXT.parent/"retained_cases.csv")
    p.add_argument("--archive",action="store_true",help="Read the completed experiment archive without modifying it")
    args=p.parse_args()
    report(args.run,args.out,args.cohort,args.archive)


if __name__=="__main__":
    main()

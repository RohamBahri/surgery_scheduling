"""Turn frozen component results into paper tables, figures, and numbers.json.

Run after training and evaluation; no optimizer is imported or invoked here.
All scheduling costs are reported as calendar-week totals.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from pilot.experiment import METHODS, METHOD_NAMES
from pilot.policy_runner import DEFAULT_CONTEXT
from analysis.inference import paired_analysis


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

    # Measured on the raw retained booking in minutes, not the +1 model floor.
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
            "decay_cases", "discarded_cases"]


def check_coverage(components):
    if components.empty or not components.complete.all():
        raise ValueError("Missing certified component results")
    expected = set(components.component)
    for _, rows in components.groupby(["scenario", "stress", "method"]):
        if rows.component.duplicated().any() or set(rows.component) != expected:
            raise ValueError("Inconsistent evaluation component coverage")
    expected_methods = set(components.method)
    for _, rows in components.groupby(["scenario", "stress"]):
        if set(rows.method) != expected_methods:
            raise ValueError("Missing evaluation method")


def summarize(components, by_site=False):
    keys = ["scenario", "alpha", "h", "stress", "actual_alpha", "actual_h"]
    if by_site:
        keys += ["group"]
    weekly = components.groupby(keys+["method", "week"], as_index=False)[ADDITIVE].sum()
    summary = weekly.groupby(keys+["method"], as_index=False)[ADDITIVE].sum()
    counts = weekly.groupby(keys+["method"]).week.nunique().rename("weeks").reset_index()
    summary = summary.merge(counts, on=keys+["method"])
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
                "regret_bound", "underestimation", "overestimation"):
        summary[col+"_per_week"] = summary[col]/summary.weeks
    for col in ("mae", "displayed_mae", "bias", "displayed_bias"):
        summary[col+"_per_case"] = summary[col]/summary.cases
    for col in ("moved_cases", "shortened", "accepted_cases", "decay_cases", "discarded_cases"):
        summary[col+"_share"] = summary[col]/summary.cases
    summary["error_cancellation_index"] = np.where(summary.mae>1e-8,
        1-summary.abs_block_error/summary.mae, 0.)
    return weekly, summary


def main_figures(summary, weekly, figures):
    import matplotlib.pyplot as plt
    for metric, label, name in [
        ("overtime_saved_per_week", "Overtime saved per week (min)", "responsiveness"),
        ("mae_per_case", "Post-review MAE (min)", "post_review_accuracy")]:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharey=True)
        for ax, alpha in zip(axes, (.5, .8)):
            for method in METHODS[1:4]:
                data = summary[(summary.alpha==alpha)&(summary.method==method)].sort_values("h")
                if not data.empty:
                    ax.plot(data.h, data[metric], marker="o", label=METHOD_NAMES[method])
            ax.set(title=f"Adoption = {alpha:g}", xlabel="Credibility radius (min)")
            ax.axhline(0, color="gray", linewidth=.5)
        axes[0].set_ylabel(label)
        handles, labels = axes[1].get_legend_handles_labels()
        if handles:
            axes[1].legend(fontsize=8)
        save_figure(fig, figures, name)
    fig, ax = plt.subplots(figsize=(6.8, 4))
    for method in METHODS[1:4]:
        data = summary[summary.method==method]
        ax.scatter(data.mae_per_case, data.overtime_saved_per_week, label=METHOD_NAMES[method])
    ax.set(xlabel="Post-review MAE (min)", ylabel="Overtime saved per week (min)")
    ax.legend()
    save_figure(fig, figures, "accuracy_vs_weekly_overtime")


def report(run: Path, context: Path, output: Path, bootstrap=False, main_only=False):
    contract = json.loads((run/"experiment_contract.json").read_text())
    if contract.get("evaluation_planner") != "primary_only":
        raise ValueError("Run the primary-only evaluation before reporting")
    tables, figures = output/"tables", output/"figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    components = read_csv(run/"component_results.csv")
    if set(components.method) != set(METHODS):
        raise ValueError("Expected all six methods and references")
    check_coverage(components)
    from pilot.experiment import scenario_id
    expected_scenarios = {scenario_id(*pair) for pair in contract["scenarios"]}
    observed_scenarios = set(components.scenario)
    if observed_scenarios != expected_scenarios:
        raise ValueError(f"{run}: main scenario coverage mismatch; "
                         f"missing={sorted(expected_scenarios-observed_scenarios)}, "
                         f"unexpected={sorted(observed_scenarios-expected_scenarios)}")
    with context.open("rb") as stream:
        expected_components = {key for key, _, _ in pickle.load(stream)["eval"]}
    if set(components.component) != expected_components:
        raise ValueError("Main evaluation does not contain every test component")
    weekly, summary = summarize(components)
    _, hospital = summarize(components, by_site=True)
    for name, table in [("weekly_results", weekly), ("main_results", summary),
                        ("hospital_results", hospital)]:
        table.to_csv(run/f"{name}.csv", index=False)
        table.to_csv(tables/f"{name}.csv", index=False)
    paired_analysis(weekly, tables, bootstrap)
    (run/"scenario_contrasts.csv").write_bytes((tables/"scenario_contrasts.csv").read_bytes())
    main_figures(summary, weekly, figures)
    retained = context.parent/"retained_cases.csv"
    data = descriptive_statistics(pd.read_csv(retained), tables, figures) if retained.exists() else {}
    numbers = dict(data=data, evaluation="retrospective; outcomes inspected during earlier development",
                   scenarios=summary.to_dict("records"),
                   evaluation_planner=contract["evaluation_planner"],
                   tuning_planner=contract["tuning_planner"])
    stress = run/"stress_component_results.csv"
    numbers["stress_status"] = "not requested" if main_only else "not available"
    if stress.exists() and not main_only:
        from pilot.response_stress import stress_settings
        rows = read_csv(stress)
        expected = {(scenario_id(*nominal), label)
                    for nominal, settings in stress_settings([tuple(p) for p in contract["scenarios"]])
                    for label, _, _ in settings}
        observed = set(zip(rows.scenario, rows.stress))
        if observed != expected or set(rows.component) != expected_components:
            raise ValueError(f"Stress evaluation incomplete; missing={sorted(expected-observed)}; "
                             "resume stress or use --main-only")
        check_coverage(rows)
        if set(rows.method) != set(METHODS)-{"PERFECT_ADVICE"}:
            raise ValueError("Stress evaluation missing methods")
        numbers["stress_status"] = "complete"
        stress_weekly, stress_summary = summarize(rows)
        stress_weekly.to_csv(run/"stress_weekly.csv", index=False)
        stress_summary.to_csv(run/"stress_summary.csv", index=False)
        stress_summary.to_csv(tables/"response_stress.csv", index=False)
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharey=True)
        for ax, scenario in zip(axes, ("a0.5_h30", "a0.8_h60")):
            for method in METHODS[1:4]:
                d = stress_summary[(stress_summary.scenario==scenario)&
                    (stress_summary.method==method)&stress_summary.stress.str.startswith("adoption_")]
                d = d.sort_values("actual_alpha")
                if not d.empty:
                    ax.plot(d.actual_alpha, d.overtime_saved_per_week, marker="o",
                            label=METHOD_NAMES[method])
            ax.set(title=scenario, xlabel="Actual adoption")
        axes[0].set_ylabel("Overtime saved per week (min)")
        if axes[1].get_legend_handles_labels()[0]:
            axes[1].legend(fontsize=8)
        save_figure(fig, figures, "fixed_policy_adoption")
    trajectory = []
    for path in sorted(run.glob("scenarios/*/DECISION_AWARE/training.json")):
        result = json.loads(path.read_text())
        for row in result["history"] + [dict(result["final"], outer=len(result["history"])+1)]:
            trajectory.append(dict(scenario=path.parents[1].name,
                **{k:v for k,v in row.items() if k not in ("inner", "weights")}))
    if trajectory:
        pd.DataFrame(trajectory).to_csv(run/"training_trajectories.csv", index=False)
    (output/"numbers.json").write_text(json.dumps(json_safe(numbers), indent=2, allow_nan=False))
    print(f"Generated tables and figures in {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("artifacts/paper_v2"))
    parser.add_argument("--context", type=Path, default=DEFAULT_CONTEXT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--bootstrap", action="store_true")
    parser.add_argument("--main-only", action="store_true", help="Do not read stress results")
    args = parser.parse_args()
    output = args.out or args.run/("publication_main" if args.main_only else "publication")
    report(args.run, args.context, output, args.bootstrap, args.main_only)


if __name__ == "__main__":
    main()

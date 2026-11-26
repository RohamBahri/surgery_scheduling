"""Paired descriptive comparisons; optional conditional weekly bootstrap."""
import numpy as np
import pandas as pd

from pilot.experiment import METHODS


def paired_analysis(weekly, output, bootstrap=False):
    pivot = weekly.pivot(index="week", columns=["scenario", "method"], values="overtime").sort_index()
    if pivot.isna().any().any():
        raise ValueError("Comparisons require the same complete calendar weeks")
    differences = {}
    for scenario in weekly.scenario.unique():
        for method in METHODS[1:]:
            differences[(scenario, method+" minus BOOKED")] = pivot[scenario,method]-pivot[scenario,"BOOKED"]
        for method, baseline in [("RESPONSE_AWARE", "ACCURACY_TRAINED"),
                                 ("DECISION_AWARE", "RESPONSE_AWARE"),
                                 ("DECISION_AWARE", "ACCURACY_TRAINED")]:
            differences[(scenario, method+" minus "+baseline)] = pivot[scenario,method]-pivot[scenario,baseline]
    scenario_table = weekly[["scenario","alpha","h"]].drop_duplicates()
    for dimension, fixed in [("h","alpha"), ("alpha","h")]:
        for _, rows in scenario_table.groupby(fixed):
            ids = rows.sort_values(dimension).scenario.tolist()
            for first, second in zip(ids[:-1], ids[1:]):
                for method in METHODS[1:4]:
                    differences[(f"{second} minus {first}", method)] = pivot[second,method]-pivot[first,method]
    data = pd.DataFrame(differences)
    data.columns = pd.MultiIndex.from_tuples(data.columns, names=["scenario","contrast"])
    data.index.name = "week"
    data.stack(level=[0,1]).rename("overtime_difference").reset_index().to_csv(
        output/"paired_weekly_differences.csv", index=False)
    rows, months, cumulative = [], [], []
    dates = pd.to_datetime(data.index)
    month = dates.to_period("M")
    for key, values in data.items():
        d = values.to_numpy()
        scenario, contrast = key
        q25,q75 = np.quantile(d,[.25,.75])
        saving = -d.sum()
        rows.append(dict(scenario=scenario, contrast=contrast, weeks=len(d),
            mean_difference=d.mean(), median_difference=np.median(d),
            q25=q25, q75=q75, improved_share=(d<-1e-8).mean(),
            worsened_share=(d>1e-8).mean(), worst_deterioration=max(0.,d.max()),
            total_savings=saving, best_three_weeks_share=-np.sort(d)[:3].sum()/saving if saving>0 else np.nan,
            first_half_mean=d[:max(1,len(d)//2)].mean(),
            second_half_mean=d[max(1,len(d)//2):].mean() if len(d)>1 else np.nan,
            lag1_autocorrelation=values.autocorr() if len(d)>2 and values.std()>0 else np.nan))
        for m in month.unique():
            remaining=d[month!=m]
            if len(remaining):
                months.append(dict(scenario=scenario, contrast=contrast, omitted_month=str(m),
                                   mean_difference=remaining.mean()))
        for week, total in zip(data.index, np.cumsum(-d)):
            cumulative.append(dict(scenario=scenario,contrast=contrast,week=week,cumulative_savings=total))
    pd.DataFrame(rows).to_csv(output/"scenario_contrasts.csv", index=False)
    pd.DataFrame(months).to_csv(output/"leave_one_month_out.csv", index=False)
    pd.DataFrame(cumulative).to_csv(output/"cumulative_savings.csv", index=False)
    if bootstrap:
        rng=np.random.default_rng(20261126)
        n=len(data)
        intervals=[]
        matrix=data.to_numpy()
        for length in (1,2,3,4):
            if length>n:
                continue
            starts=rng.integers(0,n-length+1,size=(5000,int(np.ceil(n/length))))
            indices=(starts[:,:,None]+np.arange(length)).reshape(5000,-1)[:,:n]
            values=matrix[indices].mean(axis=1)
            low,high=np.quantile(values,[.025,.975],axis=0)
            for (scenario,contrast),lo,hi in zip(data.columns,low,high):
                intervals.append(dict(scenario=scenario,contrast=contrast,block_length=length,
                                      low=lo,high=hi))
        pd.DataFrame(intervals).to_csv(output/"conditional_bootstrap.csv",index=False)

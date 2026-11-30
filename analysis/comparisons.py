"""Paired descriptive comparisons; optional conditional weekly bootstrap."""
import numpy as np
import pandas as pd

from experiments.run import METHODS


def paired_analysis(weekly, output, bootstrap=False):
    if "policy" not in weekly:
        weekly=weekly.assign(policy=weekly.method,tie="T0")
    differences={}
    for (scenario,tie), group in weekly.groupby(["scenario","tie"]):
        pivot=group.pivot(index="week",columns="policy",values="overtime").sort_index()
        if pivot.isna().any().any():
            raise ValueError("Comparisons require the same complete calendar weeks")
        for policy in pivot.columns:
            if policy!="BOOKED":
                differences[(scenario,tie,policy+" minus BOOKED")]=pivot[policy]-pivot["BOOKED"]
        for policy in pivot.columns:
            if policy.startswith("DA-1"):
                baseline=policy.replace("DA-1","DA-0",1)
                if baseline in pivot:
                    differences[(scenario,tie,policy+" minus "+baseline)]=pivot[policy]-pivot[baseline]
    data = pd.DataFrame(differences)
    data.columns = pd.MultiIndex.from_tuples(data.columns, names=["scenario","tie","contrast"])
    data.index.name = "week"
    data.stack(level=[0,1,2]).rename("overtime_difference").reset_index().to_csv(
        output/"paired_weekly_differences.csv", index=False)
    rows, months, cumulative = [], [], []
    dates = pd.to_datetime(data.index)
    month = dates.to_period("M")
    for key, values in data.items():
        d = values.to_numpy()
        scenario, tie, contrast = key
        q25,q75 = np.quantile(d,[.25,.75])
        saving = -d.sum()
        rows.append(dict(scenario=scenario, tie=tie, contrast=contrast, weeks=len(d),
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
                months.append(dict(scenario=scenario, tie=tie, contrast=contrast, omitted_month=str(m),
                                   mean_difference=remaining.mean()))
        for week, total in zip(data.index, np.cumsum(-d)):
            cumulative.append(dict(scenario=scenario,tie=tie,contrast=contrast,week=week,cumulative_savings=total))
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
            for first in range(0,matrix.shape[1],32):
                values=matrix[:,first:first+32][indices].mean(axis=1)
                low,high=np.quantile(values,[.025,.975],axis=0)
                for (scenario,tie,contrast),lo,hi in zip(data.columns[first:first+32],low,high):
                    intervals.append(dict(scenario=scenario,tie=tie,contrast=contrast,block_length=length,
                                          low=lo,high=hi))
        pd.DataFrame(intervals).to_csv(output/"conditional_bootstrap.csv",index=False)

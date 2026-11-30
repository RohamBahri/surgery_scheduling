"""Descriptive tables and paired performance comparisons."""
import numpy as np
import pandas as pd
import pytest
from analysis.report import descriptive_statistics, booking_error_table, summarize, ADDITIVE, check_coverage
from analysis.comparisons import paired_analysis
from experiments.run import METHODS

def test_descriptives_pool_training_and_evaluation(tmp_path):
    cases = pd.DataFrame({
        "case_id": [1, 2, 3, 4],
        "group": ["TGH", "TGH", "TWH-main", "TWH-main"],
        "split": ["train", "train", "test", "test"],
        "booked": [60., 90., 120., 55.],
        "actual": [50., 95., 100., 60.],
        "surgeon": ["S1", "S1", "S2", "S2"],
        "procedure": ["P1", "P1", "P2", "P2"],
    })
    tables = tmp_path / "tables"
    figures = tmp_path / "figures"
    tables.mkdir()
    result = descriptive_statistics(cases, tables, figures)
    assert result["cases"] == 4
    assert result["rounded_30_minute_bookings_share"] == pytest.approx(.75)
    assert result["overbooking_share"] == pytest.approx(.5)
    assert result["conditional_mean_overbooking_minutes"] == pytest.approx(15.)
    assert result["conditional_mean_underbooking_minutes"] == pytest.approx(5.)
    summary = pd.read_csv(tables / "cohort_by_site.csv")
    assert summary.cases.sum() == 4
    assert "split" not in summary.columns
    assert (tables / "cohort_by_site_and_period.csv").exists()

def test_booking_error_thresholds():
    cases=pd.DataFrame(dict(booked=[20.,100.],actual=[35.,130.]))
    table=booking_error_table(cases)
    assert table.threshold_minutes.tolist()==[10,20,30,60,90]
    assert table.share_error_gt_minutes.tolist()==[1.,.5,0.,0.,0.]
    assert table.share_error_gt_percent.tolist()==[1.,1.,.5,.5,0.]

def test_paired_weekly_summaries(tmp_path):
    rows=[]
    for week in ("2013-01-07","2013-01-14","2013-01-21"):
        for method,overtime in zip(METHODS,(10.,9.,8.,7.,6.,5.)):
            row={key:0. for key in ADDITIVE}
            row.update(scenario="a0.5_h30",alpha=.5,h=30,stress="nominal",
                actual_alpha=.5,actual_h=30,component=week,method=method,
                complete=True,cases=2,week=week,overtime=overtime,mae=2.)
            rows.append(row)
    components=pd.DataFrame(rows)
    check_coverage(components)
    weekly,summary=summarize(components)
    assert summary.loc[summary.method=="DECISION_AWARE","gap_closed_fraction"].iloc[0]==pytest.approx(.6)
    paired_analysis(weekly,tmp_path,bootstrap=True)
    intervals=pd.read_csv(tmp_path/"conditional_bootstrap.csv")
    result=intervals[(intervals.contrast=="DECISION_AWARE minus BOOKED")&(intervals.block_length==1)]
    assert result.low.iloc[0]==result.high.iloc[0]==-3.
    with pytest.raises(ValueError,match="coverage"):
        check_coverage(components.iloc[:-1])

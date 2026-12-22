"""Small end-to-end synthetic run, including final-method training and reporting."""
import json
import pickle
import numpy as np
import pandas as pd
import pytest
from experiments import run as experiment
from experiments.prepare import make_context
from surgery.instances import Week

def gurobi_available():
    try:
        import gurobipy as gp
        m=gp.Model()
        m.Params.OutputFlag=0
        z=m.addVar()
        m.setObjective(z*z)
        m.optimize()
        m.dispose()
        return True
    except Exception:
        return False

@pytest.mark.skipif(not gurobi_available(), reason="Gurobi license unavailable")
def test_one_scenario_complete_training_and_reporting(tmp_path,monkeypatch):
    def dataset(start,n,offset):
        weeks=pd.date_range(start,periods=n,freq="W-MON")
        frame=pd.DataFrame(dict(case_id=np.arange(2*n)+offset,date=weeks.repeat(2),
            service="A",procedure=["P1","P2"]*n,surgeon="S1",
            booked=np.tile([140.,120.],n),actual=np.tile([120.,135.],n)))
        items=[]
        for i,week in enumerate(weeks):
            rows=np.arange(2*i,2*i+2)
            c=Week("TGH",str(week.date()),((0,"OR1"),(0,"OR2")),
                frame.case_id.to_numpy()[rows],("S1",),np.zeros(2,int),np.array([0,1]),
                ((0,1),),((0,),),frame.booked.to_numpy()[rows],
                frame.actual.to_numpy()[rows],()).validate()
            items.append((str(week.date()),c,rows))
        return frame,items,[str(w.date()) for w in weeks]
    fit,train,train_weeks=dataset("2012-01-02",5,10)
    held,test,test_weeks=dataset("2013-01-07",1,100)
    ctx=make_context(fit,held,train,test)
    ctx["metadata"]=dict(schema="uhn_context",train_weeks=train_weeks,test_weeks=test_weeks)
    checkpoint=tmp_path/"context.pkl"
    with checkpoint.open("wb") as stream:
        pickle.dump(ctx,stream)
    run=tmp_path/"run"
    args = experiment.parse_args(["--context",str(checkpoint),"--out",str(run),
        "--scenarios","0.5:30","--cores","1","--plan-seconds","10",
        "--retry-seconds","10","--vf-outers","1",
        "--vf-pdca-steps","2",
        "--at-lambdas","0.1","--da-lambdas","1","--mus","0.125"])
    experiment.execute(args)
    assert len(list(run.glob("evaluation/*/*/complete.json")))==5
    assert len(list(run.glob("policies/AT_*/policy.json")))==2
    assert len(list(run.glob("policies/*/DA_*/policy.json")))==1
    from analysis.paper import report
    output=tmp_path/"paper"
    cohort=tmp_path/"cohort.csv"
    pd.concat([fit.assign(split="train",group="TGH"),held.assign(split="test",group="TGH")]).to_csv(cohort,index=False)
    report(run,output,cohort)
    assert (output/"tables"/"table1.csv").exists()
    assert (output/"figures"/"figure1_booking_errors.svg").exists()
    assert (output/"figures"/"figure2_cost_and_disturbance.svg").exists()
    assert len(pd.read_csv(output/"tables"/"all_configurations.csv"))==5


    # Exercise the read-only archive layout with the same certified partitions.
    import shutil
    from analysis import paper
    archive=tmp_path/"archive"
    for method,lam,mu in experiment.configurations(args):
        scenario=args.scenarios[0]
        sid=experiment.scenario_id(*scenario)
        pid=experiment.policy_id(method,lam,mu)
        archive_pid=pid.replace("DA_l","DA-0_l",1) if method=="DA" else pid
        source=experiment.result_root(args,scenario,method,lam,mu)
        target=archive/"evaluation"/"nominal"/sid/"nominal"/"T0"/archive_pid
        shutil.copytree(source,target)
        marker=json.loads((target/"complete.json").read_text())
        marker["policy"]=archive_pid
        (target/"complete.json").write_text(json.dumps(marker))
        components=pd.read_csv(target/"components.csv.gz")
        components["policy"]=archive_pid
        if method=="DA":
            components["method"]="DA-0"
            shutil.copytree(experiment.policy_root(args,scenario,method,lam,mu),
                            archive/"policies"/sid/"T0"/archive_pid)
        components.to_csv(target/"components.csv.gz",index=False)
    monkeypatch.setattr(paper,"parse_args",lambda argv:args)
    archive_output=tmp_path/"archive_paper"
    paper.report(archive,archive_output,cohort,archive=True)
    pd.testing.assert_frame_equal(pd.read_csv(output/"tables"/"table1.csv"),
                                  pd.read_csv(archive_output/"tables"/"table1.csv"))
    with pytest.raises(ValueError,match="outside"):
        paper.report(archive,archive/"paper",cohort,archive=True)

    # Reuse the five archived results, fill only missing policies, then resume.
    from experiments import grid
    monkeypatch.setattr(grid, "GRID", [(0.5, 30), (1., 15)])
    cli = ["--context", str(checkpoint), "--out", str(tmp_path/"grid"),
           "--archive", str(archive), "--cores", "1"]
    opt, grid_args = grid.options(cli)
    frames, pending = grid.partitions(opt, grid_args, ctx)
    assert len(frames) == 5 and len(pending) == 7
    grid.main(cli)
    table = pd.read_csv(grid_args.out/"tables"/"all_configurations.csv")
    assert len(table) == 12
    for _, rows in table.groupby("scenario"):
        assert set(rows.policy) == {"BOOKED", "AT_l0.1", "DA_l1_m0.125",
                                    "PERFECT_ADVICE", "HINDSIGHT", "AT_XGB"}
    assert "AT_EXTRA" not in set(table.policy)
    assert table.loc[table.policy == "AT_XGB", "displayed_mae_per_case"].nunique() == 1
    contract = grid_args.out/"grid.json"
    legacy = json.loads(contract.read_text())
    legacy.update(at_lambdas=[.1, 1., 5.], da_lambdas=[.1, 1.], mus=[.125, .5])
    legacy["predictors"].append("AT_EXTRA")
    contract.write_text(json.dumps(legacy))
    monkeypatch.setattr(grid, "compute", lambda *a: pytest.fail("recomputed"))
    grid.main(cli)
    (grid_args.out/"evaluation"/"a1_h15"/"AT_XGB"/"cases.csv.gz").unlink()
    assert grid.partitions(opt, grid_args, ctx)[1] == [((1., 15), "AT_XGB", None, None)]


def test_grid():
    from experiments.grid import GRID
    assert len(set(GRID)) == len(GRID) == 24
    assert experiment.parse_args(["--scenarios", "1:90"]).scenarios == [(1., 90.)]

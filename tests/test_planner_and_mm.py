"""Regression contracts for the zero-turnover, direct exact-VF experiment."""
import numpy as np
import pytest

from surgery.instances import Week
from surgery.schedule import loads, evaluate
from surgery.learning import ResponseDC, mm_vf


def example():
    return Week("TGH","2012-01-02",((0,"OR1"),(0,"OR2")),
        np.array([101,102,103,104]),("S1",),
        np.zeros(4,dtype=int),np.array([0,0,1,1]),
        ((0,1),),((0,),),
        np.array([500.,300.,400.,200.]),
        np.array([520.,320.,420.,180.]),()).validate()


def test_zero_turnover_conservation_and_idle_on_empty_rooms():
    w=example()
    assert list(loads(w,[0,0,1,1],w.booked))==[800.,600.]
    z=[0,0,0,0]
    metric=evaluate(w,z,w.booked)
    assert metric["idle"]==480.
    assert metric["overtime"]==920.
    assert metric["cost"]==pytest.approx(480.+1.5*920.)


def test_direct_mm_accepts_only_proven_exact_vf_improvement(tmp_path,monkeypatch):
    from surgery import learning as nl
    w=Week("TGH","2012-01-02",((0,"OR1"),(0,"OR2")),
        np.array([1,2]),("S1",),np.array([0,0]),np.array([0,0]),
        ((0,1),),((0,),),np.array([100.,100.]),
        np.array([120.,120.]),()).validate()
    X=np.ones((2,1))
    response=ResponseDC(w.booked,.8,30.)
    def solve(items,d,k):
        z=[0,0]
        return {"toy":dict(assignment=z,
            bound=evaluate(w,z,d)["cost"],complete=True)}
    monkeypatch.setattr(nl,"pdca",
        lambda objective,start,**kwargs:
            {"weights":np.array([20.]),"status":"FAKE","iterations":[]})
    out=mm_vf([("toy",w,np.arange(2))],w.booked,X,response,w.actual,
        start=np.zeros(1),root=tmp_path,lam=.1,iterations=1,
        solve_plans=solve)
    assert out["history"][0]["accepted"]
    assert out["history"][0]["certified_planner_gap"]==pytest.approx(0.)
    assert out["history"][0]["guaranteed_exact_vf_decrease_lower_bound"]>0
    assert out["theta"]==[20.]


def test_primary_cost_without_secondary_objective_when_gurobi_available():
    gp=pytest.importorskip("gurobipy")
    try:
        probe=gp.Model()
        probe.Params.OutputFlag=0
        z=probe.addVar(lb=0.,ub=1.)
        probe.setObjective(z)
        probe.optimize()
        probe.dispose()
    except gp.GurobiError:
        pytest.skip("No working Gurobi license")
    from surgery.solver import solve_week
    w=example()
    out=solve_week(w,w.booked,seconds=40.,threads=1)
    assert out.complete,(out.status,out.primary_status)
    assert out.primary_complete
    assert out.status == "OPTIMAL_PRIMARY"
    again=solve_week(w,w.booked,seconds=40.,threads=1)
    assert again.assignment == out.assignment
    assert evaluate(w,out.assignment,w.booked)["cost"]==pytest.approx(
        evaluate(w,[0,0,1,1],w.booked)["cost"])

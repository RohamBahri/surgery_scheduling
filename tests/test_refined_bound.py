"""Refinement A: exact zero regret on invariant assignment components."""
import itertools
import numpy as np
import pytest
from scipy import sparse

from surgery.learning import DCObjective, ResponseDC, room_matrix, mm_vf
from surgery.instances import Week
from surgery.schedule import evaluate
from surgery.solver import invariant


def component(booked,actual,allowed):
    n=len(booked)
    return Week("TGH","2012-01-02",((0,"OR1"),(0,"OR2")),
                np.arange(n),tuple(f"S{i}" for i in range(n)),
                np.arange(n),np.array([a[0] for a in allowed]),tuple(allowed),
                tuple((0,) for _ in allowed),np.array(booked,float),np.array(actual,float),()).validate()


def test_masked_dc_loss_and_subgradients():
    b=np.array([100.,250.,330.])
    y=np.array([130.,300.,290.])
    X=np.array([[1.,2.],[1.,-1.],[1.,.2]])
    response=ResponseDC(b,.8,60.)
    S=sparse.csr_matrix([[0.,1.,1.]])
    for mu in (0.,.5,2.):
        objective=DCObjective(b,X,np.zeros(3),response,mode="VF",actual=y,
                              weeks=2,rooms=S,lam=.1,accuracy_mu=mu)
        w=np.array([12.,3.])
        reviewed=response.reviewed(X@w)
        displayed=response.display(X@w)
        exact=(max(0.,reviewed[1:].sum()-480)+np.maximum(y[1:]-reviewed[1:],0.).sum()
               +mu*np.abs(y-b-displayed).sum())/2+.1*abs(w[1])
        assert objective.value(w)==pytest.approx(exact)
        G,H,g,h=objective.parts(w)
        for direction in (np.array([.2,.7]),np.array([-.5,.1])):
            point=w+direction
            G2,H2,*_=objective.parts(point)
            assert G2>=G+g@direction-1e-8
            assert H2>=H+h@direction-1e-8


def test_enumeration_invariant_and_refined_bound():
    fixed=component([300.,300.],[450.,100.],[(0,),(1,)])
    free=component([240.,240.,240.],[260.,300.,200.],[(0,1)]*3)
    assert invariant(fixed) and not invariant(free)
    for c in (fixed,free):
        plans=list(itertools.product(*c.allowed))
        actual=min(evaluate(c,z,c.actual)["overtime"] for z in plans)
        for scale in (.6,1.,1.4):
            p=c.booked*scale
            planned=min(evaluate(c,z,p)["overtime"] for z in plans)
            B=planned+np.maximum(c.actual-p,0.).sum()-actual
            refined=0. if invariant(c) else B
            for z in plans:
                if evaluate(c,z,p)["overtime"]<=planned+1e-9:
                    regret=evaluate(c,z,c.actual)["overtime"]-actual
                    assert -1e-9<=regret<=refined+1e-9
            assert refined<=B+1e-9


def test_all_invariant_mm_retains_accuracy_without_planning(tmp_path,monkeypatch):
    from surgery import learning
    c=component([100.,200.],[120.,240.],[(0,),(1,)])
    mapping=ResponseDC(c.booked,.8,60.)
    X=np.ones((2,1))
    def forbidden(*args):
        raise AssertionError("Invariant components must not call the planner")
    def optimize(obj,start,**kwargs):
        assert obj.rooms.shape==(0,2)
        assert obj.value(np.zeros(1))==pytest.approx(60.)
        return dict(weights=[20.],status="TEST",iterations=[])
    monkeypatch.setattr(learning,"pdca",optimize)
    result=mm_vf([("fixed",c,np.arange(2))],c.booked,X,mapping,c.actual,
                 start=np.zeros(1),root=tmp_path,lam=0.,accuracy_mu=1.,
                 iterations=1,solve_plans=forbidden,exclude_invariant=True)
    assert result["theta"]==[20.]
    assert result["history"][0]["active_cases"]==0
    assert result["history"][0]["underestimation"]==0.


@pytest.mark.parametrize("rule",["T1","T2","T3"])
def test_secondary_preserves_primary(rule):
    gp=pytest.importorskip("gurobipy")
    try:
        probe=gp.Model()
        probe.dispose()
    except gp.GurobiError:
        pytest.skip("No Gurobi license")
    from surgery.solver import solve_week,break_tie
    c=component([100.,120.,140.],[600.,20.,30.],[(0,1)]*3)
    r=solve_week(c,c.booked,seconds=5)
    primary=dict(assignment=r.assignment,cost=r.value,bound=r.bound,complete=r.complete)
    z=break_tie(c,c.booked,primary,rule,.1)
    assert z["complete"]
    assert evaluate(c,z["assignment"],c.booked)["cost"]<=primary["cost"]+1e-6
    assert z["secondary_after"]<=z["secondary_before"]+1e-9
    fallback=break_tie(c,c.booked,primary,rule,1e-10)
    assert fallback["assignment"]==primary["assignment"]
    assert not fallback["secondary_accepted"]
    c.actual[:]=[40.,700.,50.]
    other=break_tie(c,c.booked,primary,rule,.1)
    assert other["secondary_before"]==z["secondary_before"]


def test_masked_exact_qp():
    gp=pytest.importorskip("gurobipy")
    try:
        probe=gp.Model()
        probe.dispose()
    except gp.GurobiError:
        pytest.skip("No Gurobi license")
    from surgery.learning import ConvexEpigraphQP
    b=np.array([100.,250.,330.])
    y=np.array([130.,300.,290.])
    X=np.array([[1.,2.],[1.,-1.],[1.,.2]])
    response=ResponseDC(b,.8,60.)
    for rooms in (sparse.csr_matrix([[0.,1.,1.]]),sparse.csr_matrix((0,3))):
        obj=DCObjective(b,X,np.zeros(3),response,mode="VF",actual=y,weeks=2,
                        rooms=rooms,lam=.1,accuracy_mu=.5)
        center=np.array([12.,3.])
        G,H,g,h=obj.parts(center)
        qp=ConvexEpigraphQP(obj,np.full(2,-100.),np.full(2,100.))
        try:
            w,info=qp.solve(center,h,.001)
            assert info["certified"]
            G2=obj.parts(w)[0]
            assert info["objective"]==pytest.approx(G2-h@w+.0005*np.square(w-center).sum(),abs=1e-5)
        finally:
            qp.close()


@pytest.mark.parametrize("rule",["T2","T3"])
def test_secondary_can_improve_a_degenerate_primary_solution(rule):
    gp=pytest.importorskip("gurobipy")
    try:
        probe=gp.Model()
        probe.dispose()
    except gp.GurobiError:
        pytest.skip("No Gurobi license")
    from surgery.solver import break_tie
    c=component([100.,120.,140.],[100.,120.,140.],[(0,1)]*3)
    z=[0,0,0]
    cost=evaluate(c,z,c.booked)["cost"]
    primary=dict(assignment=z,cost=cost,bound=cost,complete=True)
    improved=break_tie(c,c.booked,primary,rule,2.)
    assert improved["secondary_accepted"]
    assert improved["secondary_after"]<improved["secondary_before"]
    assert improved["cost"]==pytest.approx(cost)

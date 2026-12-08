"""Regret-bound and full-assignment DC regression tests."""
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


def test_full_dc_loss_and_subgradients():
    b=np.array([100.,250.,330.])
    y=np.array([130.,300.,290.])
    X=np.array([[1.,2.],[1.,-1.],[1.,.2]])
    response=ResponseDC(b,.8,60.)
    S=sparse.csr_matrix([[1.,0.,0.],[0.,1.,1.]])
    for mu in (0.,.125,.5):
        objective=DCObjective(b,X,np.zeros(3),response,actual=y,
                              weeks=2,rooms=S,lam=.1,accuracy_mu=mu)
        w=np.array([12.,3.])
        reviewed=response.reviewed(X@w)
        displayed=response.display(X@w)
        exact=(np.maximum(S@reviewed-480,0.).sum()+np.maximum(y-reviewed,0.).sum()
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


def test_all_invariant_mm_keeps_every_case(tmp_path,monkeypatch):
    from surgery import learning
    c=component([100.,200.],[120.,240.],[(0,),(1,)])
    mapping=ResponseDC(c.booked,.8,60.)
    X=np.ones((2,1))
    def solve(items,d,k):
        assert len(items)==1
        z=[0,1]
        return {"fixed":dict(assignment=z,complete=True,bound=evaluate(c,z,d)["cost"])}
    def optimize(obj,start,**kwargs):
        assert obj.rooms.shape==(2,2)
        assert obj.value(np.zeros(1))==pytest.approx(120.)
        return dict(weights=[20.],status="TEST",iterations=[])
    monkeypatch.setattr(learning,"pdca",optimize)
    result=mm_vf([("fixed",c,np.arange(2))],c.booked,X,mapping,c.actual,
                 start=np.zeros(1),root=tmp_path,lam=0.,accuracy_mu=1.,
                 iterations=1,solve_plans=solve)
    assert result["theta"]==[20.]
    assert result["history"][0]["active_cases"]==2
    assert result["history"][0]["underestimation"]==60.

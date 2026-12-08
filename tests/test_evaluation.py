"""Shared response and detailed evaluation outputs without an optimizer."""
from types import SimpleNamespace
import numpy as np
from experiments import run as exp
from surgery.instances import Week
from surgery.schedule import evaluate

def test_evaluate_uncapped_AT_and_frozen_scenario(tmp_path,monkeypatch):
    b=np.array([100.,100.])
    y=np.array([125.,85.])
    c=Week("TGH","2012-01-02",((0,"OR1"),),np.array([1,2]),("S1",),
        np.zeros(2,int),np.zeros(2,int),((0,),),((0,),),b,y,()).validate()
    ctx=dict(held=dict(booked=b,actual=y),eval=[("toy",c,np.arange(2))])
    def plans(cache,items,d,tag,args):
        return {"toy":dict(assignment=[0,0],complete=True,status="TEST",
                           bound=evaluate(c,[0,0],d)["cost"])}
    monkeypatch.setattr(exp,"solve_with_retry",plans)
    displays={m:np.zeros(2) for m in exp.METHODS}
    displays["ACCURACY_TRAINED"]=np.array([60.,-60.])
    displays["HINDSIGHT"]=y-b
    components,blocks,cases=exp.evaluation_rows(ctx,SimpleNamespace(),(.8,30),
        displays,displays,(.8,30),None)
    at=[r for r in cases if r["method"]=="ACCURACY_TRAINED"]
    np.testing.assert_allclose([r["reviewed"] for r in at],[118.,82.])
    assert [r["regime"] for r in at]==["decay","decay"]
    assert [r["displayed_correction"] for r in at]==[60.,-60.]
    assert len(components)==len(blocks)==len(exp.METHODS)==5
    assert len(cases)==2*len(exp.METHODS)

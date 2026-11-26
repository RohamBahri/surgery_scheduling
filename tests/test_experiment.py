"""Revised experiment contract and behavior-blind fitting."""
from types import SimpleNamespace
import numpy as np
import pytest
from pilot import experiment as exp

def test_default_scenarios_and_immutable_contract(tmp_path):
    context=tmp_path/"context.pkl"
    context.write_bytes(b"toy")
    args=exp.parse_args(["--context",str(context),"--out",str(tmp_path/"run")])
    assert len(args.scenarios)==10
    assert (.3,15.) in args.scenarios and (.8,90.) in args.scenarios
    assert len(exp.METHODS)==6
    assert not hasattr(args,"accuracy_budget")
    exp.prepare_output(args)
    exp.prepare_output(args)
    args.mus=[0.]
    with pytest.raises(ValueError,match="settings changed"):
        exp.prepare_output(args)

def test_accuracy_fit_is_training_only_and_reusable(tmp_path,monkeypatch):
    X=np.column_stack([np.ones(3),[1.,2.,3.]])
    ctx=dict(fit=dict(booked=np.array([10.,10.,10.]),actual=np.array([12.,14.,16.])),
             train=[("toy",SimpleNamespace(monday="2012-01-02"),np.arange(3))])
    calls=[]
    def fit(*args):
        calls.append(args)
        return np.array([0.,2.]),{"success":True}
    monkeypatch.setattr(exp.training,"lad_start",fit)
    args=SimpleNamespace(radius=100.)
    first=exp.fit_accuracy(ctx,X,.1,args,tmp_path)
    second=exp.fit_accuracy(ctx,X,.1,args,tmp_path)
    np.testing.assert_array_equal(first,second)
    assert len(calls)==1
    np.testing.assert_array_equal(calls[0][1],[2.,4.,6.])

def test_incomplete_evaluation_fails_closed(tmp_path):
    class Cache:
        def solve(self,*args,**kwargs):
            return {"toy":{"complete":False}}
    args=SimpleNamespace(out=tmp_path,cores=1,plan_seconds=5,retry_seconds=5)
    with pytest.raises(RuntimeError,match="uncertified"):
        exp.solve_with_retry(Cache(),[("toy",None,np.arange(1))],np.array([10.]),"test",args)

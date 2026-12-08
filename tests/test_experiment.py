"""Revised experiment contract and behavior-blind fitting."""
from types import SimpleNamespace
import numpy as np
import pytest
from experiments import run as exp

def test_default_scenarios_and_immutable_contract(tmp_path):
    context=tmp_path/"context.pkl"
    context.write_bytes(b"toy")
    args=exp.parse_args(["--context",str(context),"--out",str(tmp_path/"run")])
    assert len(args.scenarios)==10
    assert (.3,15.) in args.scenarios and (.8,90.) in args.scenarios
    assert len(exp.METHODS)==5
    assert len(list(exp.configurations(args)))==10
    assert exp.inventory(args)["DA"]["total"]==40
    assert exp.inventory(args)["AT"]["total"]==3
    assert exp.inventory(args)["evaluation"]["total"]==100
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
    monkeypatch.setattr(exp,"lad_start",fit)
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


def test_extra_retry_reuses_contract_and_only_retries_failures(tmp_path, monkeypatch):
    context = tmp_path/"context.pkl"
    context.write_bytes(b"toy")
    common = ["--context", str(context), "--out", str(tmp_path/"run")]
    exp.prepare_output(exp.parse_args(common))
    args = exp.parse_args(common+["--stage", "evaluate", "--extra-retry-seconds", "3600"])
    exp.prepare_output(args)
    calls = []
    class Cache:
        def __init__(self, out, cores, seconds, *args):
            self.seconds = seconds
        def solve(self, items, durations, tag):
            keys = [key for key, _, _ in items]
            calls.append((self.seconds, keys))
            return {key: {"complete": key=="a" or self.seconds>=3600} for key in keys}
    monkeypatch.setattr(exp.plan_cache, "PlannerCache", Cache)
    plans = exp.solve_with_retry(Cache(None, 1, 300),
        [("a", None, np.array([0])), ("b", None, np.array([1]))],
        np.array([10.,20.]), "test", args)
    assert all(row["complete"] for row in plans.values())
    assert calls == [(300, ["a", "b"]), (900, ["b"]), (3600, ["b"])]


def test_primary_cache_reuses_same_problem(tmp_path, monkeypatch):
    from surgery.schedule import CAPACITY
    from surgery.instances import Week
    from surgery.costs import C_OVER, C_UNDER
    from experiments import cache as plan_cache

    c = Week("TGH", "2013-01-07", ((0, "OR1"),), np.array([1]), ("S1",),
             np.array([0]), np.array([0]), ((0,),), ((0,),),
             np.array([120.]), np.array([140.]), ()).validate()
    key = "toy"
    d = c.booked
    cache = plan_cache.PlannerCache(tmp_path, 1, 300)
    structure = repr((str(key), c.slots, c.case_ids.tolist(),
        c.surgeon.tolist(), c.original.tolist(), c.allowed,
        300., CAPACITY, C_OVER, C_UNDER))
    signature = plan_cache.sha(structure.encode() + np.ascontiguousarray(d, dtype="<f8").tobytes())
    path = tmp_path / "plans" / (signature + ".json")
    result = dict(assignment=[0], complete=True, status="OPTIMAL_PRIMARY",
                  cost=360., bound=360.)
    plan_cache.save(path, dict(signature=signature, result=result))

    def forbidden(job):
        raise AssertionError("Existing plan should be reused")
    monkeypatch.setattr(plan_cache, "_plan_job", forbidden)
    assert cache.solve([(key, c, np.array([0]))], d, "compatibility") == {key: result}


def test_dry_run_and_refuse_unverified_artifacts(tmp_path):
    context=tmp_path/"context.pkl"
    context.write_bytes(b"toy")
    out=tmp_path/"run"
    args=exp.parse_args(["--context",str(context),"--out",str(out),"--dry-run"])
    exp.execute(args)
    assert not out.exists()
    out.mkdir()
    (out/"unverified.txt").write_text("not a run")
    with pytest.raises(ValueError,match="without an experiment contract"):
        exp.execute(args)

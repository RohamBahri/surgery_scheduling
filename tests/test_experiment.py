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


def test_extra_retry_reuses_contract_and_only_retries_failures(tmp_path, monkeypatch):
    context = tmp_path/"context.pkl"
    context.write_bytes(b"toy")
    common = ["--context", str(context), "--out", str(tmp_path/"run")]
    exp.prepare_output(exp.parse_args(common))
    args = exp.parse_args(common+["--stage", "stress", "--extra-retry-seconds", "3600"])
    exp.prepare_output(args)
    calls = []
    class Cache:
        def __init__(self, out, cores, seconds):
            self.seconds = seconds
        def solve(self, items, durations, tag):
            keys = [key for key, _, _ in items]
            calls.append((self.seconds, keys))
            return {key: {"complete": key=="a" or self.seconds>=3600} for key in keys}
    monkeypatch.setattr(exp.training, "PlannerCache", Cache)
    plans = exp.solve_with_retry(Cache(None, 1, 300),
        [("a", None, np.array([0])), ("b", None, np.array([1]))],
        np.array([10.,20.]), "test", args)
    assert all(row["complete"] for row in plans.values())
    assert calls == [(300, ["a", "b"]), (900, ["b"]), (3600, ["b"])]


def test_migrate_frozen_policies_and_archive_only_evaluation(tmp_path):
    import json
    context = tmp_path/"context.pkl"
    context.write_bytes(b"toy")
    root = tmp_path/"run"
    args = exp.parse_args(["--context", str(context), "--out", str(root),
                           "--stage", "evaluate", "--scenarios", "0.5:30"])
    exp.prepare_output(args)
    contract = root/"experiment_contract.json"
    old = json.loads(contract.read_text())
    old.pop("evaluation_planner")
    old.pop("tuning_planner")
    exp.save(contract, old)
    policies = [root/"selected_hyperparameters.json", root/"accuracy"/"policy.json"]
    policies += [exp.policy_root(args, (.5,30.), m)/"policy.json" for m in exp.LEARNED[1:]]
    for path in policies:
        exp.save(path, {"frozen": True})
    (root/"component_results.csv").write_text("old results")
    (root/"stress_component_results.csv").write_text("old stress")
    (root/"plans").mkdir()
    (root/"plans"/"old.json").write_text("old plan")
    exp.prepare_output(args)
    assert all(json.loads(p.read_text()) == {"frozen": True} for p in policies)
    assert (root/"plans"/"old.json").exists()
    assert (root/"archive_hash_evaluation"/"component_results.csv").read_text() == "old results"
    assert not (root/"stress_component_results.csv").exists()
    assert json.loads(contract.read_text())["tuning_planner"] == "hash"
    assert json.loads(contract.read_text())["evaluation_planner"] == "primary_only"
    (root/"component_results.csv").write_text("new results")
    exp.prepare_output(args)
    assert (root/"component_results.csv").read_text() == "new results"
    args.stage = "cv"
    with pytest.raises(ValueError, match="frozen"):
        exp.prepare_output(args)


def test_primary_cache_compatibility(tmp_path, monkeypatch):
    """Existing paper_v2_primary checkpoints must survive code-only cleanup."""
    import json
    from surgery import weekly_planner
    from surgery.weekly_data import Week
    from surgery.costs import C_OVER, C_UNDER
    from pilot import policy_training as training

    c = Week("TGH", "2013-01-07", ((0, "OR1"),), np.array([1]), ("S1",),
             np.array([0]), np.array([0]), ((0,),), ((0,),),
             np.array([120.]), np.array([140.]), ()).validate()
    key = "toy"
    d = c.booked
    cache = training.PlannerCache(tmp_path, 1, 300)
    structure = repr((str(key), c.slots, c.case_ids.tolist(),
        c.surgeon.tolist(), c.original.tolist(), c.allowed, c.required_days,
        300., "paper_v2_primary", C_OVER, C_UNDER,
        weekly_planner.TURNOVER, weekly_planner.RELAX_REQUIRED_DAYS))
    signature = training.sha(structure.encode() + np.ascontiguousarray(d, dtype="<f8").tobytes())
    path = tmp_path / "plans_primary" / (signature + ".json")
    result = dict(assignment=[0], complete=True, status="OPTIMAL_PRIMARY",
                  cost=360., bound=360.)
    training.save(path, dict(signature=signature, result=result))

    def forbidden(job):
        raise AssertionError("Existing plan should be reused")
    monkeypatch.setattr(training, "_plan_job", forbidden)
    assert cache.solve([(key, c, np.array([0]))], d, "compatibility") == {key: result}

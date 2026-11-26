"""Shared planner cache, features and behavior-blind LAD fit."""
from __future__ import annotations
import hashlib
import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from surgery.weekly_planner import evaluate, loads
from surgery.features import booked_plan_features, feature_names, standardize_features
from surgery.costs import C_OVER, C_UNDER

def save(path,obj):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False))
    tmp.replace(path)


def sha(contents):
    return hashlib.sha256(contents).hexdigest()


def _plan_job(job):
    key,c,d,seconds,tie=job
    from surgery.schedule_solver import solve_week
    result=solve_week(c,np.asarray(d,float),seconds=seconds,
                      threads=1,tie=tie,hash_seed=0)
    # A time-limited optimizer may return a sound incumbent without a proof.
    # Even with no incumbent, the recorded original assignment is feasible.
    assignment=(list(map(int,result.assignment))
                if result.assignment is not None
                else list(map(int,c.original)))
    cost=evaluate(c,assignment,d)["cost"]
    bound=result.bound
    if bound is not None and np.isfinite(bound):
        bound=max(0.,min(float(bound),float(cost)))
    else:
        bound=0. # Valid, possibly weak dual lower bound; cost is nonnegative.
    room_loads=loads(c,assignment,d)
    return key,dict(assignment=assignment,cost=float(cost),
                    bound=float(bound),complete=bool(result.complete),
                    status=str(result.status), seconds=float(result.seconds),
                    primary_status=str(getattr(result,"primary_status","")),
                    balance_complete=bool(getattr(result,"balance_complete",False)),
                    balance_objective=getattr(result,"balance_objective",None),
                    balance_seconds=float(getattr(result,"balance_seconds",0.)),
                    hash_status=str(getattr(result,"hash_status","")),
                    uniqueness_status=str(getattr(result,"uniqueness_status","")),
                    max_predicted_load=float(room_loads.max()),
                    squared_loads=float(room_loads@room_loads),
                    empty_roster_rooms=int(np.sum(room_loads==0.)))


class PlannerCache:
    """One source-of-truth weekly planner, with feasible timeout handling."""

    def __init__(self,root,cores,seconds):
        self.root=Path(root)/"plans"
        self.cores=max(1,int(cores))
        self.seconds=float(seconds)

    def solve(self,items,durations,tag,tie=False):
        dest=self.root
        print(f"Planning {tag}", flush=True)
        dest.mkdir(parents=True,exist_ok=True)
        results={};pending=[]
        for key,c,rows in items:
            d=np.asarray(durations[rows],float)
            structure = repr((str(key), c.slots, c.case_ids.tolist(),
                c.surgeon.tolist(), c.original.tolist(), c.allowed, c.required_days,
                self.seconds, tie, "paper_v2_hash", C_OVER, C_UNDER,
                float(__import__("surgery.weekly_planner", fromlist=["TURNOVER"]).TURNOVER),
                bool(__import__("surgery.weekly_planner", fromlist=["RELAX_REQUIRED_DAYS"]).RELAX_REQUIRED_DAYS)))
            signature = sha(structure.encode() + np.ascontiguousarray(d, dtype="<f8").tobytes())
            path = dest / (signature + ".json")

            if path.exists():
                entry=json.loads(path.read_text())
                if entry.get("signature")==signature:
                    results[key]=entry["result"]
                    continue
            pending.append(((key,c,d,self.seconds,tie),path,signature))
        print(tag,":",len(results),"cached,",len(pending),"to solve",flush=True)
        started=time.perf_counter()
        done=0
        def show_progress():
            if done % 100==0 or done==len(pending):
                print(f"{tag}: {done}/{len(pending)} new plans "
                      f"({time.perf_counter()-started:.1f}s)",flush=True)
        if pending and self.cores==1:
            for job,path,sig in pending:
                key,entry=_plan_job(job)
                save(path,dict(signature=sig,result=entry))
                results[key]=entry
                done+=1
                show_progress()
        elif pending:
            with ProcessPoolExecutor(max_workers=self.cores,
                    mp_context=get_context("spawn")) as pool:
                futures={pool.submit(_plan_job,job):(path,sig)
                         for job,path,sig in pending}
                for future in as_completed(futures):
                    key,entry=future.result()
                    path,sig=futures[future]
                    save(path,dict(signature=sig,result=entry))
                    results[key]=entry
                    done+=1
                    show_progress()
        coverage=sum(v["complete"] for v in results.values())
        print(tag,": certified",coverage,"/",len(items),flush=True)
        return results


def lad_start(X,errors,lam,weeks,box):
    """Sparse, globally solved regularized LAD LP (not an untested guess)."""
    n,p=X.shape
    X=sparse.csr_matrix(X)
    I=sparse.eye(n,format="csr")
    Z=sparse.csr_matrix((n,p))
    # variables (w[0:p],t[0:n],v[0:p]); t>=|errors-Xw|,
    # v>=|w|; do not regularize intercept.
    E=sparse.eye(p,format="csr")
    empty=sparse.csr_matrix((p,n))
    A=sparse.vstack((
        sparse.hstack((-X,-I,Z)),
        sparse.hstack((X,-I,Z)),
        sparse.hstack((E,empty,-E)),
        sparse.hstack((-E,empty,-E))
        ),format="csr")
    b=np.r_[-errors,errors,np.zeros(2*p)]
    c=np.r_[np.zeros(p),np.full(n,1./weeks),
             np.r_[0.,np.full(p-1,lam)]]
    result=linprog(c,A_ub=A,b_ub=b,bounds=(
              [(-box,box)]*p+[(0,None)]*(n+p)),
              method="highs",options={"time_limit":900.})
    return (np.asarray(result.x[:p],float) if result.success else None,
            dict(success=bool(result.success),status=int(result.status),
                 message=str(result.message)))


def five_features(ctx,items,cache,stage,scaler=None,plans=None,
                  schema="structural"):
    """Structural features do not need or inspect a provisional schedule."""
    feature_names(schema)  # reject stale historical feature variants
    data=ctx["fit"] if stage.startswith("train") else ctx["held"]
    booked=np.asarray(data["booked"],float)
    history=np.asarray(ctx["H"] if stage.startswith("train") else ctx["H_eval"],float)
    raw=booked_plan_features(items,booked,None,history,schema="structural")
    scaled,params=standardize_features(raw,scaler)
    return scaled,params,None

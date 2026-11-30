"""Cache and parallel execution of component scheduling problems."""
from __future__ import annotations
import hashlib
import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
from surgery import schedule
from surgery.schedule import evaluate, loads
from surgery.costs import C_OVER, C_UNDER
from surgery.solver import invariant

def save(path,obj):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False))
    tmp.replace(path)


def sha(contents):
    return hashlib.sha256(contents).hexdigest()


def _plan_job(job):
    key,c,d,seconds=job
    from surgery.solver import solve_week
    result=solve_week(c,np.asarray(d,float),seconds=seconds,
                      threads=1)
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
                    primary_status=str(result.primary_status),
                    primary_configuration=result.primary_configuration,
                    max_predicted_load=float(room_loads.max()),
                    squared_loads=float(room_loads@room_loads),
                    empty_roster_rooms=int(np.sum(room_loads==0.)))


def _tie_job(job):
    key, c, d, primary, rule, seconds = job
    from surgery.solver import break_tie
    return key, break_tie(c, d, primary, rule, seconds)


class PlannerCache:
    """One source-of-truth weekly planner, with feasible timeout handling."""

    def __init__(self,root,cores,seconds, tie="T0", secondary_seconds=5., executor=None):
        self.root=Path(root)/"plans_primary"
        self.cores=max(1,int(cores))
        self.seconds=float(seconds)
        self.tie, self.secondary_seconds, self.executor = tie, secondary_seconds, executor

    def solve(self,items,durations,tag):
        primary = self._solve(items, durations, tag, None)
        if self.tie == "T0":
            return primary
        return self._solve(items, durations, tag+"_"+self.tie, primary)

    def _solve(self, items, durations, tag, primary):
        dest=self.root if primary is None else self.root.parent/"plans_secondary"
        worker = _plan_job if primary is None else _tie_job
        print(f"Planning {tag}", flush=True)
        dest.mkdir(parents=True,exist_ok=True)
        results={};pending=[]
        for key,c,rows in items:
            d=np.asarray(durations[rows],float)
            structure = repr((str(key), c.slots, c.case_ids.tolist(),
                c.surgeon.tolist(), c.original.tolist(), c.allowed, c.required_days,
                self.seconds, "paper_v2_primary", C_OVER, C_UNDER,
                schedule.TURNOVER, schedule.RELAX_REQUIRED_DAYS))
            if primary is not None:
                base = primary[key]
                if not base["complete"] or invariant(c):
                    results[key] = dict(base, secondary_status="INVARIANT" if base["complete"] else "PRIMARY_UNRESOLVED")
                    continue
                structure += repr((self.tie, self.secondary_seconds, base["assignment"], base["cost"], base["bound"]))
            signature = sha(structure.encode() + np.ascontiguousarray(d, dtype="<f8").tobytes())
            path = dest / (signature + ".json")

            if path.exists():
                entry=json.loads(path.read_text())
                if entry.get("signature")==signature:
                    results[key]=entry["result"]
                    continue
            job = (key,c,d,self.seconds) if primary is None else (key,c,d,primary[key],self.tie,self.secondary_seconds)
            if primary is None and invariant(c):
                # No optimization or process dispatch, and no need to write
                # a new file for a uniquely determined assignment.
                _, results[key] = _plan_job(job)
            else:
                pending.append((job,path,signature))
        print(tag,":",len(results),"cached,",len(pending),"to solve",flush=True)
        started=time.perf_counter()
        done=0
        def record(result, path, signature):
            nonlocal done
            key, entry = result
            save(path, dict(signature=signature, result=entry))
            results[key] = entry
            done += 1
            if done % 100==0 or done==len(pending):
                print(f"{tag}: {done}/{len(pending)} new plans "
                      f"({time.perf_counter()-started:.1f}s)",flush=True)
        if pending and self.cores==1:
            for job,path,sig in pending:
                record(worker(job), path, sig)
        elif pending:
            def submit(pool):
                futures={pool.submit(worker,job):(path,sig)
                         for job,path,sig in pending}
                for future in as_completed(futures):
                    record(future.result(), *futures[future])
            if self.executor is not None:
                submit(self.executor)
            else:
                with ProcessPoolExecutor(max_workers=self.cores,
                        mp_context=get_context("spawn")) as pool:
                    submit(pool)
        coverage=sum(v["complete"] for v in results.values())
        print(tag,": certified",coverage,"/",len(items),flush=True)
        return results

"""Certified primary-cost weekly scheduling solver.

The mathematical model and realized-cost evaluation live in schedule;
this module strengthens its MILP and certifies deployed assignments.
"""
import math
import time
from dataclasses import dataclass

import numpy as np

from .schedule import (
    CAPACITY, TURNOVER, OVERTIME, _cost, _assignment,
    _feasible_duration, _check_reconstruction,
    evaluate,
)


def mandatory_slots(week):
    """Exactly forced-open physical room-days implied by surgeon-day retention."""
    from .schedule import RELAX_REQUIRED_DAYS
    # A surgeon with exactly one eligible slot necessarily uses that slot
    # even when historical weekday-retention constraints are relaxed.
    forced={int(arcs[0]) for s,arcs in enumerate(week.allowed)
            if len(arcs)==1 and np.any(week.surgeon==s)}
    if not RELAX_REQUIRED_DAYS:
        for s, days in enumerate(week.required_days):
            for day in days:
                eligible=[j for j in week.allowed[s] if week.slots[j][0]==day]
                if len(eligible)==1:
                    forced.add(eligible[0])
    return frozenset(forced)


def _model(week, seconds, threads):
    """Exact original Gurobi MILP with valid extended-formulation strengthening."""
    from .schedule import _model as base_model
    m, x, used, by_room = base_model(week, seconds, threads)
    for i in range(week.n):
        for j in week.allowed[int(week.surgeon[i])]:
            m.addConstr(x[i, j] <= used[j], name=f'open_link_{i}_{j}')
    for j in sorted(mandatory_slots(week)):
        used[j].LB = 1.
    return m, x, used, by_room


def conservation_certificate(week, duration):
    """Sufficient certificate: all slots forced open, original attains convex LB.

    With all K slots forced open, W=sum_i d_i+turnover*(n-K);
    sum_j max(CAPACITY-L_j,0)+OVERTIME*max(L_j-CAPACITY,0)
    >= max(K*CAPACITY-W,0)+OVERTIME*max(W-K*CAPACITY,0).
    A feasible original assignment matching the bound is globally optimal.
    No secondary objective is needed.
    """
    if len(mandatory_slots(week)) != week.k:
        return None
    d = _feasible_duration(week, duration)
    total = float(d.sum()) + TURNOVER*(week.n-week.k)
    excess = total - CAPACITY * week.k
    lb = max(-excess, 0.) + OVERTIME * max(excess, 0.)
    original = float(evaluate(week, week.original, d)['cost'])
    # Absolute numerical tolerance only; never claim a demonstrably
    # non-optimal original schedule is an exact certificate.
    numeric = 1e-9 * max(1., abs(lb), abs(original))
    if original + numeric < lb:
        raise AssertionError('Conservation lower bound exceeds feasible cost')
    if original > lb + numeric:
        return None
    return dict(assignment=list(map(int, week.original)),
                value=original, bound=min(original,lb))


@dataclass
class ScheduleResult:
    """Primary optimization audit trail."""
    assignment: list | None
    value: float | None
    bound: float | None
    complete: bool
    status: str
    seconds: float
    primary_complete: bool = False
    primary_seconds: float = 0.
    primary_status: str = ""
    primary_gurobi_seed: int | None = None
    primary_configuration: str = ""
    primary_attempts: tuple = ()


def solve_week(week, duration, *, seconds=120., threads=1):
    """Return a certified primary optimum, with no secondary objective.

    The fixed portfolio of solver settings, single-threaded by default,
    is independent of actual durations. Multiple optima are allowed.
    """
    from gurobipy import GRB
    if not math.isfinite(seconds) or seconds <= 0 or threads < 1:
        raise ValueError("Invalid time budget or thread count")
    d = _feasible_duration(week, duration)
    week.validate()
    start = time.monotonic()
    if all(len(week.allowed[int(s)]) == 1 for s in week.surgeon):
        z = list(map(int, week.original))
        value = evaluate(week, z, d)["cost"]
        return ScheduleResult(z, value, value, True, "ANALYTIC_UNIQUE", 0.,
                              primary_complete=True, primary_status="ANALYTIC_UNIQUE")

    cert = conservation_certificate(week, d)
    if cert is not None:
        elapsed = time.monotonic()-start
        return ScheduleResult(cert["assignment"], cert["value"], cert["bound"],
                              True, "OPTIMAL_PRIMARY", elapsed, primary_complete=True,
                              primary_seconds=elapsed, primary_status="ANALYTIC_CONSERVATION",
                              primary_configuration="analytic")

    m, x, used, by_room = _model(week, seconds, threads)
    attempts = []
    best_bound = best_cost = best_z = None
    primary_status = "NO_TIME"
    config_name = ""
    config_seed = None
    complete = False
    try:
        m.setObjective(_cost(m, x, used, by_room, d, name="plan"), GRB.MINIMIZE)
        configs = (("default-0",0,0,-1,-1),
                   ("focused-11",11,3,2,2),
                   ("default-41",41,0,-1,-1),
                   ("focused-73",73,3,2,2))
        for idx, (name, seed, focus, cuts, symmetry) in enumerate(configs):
            remaining = seconds-(time.monotonic()-start)
            if remaining <= .005:
                break
            budget = (min(45., remaining*.30) if idx == 0
                      else min(60., remaining*.45) if idx == 1
                      else remaining*.50 if idx == 2 else remaining)
            if idx:
                m.reset()
            m.Params.Seed = seed
            m.Params.MIPFocus = focus
            m.Params.Cuts = cuts
            m.Params.Symmetry = symmetry
            m.Params.ConcurrentMIP = 2 if idx and threads >= 2 else 1
            m.Params.TimeLimit = max(.001, budget)
            m.optimize()
            primary_status = str(m.Status)
            attempts.append(dict(configuration=name, gurobi_seed=seed,
                                 status=primary_status, seconds=float(m.Runtime)))
            if m.SolCount:
                z = _assignment(week, x)
                checked = _check_reconstruction(m.ObjVal, evaluate(week,z,d)["cost"])
                if best_cost is None or checked < best_cost:
                    best_z, best_cost = z, checked
            if m.Status in (GRB.OPTIMAL, GRB.TIME_LIMIT, GRB.SUBOPTIMAL):
                bound = float(m.ObjBound)
                if math.isfinite(bound):
                    best_bound = bound if best_bound is None else max(best_bound, bound)
            if m.Status == GRB.OPTIMAL and m.SolCount:
                complete = True
                primary_status = "OPTIMAL"
                config_name, config_seed = name, seed
                break
        if best_bound is not None and best_cost is not None:
            best_bound = min(best_bound, best_cost)
        elapsed = time.monotonic()-start
        return ScheduleResult(best_z, best_cost, best_bound, complete,
                              "OPTIMAL_PRIMARY" if complete else "PRIMARY_UNRESOLVED",
                              elapsed, primary_complete=complete, primary_seconds=elapsed,
                              primary_status=primary_status, primary_gurobi_seed=config_seed,
                              primary_configuration=config_name, primary_attempts=tuple(attempts))
    finally:
        m.dispose()


TIE_RULES = ("T0", "T1", "T2", "T3")


def invariant(week):
    """Every case has one eligible room: the assignment cannot change."""
    return all(len(week.allowed[int(s)]) == 1 for s in week.surgeon)


def break_tie(week, duration, primary, rule, seconds):
    """Time-limited secondary solve; retain the certified primary incumbent on failure.

    The returned primary bound is unchanged. The secondary optimum is not required.
    Actual durations are never used.
    """
    import hashlib
    import gurobipy as gp
    from gurobipy import GRB
    if rule not in TIE_RULES[1:] or seconds <= 0:
        raise ValueError("Invalid secondary rule or budget")
    started = time.monotonic()
    d = _feasible_duration(week, duration)
    original = primary["assignment"]
    tolerance = min(1e-6, 1e-9 * max(1., abs(primary["cost"])))
    weights = {(i,j): int.from_bytes(hashlib.sha256(
        f"{int(week.case_ids[i])}:{j}".encode()).digest()[:4], "big") / 2**32
        for i in range(week.n) for j in week.allowed[int(week.surgeon[i])]} if rule == "T1" else {}
    def score(z):
        if rule == "T1":
            return sum(weights[i,j] for i,j in enumerate(z))
        from .schedule import loads
        load = loads(week, z, d)
        return float(load.max() if rule == "T2" else load @ load)

    before = score(original)
    result = dict(primary, tie=rule, primary_cost=primary["cost"], secondary_before=before,
                  secondary_after=before, secondary_status="SKIPPED",
                  secondary_seconds=0., secondary_accepted=False,
                  primary_cost_increase=0.)
    if not primary["complete"] or invariant(week):
        return result
    m = None
    try:
        m,x,used,by_room = _model(week, seconds, 1)
        cost = _cost(m,x,used,by_room,d,name="plan")
        m.addConstr(cost <= primary["cost"] + tolerance)
        for i in range(week.n):
            for j in week.allowed[int(week.surgeon[i])]:
                x[i,j].Start = float(j == original[i])
        for j in range(week.k):
            used[j].Start = float(j in original)
        if rule == "T1":
            objective = gp.quicksum(weights[i,j]*x[i,j] for i,j in weights)
        else:
            load = [gp.quicksum((float(d[i])+TURNOVER)*x[i,j] for i in cases)
                    - TURNOVER*used[j] for j,cases in enumerate(by_room)]
            if rule == "T2":
                objective = m.addVar(lb=0., name="peak")
                for v in load:
                    m.addConstr(objective >= v)
            else:
                objective = gp.quicksum(v*v for v in load)
        m.setObjective(objective, GRB.MINIMIZE)
        remaining = seconds - (time.monotonic()-started)
        if remaining > 0.001:
            m.Params.TimeLimit = remaining
            m.optimize()
            result["secondary_status"] = str(m.Status)
            if m.SolCount:
                z = _assignment(week,x)
                value = evaluate(week,z,d)["cost"]
                after = score(z)
                if value <= primary["cost"] + tolerance and after < before - 1e-9:
                    from .schedule import loads
                    room_loads = loads(week,z,d)
                    result.update(assignment=z, cost=value, bound=min(primary["bound"],value),
                                  max_predicted_load=float(room_loads.max()),
                                  squared_loads=float(room_loads @ room_loads),
                                  empty_roster_rooms=int((room_loads==0.).sum()),
                                  secondary_after=after, secondary_accepted=True,
                                  primary_cost_increase=value-primary["cost"])
        else:
            result["secondary_status"] = "SETUP_BUDGET"
    except gp.GurobiError as exc:
        result["secondary_status"] = f"GUROBI_{exc.errno}"
    finally:
        if m is not None:
            m.dispose()
        result["secondary_seconds"] = time.monotonic()-started
    return result

"""Shared scheduling model and schedule evaluation.

No opening, deferral, or sequencing. Gurobi is imported only when solving.
The primary scheduling objective is never contaminated with realized durations.
"""
import numpy as np

from .instances import Week

CAPACITY = 480.
from .costs import C_OVER as OVERTIME


def loads(week: Week, assignment, durations):
    d = np.asarray(durations, float)
    a = np.asarray(assignment, int)
    if d.shape != (week.n,) or a.shape != (week.n,):
        raise ValueError("Assignment and duration lengths must match the component")
    if not np.isfinite(d).all() or (d <= 0).any():
        raise ValueError("Durations must be positive and finite")
    if any(not 0 <= int(j) < week.k or int(j) not in week.allowed[int(week.surgeon[i])]
           for i, j in enumerate(a)):
        raise ValueError("Ineligible case-to-room assignment")
    return np.bincount(a,weights=d,minlength=week.k)


def evaluate(week: Week, assignment, durations):
    room_load = loads(week, assignment, durations)
    overtime = np.maximum(room_load - CAPACITY, 0.)
    idle = np.maximum(CAPACITY - room_load, 0.)
    return {
        "cost": float(idle.sum() + OVERTIME * overtime.sum()),
        "idle": float(idle.sum()), "overtime": float(overtime.sum()),
    }


def _check_reconstruction(solver_value, reconstructed):
    scale = max(1., abs(float(solver_value)), abs(float(reconstructed)))
    delta = abs(float(solver_value) - float(reconstructed))
    allowance = min(.1, max(.002, 2e-6 * scale))
    if not np.isfinite(delta) or delta > allowance:
        raise AssertionError(
            f"Gurobi cost does not match recomputed schedule: "
            f"{solver_value} vs {reconstructed} (difference {delta})")
    return float(reconstructed)


def _model(week, seconds, threads):
    import gurobipy as gp
    from gurobipy import GRB

    m = gp.Model("weekly_" + week.group.replace("-", "_"))
    m.Params.OutputFlag = 0
    m.Params.Threads = threads
    m.Params.Seed = 0
    m.Params.MIPGap = 0
    m.Params.MIPGapAbs = 0
    m.Params.FeasibilityTol = 1e-9
    m.Params.IntFeasTol = 1e-9
    m.Params.OptimalityTol = 1e-9
    m.Params.TimeLimit = max(.001, seconds)

    arcs = [(i, j) for i in range(week.n)
            for j in week.allowed[int(week.surgeon[i])]]
    x = m.addVars(arcs, vtype=GRB.BINARY, name="x")
    for i in range(week.n):
        m.addConstr(gp.quicksum(x[i, j] for j in week.allowed[int(week.surgeon[i])]) == 1)
    by_room = [[] for _ in week.slots]
    for i, j in arcs:
        by_room[j].append(i)
    used = m.addVars(week.k, vtype=GRB.BINARY, name="used")
    for j, cases in enumerate(by_room):
        count = gp.quicksum(x[i, j] for i in cases)
        m.addConstr(count >= used[j])
        m.addConstr(count <= len(cases) * used[j])
    for i in range(week.n):
        x[i, int(week.original[i])].Start = 1.
    return m, x, used, by_room


def _cost(m, x, used, by_room, duration, *, name):
    """J=480K-sum(d)+(1+OVERTIME)*sum(OT).

    Minimization tightens the overtime epigraph.
    """
    import gurobipy as gp

    d = np.asarray(duration, float)
    overtime = []
    for j, cases in enumerate(by_room):
        excess=gp.quicksum(float(d[i])*x[i,j] for i in cases)-CAPACITY
        ub=max(0.,sum(float(d[i]) for i in cases)-CAPACITY)
        ot = m.addVar(lb=0., ub=ub, name=f"{name}_overtime_{j}")
        m.addConstr(ot >= excess)
        overtime.append(ot)
    return (CAPACITY*len(by_room)-float(d.sum())
            +(OVERTIME+1.)*gp.quicksum(overtime))


def _assignment(week, x):
    return [next(j for j in week.allowed[int(week.surgeon[i])] if x[i, j].X > .5)
            for i in range(week.n)]


def _feasible_duration(week, duration):
    d = np.asarray(duration, float)
    if d.shape != (week.n,) or not np.isfinite(d).all() or (d <= 0).any():
        raise ValueError("Duration array must contain one positive finite entry per case")
    return d

"""Exact DC objectives for response-aware and decision-aware learning."""

from __future__ import annotations
import json
import time
from pathlib import Path
from . import schedule as _planner

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from .costs import C_OVER, C_UNDER, KAPPA
CAPACITY = 480.
TURNOVER = _planner.TURNOVER  # Set consistently by policy_runner startup.


def response(display, alpha=.8, h=30., rho=1.):
    """Three-regime signed response to a frozen displayed correction."""
    display = np.asarray(display, float)
    if not np.isfinite(display).all() or not 0 <= alpha <= 1 or h <= 0 or rho < alpha:
        raise ValueError("Invalid response or displayed correction")
    size = np.abs(display)
    return np.sign(display) * np.minimum(alpha * size,
                                        np.maximum(rho * h - (rho - alpha) * size, 0.))


def accuracy_display(booked, raw):
    """Behavior-blind recommendation with only a positivity bound."""
    return np.maximum(1. - np.asarray(booked, float), raw)


def perfect_display(booked, actual, alpha, h):
    return ResponseDC(booked, alpha, h).display((actual - booked) / alpha)


class ResponseDC:
    """DC representation of a positive, credibility-capped display."""
    def __init__(self, booked, alpha=.8, h=30.):
        self.booked = np.asarray(booked, float)
        if (self.booked.ndim != 1 or not np.isfinite(self.booked).all()
                or np.any(self.booked < 1) or not 0 < alpha <= 1 or h <= 0):
            raise ValueError("Invalid nominal response")
        self.alpha, self.h = float(alpha), float(h)
        self.lo = np.maximum(-h, 1. - self.booked)
        self.hi = np.full_like(self.booked, h)
        self.knots = np.column_stack([self.lo, self.hi])
        self.positive = np.column_stack([np.full_like(self.lo, alpha), np.zeros_like(self.lo)])
        self.negative = np.column_stack([np.zeros_like(self.lo), np.full_like(self.lo, alpha)])
        self.offset = alpha * self.lo

    def parts(self, raw):
        raw = np.asarray(raw, float)
        if raw.shape != self.booked.shape:
            raise ValueError("Advice scores do not match case array")
        hinge = np.maximum(raw[:, None] - self.knots, 0.)
        active = (raw[:, None] > self.knots).astype(float)
        active += .5 * (raw[:, None] == self.knots)
        return (self.offset + (hinge * self.positive).sum(axis=1),
                (hinge * self.negative).sum(axis=1),
                (active * self.positive).sum(axis=1),
                (active * self.negative).sum(axis=1))

    def display(self, raw):
        return np.clip(raw, self.lo, self.hi)

    def correction(self, raw):
        return self.alpha * self.display(raw)

    def reviewed(self, raw):
        return self.booked + self.correction(raw)

    def verify(self, raw):
        P, N, _, _ = self.parts(raw)
        np.testing.assert_allclose(P - N, self.correction(raw), rtol=0, atol=1e-8)

def room_matrix(items, plans, n_cases, active=None):
    """All roster blocks, INCLUDING UNUSED 480-minute blocks."""
    rr=[];cc=[];counts=[]
    for key,c,rows in items:
        z=np.asarray(plans[key],int)
        rows=np.asarray(rows,int)
        from surgery.schedule import loads
        loads(c,z,c.booked) # inspect eligibility and required day retention
        if len(rows)!=c.n:
            raise AssertionError("Component rows incomplete")
        for j in range(c.k):
            ix=rows[z==j]
            rr.extend([len(counts)]*len(ix))
            cc.extend(ix.tolist())
            counts.append(len(ix))
    expected = set(range(n_cases)) if active is None else set(np.flatnonzero(active))
    if len(cc) != len(expected) or set(cc) != expected:
        raise AssertionError("Every active case must appear exactly once")
    S=sparse.csr_matrix((np.ones(len(cc)),(rr,cc)),
                        shape=(len(counts),n_cases))
    return S,np.asarray(counts,int)


class DCObjective:
    """Exact per-week DC losses: post-review MAE or normalized VF majorizer.

    VF drops the realized-duration-dependent constant from the normalized
    cost bound; its core loss is planned overtime plus underestimation.
    """
    def __init__(self, booked, X, base, response_map, *,
                 mode, actual, weeks, rooms=None, lam=0.,
                 penalize=None, accuracy_mu=0.):
        self.booked = np.asarray(booked, float)
        self.X = np.asarray(X, float)
        self.base = np.asarray(base, float)
        self.actual = np.asarray(actual, float)
        self.map, self.mode, self.rooms = response_map, mode, rooms
        self.n, self.p = self.X.shape
        self.weeks = int(weeks)
        self.lam, self.accuracy_mu = float(lam), float(accuracy_mu)
        self.penalize = (np.r_[0., np.ones(self.p - 1)] if penalize is None
                         else np.asarray(penalize, float))
        if mode not in ("POST", "VF") or self.weeks < 1 or min(lam, accuracy_mu) < 0:
            raise ValueError("Invalid training objective")
        if any(a.shape != (self.n,) for a in (self.booked, self.base, self.actual)):
            raise ValueError("Case arrays must match design")
        if mode == "VF" and (rooms is None or rooms.shape[1] != self.n):
            raise ValueError("VF requires fixed physical-room assignments")
        self.active = (np.asarray(rooms.sum(axis=0)).ravel() if mode == "VF"
                       else np.ones(self.n))
        if not np.isin(self.active, [0., 1.]).all():
            raise ValueError("Active cases must be assigned exactly once")

    def parts(self, w):
        P, N, Pp, Np = self.map.parts(self.base + self.X @ w)
        e = self.actual - self.booked
        A = np.maximum(e + N, P)
        a = np.where(P > e + N, 1., np.where(P < e + N, 0., .5))
        H = (P + N).sum()
        hraw = Pp + Np
        if self.mode == "POST":
            G = 2. * A.sum() - e.sum()
            dp, dn = 2. * a * Pp, 2. * (1. - a) * Np
        else:
            S = self.rooms
            offset = S @ self.booked - CAPACITY
            sp, sn = S @ P, S @ N
            O = np.maximum(offset + sp, sn)
            o = np.where(offset + sp > sn, 1., np.where(offset + sp < sn, 0., .5))
            active = self.active
            H = ((P + N)*active).sum()
            hraw = (Pp + Np)*active
            G = active @ A + O.sum()
            dp = (active*a + np.asarray(S.T @ o).ravel()) * Pp
            dn = (active*(1. - a) + np.asarray(S.T @ (1. - o)).ravel()) * Np
        if self.accuracy_mu:
            alpha = self.map.alpha
            showP, showN = P / alpha, N / alpha
            display_A = np.maximum(e + showN, showP)
            a = np.where(showP > e + showN, 1., np.where(showP < e + showN, 0., .5))
            G += self.accuracy_mu * (2. * display_A.sum() - e.sum())
            H += self.accuracy_mu * (showP + showN).sum()
            dp += self.accuracy_mu * 2. * a * Pp / alpha
            dn += self.accuracy_mu * 2. * (1. - a) * Np / alpha
            hraw += self.accuracy_mu * (Pp + Np) / alpha
        return (float(G / self.weeks + self.lam * np.dot(self.penalize, np.abs(w))),
                float(H / self.weeks),
                self.X.T @ (dp + dn) / self.weeks + self.lam * self.penalize * np.sign(w),
                self.X.T @ hraw / self.weeks)

    def value(self, w):
        G, H, _, _ = self.parts(w)
        return float(G - H)

def planned_cost_fast(week, assignment, durations):
    """Vectorized primary cost for a previously validated assignment.

    No surgeon-day diagnostics or eligibility loops on each re-score:
    loads() validates once when a schedule enters the library.
    Unused staffed room-day idle and configured turnover are both included.
    """
    z=np.asarray(assignment,dtype=int)
    d=np.asarray(durations,dtype=float)
    counts=np.bincount(z,minlength=week.k)
    room_load=(np.bincount(z,weights=d+TURNOVER,minlength=week.k)
               -TURNOVER*(counts>0))
    return float((C_OVER*np.maximum(room_load-CAPACITY,0.)
                  +C_UNDER*np.maximum(CAPACITY-room_load,0.)).sum())




def _save(path,payload):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False))
    tmp.replace(path)


class ConvexEpigraphQP:
    """Reusable exact convex epigraph QP for POST and fixed VF."""

    def __init__(self, objective, lower, upper):
        import gurobipy as gp
        from gurobipy import GRB
        if objective.mode not in ("POST","VF"):
            raise ValueError("Exact QP requires a supported DC mode")
        self.GRB=GRB
        self.objective=objective
        m=gp.Model("pdca_exact_epigraph")
        m.Params.OutputFlag=0
        self.model=m
        n,p=objective.n,objective.p
        self.w=m.addMVar(p,lb=lower,ub=upper,name="weights")
        raw=m.addMVar(n,lb=-GRB.INFINITY,name="raw_case_score")
        m.addConstr(raw == sparse.csr_matrix(objective.X) @ self.w + objective.base,
                    name="raw_from_features")
        P=0. * raw + objective.map.offset
        N=0. * raw
        # Sparse per-hinge embedding avoids artificial constraints on absent
        # case-specific floor breakpoints and uses no response binaries.
        for j in range(objective.map.knots.shape[1]):
            wp=objective.map.positive[:,j]
            wn=objective.map.negative[:,j]
            active=np.flatnonzero((wp+wn)>0.)
            if not len(active):
                continue
            hinge=m.addMVar(len(active),lb=0.,name=f"hinge_{j}")
            m.addConstr(hinge >= raw[active]-objective.map.knots[active,j],
                        name=f"hinge_lower_{j}")
            rows=active
            columns=np.arange(len(active))
            shape=(n,len(active))
            if np.any(wp[active]):
                plus=sparse.csr_matrix((wp[active],(rows,columns)),shape=shape)
                P=P+plus@hinge
            if np.any(wn[active]):
                minus=sparse.csr_matrix((wn[active],(rows,columns)),shape=shape)
                N=N+minus@hinge
        A=m.addMVar(n,lb=-GRB.INFINITY,name="case_envelope")
        e=objective.actual-objective.booked
        m.addConstr(A >= P, name="case_P")
        m.addConstr(A >= e+N, name="case_e_plus_N")

        if objective.accuracy_mu:
            a=objective.map.alpha
            B=m.addMVar(n,lb=-GRB.INFINITY,name="display_accuracy_envelope")
            m.addConstr(B>=P/a,name="display_accuracy_plus")
            m.addConstr(B>=e+N/a,name="display_accuracy_minus")
        O_sum = 0.
        if objective.mode=="VF" and objective.rooms.shape[0]:
            S=objective.rooms
            offset = S @ objective.booked - CAPACITY
            sp, sn = S @ P, S @ N
            O = m.addMVar(S.shape[0], lb=-GRB.INFINITY, name="overtime_dc")
            m.addConstr(O >= offset + sp, name="overtime_P")
            m.addConstr(O >= sn, name="overtime_N")
            O_sum = O.sum()

        absw=m.addMVar(p,lb=0.,name="abs_coeff")
        m.addConstr(absw>=self.w)
        m.addConstr(absw>=-self.w)
        if objective.mode == "POST":
            self.base_G = (2. * A.sum() - float(e.sum())) / objective.weeks
        else:
            self.base_G = (objective.active @ A + O_sum) / objective.weeks
        self.base_G += objective.lam * (objective.penalize @ absw)

        if objective.accuracy_mu:
            self.base_G+=objective.accuracy_mu*(
                2.*B.sum()-float(e.sum()))/objective.weeks

    def solve(self, center, gradient, prox):
        center=np.asarray(center,float)
        m=self.model
        w=self.w
        m.setObjective(self.base_G-gradient@w
                 +(.5*prox)*((w-center)@(w-center)),
                 self.GRB.MINIMIZE)
        w.Start=center
        m.optimize()
        if not m.SolCount:
            return center,dict(status="EXACT_QP_NO_SOLUTION",
                               certified=False,trace=[],solver_status=int(m.Status))
        candidate=np.asarray(w.X,float)
        ok=m.Status==self.GRB.OPTIMAL
        return candidate,dict(status="EXACT_QP_OPTIMAL" if ok else "EXACT_QP_FEASIBLE",
                              certified=bool(ok),trace=[],
                              solver_status=int(m.Status),
                              objective=float(m.ObjVal))

    def close(self):
        self.model.dispose()


def _solve_qp_cuts(objective, center, h_gradient, lower, upper, prox,
                   *, max_cuts=60, tolerance=1e-5, backend="gurobi"):
    """Solve convex pDCA master using supporting cuts for G, not all case hinges.

    A Gurobi QP solves each finite-cut master globally. The remaining
    G(candidate)-master_epigraph gap bounds optimization error of the
    convex majorizer. 'scipy' is for smoke tests, not solver certification.
    """
    center = np.asarray(center, float)
    cuts = []
    point = center.copy()
    G0, _, grad0, _ = objective.parts(point)
    cuts.append((point.copy(), G0, grad0.copy()))
    certified = backend == "gurobi"
    trace = []
    if backend not in ("gurobi", "scipy"):
        raise ValueError("Unknown bundle backend")
    if backend == "gurobi":
        try:
            import gurobipy as gp
            from gurobipy import GRB
        except ImportError as exc:
            raise RuntimeError("Production pDCA requires Gurobi; use --backend scipy for a non-certified smoke test") from exc
        model = gp.Model("convex_dc_bundle")
        model.Params.OutputFlag = 0
        model.Params.MIPGap = 0
        variables = model.addMVar(len(center), lb=lower, ub=upper, name="w")
        epi = model.addVar(lb=-GRB.INFINITY, name="G_epi")
        model.setObjective(epi - h_gradient @ variables +
            prox / 2.0 * ((variables - center) @ (variables - center)), GRB.MINIMIZE)
        def add_cut(v, g, grad):
            model.addConstr(epi >= g + grad @ (variables - v))
    else:
        from scipy.optimize import minimize
        def add_cut(v, g, grad):
            return None
    try:
        for j in range(max_cuts):
            v, g, grad = cuts[-1]
            add_cut(v, g, grad)
            if backend == "gurobi":
                variables.Start = point
                model.optimize()
                if model.Status != GRB.OPTIMAL:
                    return point, dict(status="MASTER_UNCERTIFIED", trace=trace, certified=False)
                point = np.asarray(variables.X, float)
                supporting = float(epi.X)
            else:
                start = np.r_[point, max(g0 + np.dot(gi, point-vi) for vi,g0,gi in cuts)]
                def fun(x):
                    w, t = x[:-1], x[-1]
                    return t - h_gradient @ w + prox / 2 * np.square(w-center).sum()
                def jac(x):
                    return np.r_[-h_gradient + prox * (x[:-1]-center), 1.]
                constraints = [{"type":"ineq",
                    "fun":lambda x,vi=vi,g0=g0,gi=gi: x[-1]-g0-gi@(x[:-1]-vi),
                    "jac":lambda x,vi=vi,g0=g0,gi=gi: np.r_[-gi,1.]}
                    for vi,g0,gi in cuts]
                ans = minimize(fun, start, jac=jac, bounds=list(zip(lower,upper))+[(None,None)],
                               constraints=constraints, method="SLSQP",
                               options={"maxiter":300,"ftol":1e-10})
                if not ans.success or not np.isfinite(ans.fun):
                    return point, dict(status="SCIPY_MASTER_FAILED", message=ans.message,
                                       trace=trace, certified=False)
                point = np.asarray(ans.x[:-1], float)
                supporting = float(ans.x[-1])
            G, _, grad, _ = objective.parts(point)
            gap = max(0., G - supporting)
            trace.append(dict(iteration=j+1, gap=float(gap)))
            if gap <= tolerance * max(1., abs(G)):
                return point, dict(status="INNER_CONVERGED", trace=trace,
                                   certified=certified, gap=float(gap))
            cuts.append((point.copy(), G, grad.copy()))
        return point, dict(status="INNER_CUT_CAP", trace=trace, certified=False,
                           gap=trace[-1]["gap"])
    finally:
        if backend == "gurobi":
            model.dispose()


def pdca(objective, start, *, radius=64., outer=25, prox=1e-3,
         max_cuts=60, tolerance=1e-5, backend="gurobi",
         progress_label=None, progress_path=None):
    """Proximal DCA with exact Gurobi epigraph QPs and verified descent."""
    x=np.asarray(start,float).copy()
    radius=float(radius)
    if radius<=0 or outer<1 or prox<0:
        raise ValueError("Invalid pDCA settings")
    lower=np.full(len(x),-radius)
    upper=np.full(len(x),radius)
    if np.any(x<lower) or np.any(x>upper):
        raise ValueError("Initial coefficients outside their bounds")
    history=[]
    started=time.perf_counter()
    reason="ITERATION_CAP"
    if progress_label:
        print(f"{progress_label} pDCA: setting up optimizer "
              f"(maximum {outer} steps)",flush=True)
    solver=(ConvexEpigraphQP(objective,lower,upper)
            if objective.mode in ("POST","VF") and backend=="gurobi" else None)
    if progress_label:
        print(f"{progress_label} pDCA: optimizer ready after "
              f"{time.perf_counter()-started:.1f}s",flush=True)
    try:
        for k in range(outer):
            g,h,_,hg=objective.parts(x)
            old=g-h
            if solver is not None:
                trial,inner=solver.solve(x,hg,prox)
            else:
                trial,inner=_solve_qp_cuts(
                    objective,x,hg,lower,upper,prox,
                    max_cuts=max_cuts,tolerance=tolerance,backend=backend)
            value=objective.value(trial)
            improved=bool(np.isfinite(value)
                     and value<old-1e-8*max(1.,abs(old)))
            history.append(dict(
                iteration=k+1,before=float(old),after=float(value),
                accepted=improved,
                step_l2=float(np.linalg.norm(trial-x)),
                proximal_parameter=float(prox),
                inner_status=inner["status"],
                inner_certified=inner["certified"],
                inner_gap=inner.get("gap"),
                cuts=len(inner["trace"])))
            row=history[-1]
            row["elapsed_seconds"]=round(time.perf_counter()-started,3)
            if progress_label:
                print(f"{progress_label} pDCA {k+1}/{outer}: "
                      f"objective {old:.6f} -> {value:.6f}; "
                      f"{'accepted' if improved else 'not accepted'}; "
                      f"{inner['status']}; "
                      f"elapsed {row['elapsed_seconds']:.1f}s",flush=True)
            if progress_path is not None:
                path=Path(progress_path)
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open("a") as stream:
                    stream.write(json.dumps(dict(**row,
                        weights=(trial if improved else x).tolist()))+"\n")
            if not improved:
                reason="NO_VERIFIED_DESCENT"
                break
            x=np.asarray(trial,float)
            # This is an objective-based stop, not a solver cut-cap gate.
            if old-value < 1e-6*max(1.,abs(old)):
                reason="RELATIVE_IMPROVEMENT"
                break
    finally:
        if solver is not None:
            solver.close()
    return dict(weights=x.tolist(),objective=objective.value(x),
                status=reason,iterations=history,backend=backend)



def mm_vf(items, booked, X, response_map, actual, *, start, root, lam,
          iterations=30, radius=100., pdca_steps=50, max_cuts=80,
          backend="gurobi", solve_plans, accuracy_mu=0., exclude_invariant=False):
    """Direct MM: accept only improvements exceeding the normalized planner gap."""
    weeks = len({str(c.monday) for _, c, _ in items})
    from .solver import invariant
    active_items = [item for item in items if not exclude_invariant or not invariant(item[1])]
    active = np.zeros(len(booked), dtype=bool)
    for _, _, rows in active_items:
        active[rows] = True
    root = Path(root)
    status = root / "vf_direct_progress.json"
    theta = np.asarray(start, float)
    if theta.shape != (X.shape[1],) or not np.isfinite(theta).all() or np.any(np.abs(theta) > radius):
        raise ValueError("Invalid initial coefficients")
    state = json.loads(status.read_text()) if status.exists() else dict(
        theta=theta.tolist(), history=[], status="RUNNING")
    theta = np.asarray(state["theta"], float)
    if state["status"] != "RUNNING":
        return state
    for outer in range(len(state["history"]), iterations):
        tick = time.perf_counter()
        d = response_map.reviewed(X @ theta)
        candidates = solve_plans(active_items, d, outer) if active_items else {}
        selected, gap, planned, realized = {}, 0., 0., 0.
        certified = 0
        from .schedule import loads
        for key, c, rows in active_items:
            candidate = candidates[key]
            z = candidate["assignment"]
            loads(c, z, d[rows])
            primal = planned_cost_fast(c, z, d[rows])
            bound = float(candidate["bound"])
            if not np.isfinite(bound) or bound > primal + 1e-5:
                raise ValueError("Invalid planner lower bound")
            gap += max(0., primal - max(0., bound))
            planned += np.maximum(loads(c, z, d[rows]) - CAPACITY, 0.).sum()
            realized += np.maximum(loads(c, z, c.actual) - CAPACITY, 0.).sum()
            selected[key] = z
            certified += int(candidate.get("complete",False))
        gap /= KAPPA * weeks
        S, _ = room_matrix(active_items, selected, len(booked), active)
        objective = DCObjective(booked, X, np.zeros_like(booked), response_map,
                                mode="VF", actual=actual, weeks=weeks, rooms=S,
                                lam=lam, accuracy_mu=accuracy_mu)
        before = objective.value(theta)
        fitted = pdca(objective, theta, radius=radius, outer=pdca_steps,
                      max_cuts=max_cuts, tolerance=1e-7, backend=backend)
        trial = np.asarray(fitted["weights"], float)
        after = objective.value(trial)
        decrease = before - after
        accepted = bool(decrease > gap + 1e-8 * max(1., abs(before)))
        shown_error = actual - booked - response_map.display(X @ theta)
        error = actual - d
        row = dict(outer=outer+1, weights=theta.tolist(), majorizer_before=before,
                   majorizer_after=after, majorizer_decrease=decrease,
                   certified_planner_gap=gap, accepted=accepted,
                   guaranteed_penalized_objective_decrease_lower_bound=decrease-gap,
                   guaranteed_exact_vf_decrease_lower_bound=(decrease-gap
                       -lam*(np.abs(theta[1:]).sum()-np.abs(trial[1:]).sum())
                       -accuracy_mu*(np.abs(shown_error).sum()-np.abs(actual-booked-response_map.display(X @ trial)).sum())/weeks),
                   active_cases=int(active.sum()), active_components=len(active_items),
                   certified_components=certified,
                   planned_overtime=float(planned), realized_overtime=float(realized),
                   underestimation=float(np.maximum(error[active], 0.).sum()),
                   all_underestimation=float(np.maximum(error, 0.).sum()),
                   displayed_disturbance=float(np.abs(response_map.display(X @ theta)).mean()),
                   implemented_disturbance=float(np.abs(d-booked).mean()),
                   overestimation=float(np.maximum(-error, 0.).sum()),
                   displayed_mae=float(np.abs(shown_error).mean()),
                   post_review_mae=float(np.abs(error).mean()),
                   lambda_penalty=float(lam*np.abs(theta[1:]).sum()),
                   mu_penalty=float(accuracy_mu*np.abs(shown_error).sum()/weeks),
                   pdca_status=fitted["status"], inner=fitted["iterations"],
                   elapsed_seconds=time.perf_counter()-tick)
        state["history"].append(row)
        if accepted:
            theta = trial
            state["theta"] = theta.tolist()
        if not accepted:
            state["status"] = "NO_CONFIRMED_IMPROVEMENT"
        elif decrease / max(1., abs(before)) < 1e-6:
            state["status"] = "RELATIVE_IMPROVEMENT"
        elif outer + 1 == iterations:
            state["status"] = "OUTER_ITERATION_CAP"
        _save(status, state)
        print(f"VF {outer+1}/{iterations}: {before:.6f} -> {after:.6f}; gap={gap:.6g}; accepted={accepted}", flush=True)
        if state["status"] != "RUNNING":
            break
    return state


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

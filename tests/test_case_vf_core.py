"""Exact response, DC, LAD, and direct-MM mathematical regression tests."""
import numpy as np
import pytest
from scipy import sparse
from surgery.learning import (C_OVER, C_UNDER, KAPPA, ResponseDC, DCObjective,
    response, pdca, room_matrix, mm_vf, accuracy_display, perfect_display)


def toy_week():
    from surgery.weekly_data import Week
    return Week("TGH","2012-01-02",((0,"OR1"),(0,"OR2")),
        np.array([101,102,103]),("S1",),
        np.zeros(3,dtype=int),np.zeros(3,dtype=int),
        ((0,1),),((0,),),
        np.array([190.,180.,160.]),np.array([195.,175.,170.]),()).validate()


def test_three_regime_response_not_inverse_clip():
    u=np.array([0.,20.,30.,60.,150.,180.,-30.,-60.,-150.])
    got=response(u)
    assert np.allclose(got,[0,16,24,18,0,0,-24,-18,0])
    assert np.sign(response(-60.))==-1.


@pytest.mark.parametrize("backend",["scipy","gurobi"])
def test_case_pdca_exact_objective_descent(backend):
    if backend=="gurobi":
        gp=pytest.importorskip("gurobipy")
        try:
            model=gp.Model();model.Params.OutputFlag=0
            x=model.addVar(lb=0,ub=1)
            model.setObjective(x*x);model.optimize();model.dispose()
        except gp.GurobiError:
            pytest.skip("No Gurobi license")
    b=np.array([120.,100.,40.,15.])
    a=np.array([107.,111.,45.,12.])
    X=np.array([[1.,0.],[1.,1.],[1.,-1.],[1.,2.]])
    m=ResponseDC(b,.8,30.)
    obj=DCObjective(b,X,np.zeros(len(b)),m,mode="POST",
                    actual=a,weeks=1,lam=.001,
                    penalize=np.array([0.,1.]))
    start=np.zeros(2)
    out=pdca(obj,start,radius=50.,outer=4,max_cuts=35,backend=backend)
    assert obj.value(out["weights"]) <= obj.value(start)+1e-7
    assert all(not row["accepted"] or row["after"] < row["before"]
               for row in out["iterations"])


def test_case_is_exactly_vf_at_zero_increment_for_all_cases():
    b=np.array([1.,2.,15.,50.,120.])
    c=ResponseDC(b,.8,30.)
    base=np.array([-180.,-40.,35.,85.,30.])
    H=np.random.default_rng(19).normal(size=(5,5))
    zero=np.zeros(5)
    assert np.array_equal(c.reviewed(base),c.reviewed(base+H@zero))
    c.verify(base)
    assert np.allclose(
        b+response(c.display(base)),c.reviewed(base),atol=1e-8)


def test_exact_case_qp_matches_convex_majorizer_when_licensed():
    """Reconstruct the actual pDCA QP objective, including all floor hinges."""
    gp=pytest.importorskip("gurobipy")
    try:
        m=gp.Model("license_probe")
        m.Params.OutputFlag=0
        x=m.addVar(lb=0.,ub=1.)
        m.setObjective(x*x)
        m.optimize()
        m.dispose()
    except gp.GurobiError as exc:
        pytest.skip(str(exc))
    from surgery.learning import ConvexEpigraphQP
    rng=np.random.default_rng(77)
    n,p=24,5
    b=np.linspace(1.,150.,n)
    X=np.column_stack([np.ones(n),rng.normal(size=(n,p-1))])
    base=np.linspace(-160.,160.,n)
    actual=b+rng.uniform(-30.,30.,n)
    actual=np.maximum(1.,actual)
    response_map=ResponseDC(b,.8,30.)
    obj=DCObjective(b,X,base,response_map,mode="POST",
                    actual=actual,weeks=4,lam=.02,
                    penalize=np.r_[0.,np.ones(p-1)])
    center=np.array([2.,-3.,4.,1.,-2.])
    gradient=obj.parts(center)[3]
    solver=ConvexEpigraphQP(obj,np.full(p,-40.),np.full(p,40.))
    try:
        trial,status=solver.solve(center,gradient,prox=.001)
        assert status["certified"],status
        G,_,_,_=obj.parts(trial)
        reconstructed=G-gradient@trial+.0005*np.sum((trial-center)**2)
        assert reconstructed==pytest.approx(
            status["objective"],rel=1e-6,abs=1e-5)
        assert np.isfinite(obj.value(trial))
    finally:
        solver.close()


def test_vf_cut_cap_does_not_stop_accepted_progress(monkeypatch):
    """A hit cut budget is not a spurious pDCA stopping condition."""
    from surgery import learning as nl
    class QuadraticObjective:
        mode="VF"
        def parts(self,w):
            return float(w@w),0.,2.*w,np.zeros_like(w)
        def value(self,w):
            return float(w@w)
    calls=[]
    def capped(obj,center,*args,**kwargs):
        calls.append(len(calls))
        return center*.5,dict(
            status="INNER_CUT_CAP",trace=[dict(gap=1.)],
            certified=False,gap=1.)
    monkeypatch.setattr(nl,"_solve_qp_cuts",capped)
    ans=nl.pdca(QuadraticObjective(),np.array([1.,2.]),
                radius=10.,outer=3,backend="scipy")
    assert len(calls)==3
    assert len(ans["iterations"])==3
    assert all(row["accepted"] for row in ans["iterations"])
    assert ans["objective"]<1.


def test_case_exact_qp_improves_with_70_shared_features():
    """Regression for high-dimensional CASE failing at the first bundle cut cap."""
    gp=pytest.importorskip("gurobipy")
    try:
        probe=gp.Model()
        probe.Params.OutputFlag=0
        z=probe.addVar(lb=0.,ub=1.)
        probe.setObjective(z*z)
        probe.optimize()
        probe.dispose()
    except gp.GurobiError as exc:
        pytest.skip(str(exc))
    rng=np.random.default_rng(2061)
    n,p=120,70
    X=rng.normal(size=(n,p))
    X[:,0]=1.
    booked=np.full(n,150.)
    actual=booked+np.where(X[:,1]+.7*X[:,2]>0.,18.,-15.)
    response_map=ResponseDC(booked,.8,30.)
    obj=DCObjective(booked,X,np.zeros(n),response_map,mode="POST",
                    actual=actual,weeks=12,lam=.002,
                    penalize=np.r_[0.,np.ones(p-1)])
    start=np.zeros(p)
    try:
        result=pdca(obj,start,radius=40.,outer=4,backend="gurobi")
    except gp.GurobiError as exc:
        if "size-limited license" in str(exc).lower():
            pytest.skip("70-feature regression requires full Gurobi license")
        raise
    assert result["iterations"]
    assert all(r["inner_status"].startswith("EXACT_QP_")
               for r in result["iterations"])
    assert result["objective"]<obj.value(start)-1e-3
    assert any(r["accepted"] for r in result["iterations"])


def test_vf_exact_epigraph_qp_matches_dc_on_joint_features():
    gp=pytest.importorskip("gurobipy")
    try:
        probe=gp.Model();probe.Params.OutputFlag=0
        v=probe.addVar(lb=0.,ub=1.);probe.setObjective(v*v)
        probe.optimize();probe.dispose()
    except gp.GurobiError:
        pytest.skip("Gurobi license unavailable")
    from surgery.learning import ConvexEpigraphQP
    week=toy_week()
    items=[("toy",week,np.arange(week.n))]
    X=np.column_stack([np.ones(week.n),np.array([-1.,0.,1.]),
                       np.array([.2,-1.,1.])])
    m=ResponseDC(week.booked,.8,30.)
    rooms,_=room_matrix(items,{"toy":[0,1,1]},week.n)
    obj=DCObjective(week.booked,X,np.zeros(week.n),m,mode="VF",
                    actual=week.actual,weeks=1,rooms=rooms,
                    lam=.01,penalize=np.array([0.,1.,1.]))
    center=np.array([2.,-1.,1.])
    grad=obj.parts(center)[3]
    solver=ConvexEpigraphQP(obj,np.full(3,-40.),np.full(3,40.))
    try:
        trial,result=solver.solve(center,grad,.01)
        assert result["certified"],result
        G,_,_,_=obj.parts(trial)
        assert result["objective"]==pytest.approx(
            G-grad@trial+.005*np.sum((trial-center)**2),
            rel=1e-6,abs=1e-5)
    finally:
        solver.close()


def test_fast_planned_cost_matches_current_weekly_evaluate_exactly():
    from surgery.learning import planned_cost_fast
    from surgery.weekly_planner import evaluate
    c=toy_week()
    rng=np.random.default_rng(2101)
    for z in ([0,0,0],[0,1,1],[1,0,1],[1,1,1]):
        for durations in (c.booked, c.actual, rng.uniform(1.,650.,size=c.n)):
            expected=evaluate(c,z,durations)["cost"]
            assert planned_cost_fast(c,z,durations)==pytest.approx(
                expected,rel=0,abs=1e-9)


def test_pdca_progress_jsonl_persists_iteration_diagnostics(tmp_path,capsys):
    b=np.array([120.,100.,40.,15.])
    X=np.array([[1.,0.],[1.,1.],[1.,-1.],[1.,2.]])
    m=ResponseDC(b,.8,30.)
    obj=DCObjective(b,X,np.zeros(len(b)),m,mode="POST",
                    actual=np.array([107.,111.,45.,12.]),
                    weeks=1,lam=.001,penalize=np.array([0.,1.]))
    file=tmp_path/"case_progress.jsonl"
    ans=pdca(obj,np.zeros(2),radius=50.,outer=3,
             max_cuts=35,backend="scipy",
             progress_label="POST",progress_path=file)
    import json
    lines=[json.loads(row) for row in file.read_text().splitlines()]
    assert len(lines)==len(ans["iterations"])
    assert all("elapsed_seconds" in row and "weights" in row
               and "inner_status" in row for row in lines)
    assert "POST pDCA" in capsys.readouterr().out

def test_positive_casewise_bounds_and_response_endpoints():
    b = np.array([1., 2., 8., 20., 40., 100.])
    for alpha in (.3, .5, .8, 1.):
        m = ResponseDC(b, alpha, 30.)
        for score in np.linspace(-200, 200, 201):
            raw = np.full(len(b), score)
            m.verify(raw)
            assert np.all(b+m.display(raw) >= 1.)
            assert np.all(m.reviewed(raw) >= 1.)
            np.testing.assert_allclose(b+response(m.display(raw),alpha,30),m.reviewed(raw))
    display = accuracy_display(b,np.array([-200.,-50.,-30.,60.,100.,200.]))
    assert display[-1] == 200.
    assert np.all(b+display>=1)
    np.testing.assert_allclose(response(display,0,30),0)
    np.testing.assert_allclose(response(display,1,30),np.clip(display,-30,30))
    assert np.all(b+response(display,.8,30,2)>=1)


@pytest.mark.parametrize("mode",["POST","VF"])
def test_normalized_dc_and_accuracy_penalties_match_direct_loss(mode):
    b = np.array([2.,40.,120.,100.,9.])
    y = np.array([3.,66.,105.,130.,12.])
    X = np.array([[1.,-1.],[1.,1.],[1.,0.],[1.,2.],[1.,-.5]])
    mapping = ResponseDC(b,.8,30.)
    S = sparse.csr_matrix([[1,1,0,0,0],[0,0,1,1,1],[0,0,0,0,0]])
    objective = DCObjective(b,X,np.zeros(len(b)),mapping,mode=mode,
        actual=y,weeks=3,rooms=S,lam=.003,accuracy_mu=.5)
    rng = np.random.default_rng(74)
    for w in rng.uniform(-100,100,(50,2)):
        d = mapping.reviewed(X@w)
        error = y-d
        core = (np.abs(error).sum() if mode=="POST" else
                np.maximum(error,0).sum()+np.maximum(S@d-480,0).sum())
        direct = core/3 + .003*abs(w[1]) + .5*np.abs(y-b-mapping.display(X@w)).sum()/3
        assert objective.value(w)==pytest.approx(direct,abs=1e-8)
        if mode=="VF":
            planned = C_OVER*np.maximum(S@d-480,0).sum()+C_UNDER*np.maximum(480-S@d,0).sum()
            original = planned+C_OVER*np.maximum(error,0).sum()+C_UNDER*np.maximum(-error,0).sum()
            constant = C_UNDER*(3*480-y.sum())
            assert (original-constant)/KAPPA==pytest.approx(core,abs=1e-8)


def test_perfect_advice_respects_asymmetric_positive_interval():
    b = np.array([5., 20., 100., 100.])
    y = np.array([1., 2., 80., 300.])
    alpha,h = .5,60.
    shown = perfect_display(b,y,alpha,h)
    d = b+response(shown,alpha,h)
    np.testing.assert_allclose(d,[3.,10.5,80.,130.])
    assert np.all(b+shown>=1.)
    grid=np.linspace(-h,h,2001)
    for i in range(len(b)):
        admissible=grid[grid>=1-b[i]]
        alternatives=b[i]+alpha*admissible
        assert abs(y[i]-d[i]) <= min(abs(y[i]-alternatives))+1e-9


def test_lad_is_behavior_blind():
    from pilot.policy_training import lad_start
    X = np.column_stack([np.ones(5),np.arange(-2.,3.)])
    error = 40.+2.*X[:,1]
    w, status = lad_start(X,error,lam=0.,weeks=1,box=100.)
    assert status["success"]
    np.testing.assert_allclose(X@w,error,atol=1e-7)
    shown=accuracy_display(np.full(5,100.),X@w)
    assert np.all(shown>30.)
    assert np.all(response(shown,.5,30)<.5*shown)


def test_cost_ratio_invariance_and_surrogate_decomposition():
    from surgery.weekly_planner import loads, evaluate
    from itertools import product
    c=toy_week()
    rng=np.random.default_rng(22)
    for _ in range(15):
        d=rng.uniform(1.,500.,c.n)
        rankings=[]
        for z in product((0,1),repeat=c.n):
            planned=loads(c,z,d)
            actual=loads(c,z,c.actual)
            overtime=np.maximum(planned-480,0).sum()
            idle=np.maximum(480-planned,0).sum()
            rankings.append((overtime,idle+1.5*overtime,idle+1.75*overtime))
            error=c.actual-d
            E=np.bincount(z,weights=error,minlength=c.k)
            U=np.maximum(error,0).sum()
            Q=np.maximum(E,0).sum()
            realized=np.maximum(actual-480,0).sum()
            bound=evaluate(c,z,d)["cost"]+C_OVER*U+C_UNDER*np.maximum(-error,0).sum()
            assert bound-evaluate(c,z,c.actual)["cost"]==pytest.approx(
                KAPPA*(U-Q+overtime+Q-realized),abs=1e-7)
        values=np.array(rankings)
        assert np.allclose(values[:,1]-values[:,0]*2.5,values[0,1]-values[0,0]*2.5)
        assert np.allclose(values[:,2]-values[:,0]*2.75,values[0,2]-values[0,0]*2.75)


def test_mm_does_not_accept_uncertified_improvement(tmp_path, monkeypatch):
    from surgery import learning as nl
    from surgery.weekly_planner import evaluate
    c=toy_week()
    X=np.ones((c.n,1))
    mapping=ResponseDC(c.booked,.8,30.)
    monkeypatch.setattr(nl,"pdca",lambda *a,**k:
        dict(weights=[20.],status="FAKE",iterations=[]))
    def oracle(items,d,k):
        return {"toy":dict(assignment=[0,0,0],bound=0.,complete=False)}
    state=mm_vf([("toy",c,np.arange(c.n))],c.booked,X,mapping,c.actual,
        start=np.zeros(1),root=tmp_path,lam=0.,iterations=1,solve_plans=oracle)
    expected=evaluate(c,[0,0,0],c.booked)["cost"]/KAPPA
    assert state["history"][0]["certified_planner_gap"]==pytest.approx(expected)
    assert not state["history"][0]["accepted"]

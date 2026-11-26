"""Fixed planner specification remains unchanged."""
from surgery import weekly_planner, schedule_solver, learning
from pilot.policy_runner import configure_model

def test_fixed_roster_configuration(monkeypatch):
    with monkeypatch.context() as m:
        for module in (weekly_planner,schedule_solver,learning):
            m.setattr(module,"TURNOVER",0.)
        m.setattr(weekly_planner,"RELAX_REQUIRED_DAYS",False)
        m.setenv("SURGERY_TURNOVER_MINUTES","0")
        m.setenv("SURGERY_RELAX_REQUIRED_DAYS","0")
        configure_model()
        assert weekly_planner.RELAX_REQUIRED_DAYS
        assert weekly_planner.TURNOVER==schedule_solver.TURNOVER==learning.TURNOVER==0.

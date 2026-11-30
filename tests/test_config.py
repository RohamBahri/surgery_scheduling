"""Fixed planner specification remains unchanged."""
from surgery import schedule, solver, learning
from experiments.config import configure_model

def test_fixed_roster_configuration(monkeypatch):
    with monkeypatch.context() as m:
        for module in (schedule,solver,learning):
            m.setattr(module,"TURNOVER",0.)
        m.setattr(schedule,"RELAX_REQUIRED_DAYS",False)
        m.setenv("SURGERY_TURNOVER_MINUTES","0")
        m.setenv("SURGERY_RELAX_REQUIRED_DAYS","0")
        configure_model()
        assert schedule.RELAX_REQUIRED_DAYS
        assert schedule.TURNOVER==solver.TURNOVER==learning.TURNOVER==0.

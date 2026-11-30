"""Common model configuration for the fixed-roster UHN study."""
import os
from pathlib import Path

DEFAULT_CONTEXT = Path("artifacts/paper_v2_context/context.pkl")


def configure_model():
    os.environ["SURGERY_TURNOVER_MINUTES"] = "0"
    os.environ["SURGERY_RELAX_REQUIRED_DAYS"] = "1"
    from surgery import schedule, solver, learning
    schedule.TURNOVER = solver.TURNOVER = learning.TURNOVER = 0.
    schedule.RELAX_REQUIRED_DAYS = True

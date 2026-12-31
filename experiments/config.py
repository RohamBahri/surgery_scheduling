"""Paths and selected penalties for the operating-room scheduling study."""
from pathlib import Path

DEFAULT_CONTEXT = Path("artifacts/context/context.pkl")
DEFAULT_RUN = Path("artifacts/experiment")

AT_LAMBDA = 1.
DA_LAMBDA = .1
DA_MU = .5
AT_ID = f"AT_l{AT_LAMBDA:g}"
DA_ID = f"DA_l{DA_LAMBDA:g}_m{DA_MU:g}"

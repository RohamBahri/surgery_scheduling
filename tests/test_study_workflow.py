"""Fixed-display response and cohort partition regressions."""
import numpy as np
import pandas as pd
import pytest
from experiments.prepare import assemble_components
from surgery.learning import response, ResponseDC, accuracy_display

def test_assemble_components_partitions_single_dataset():
    cases = pd.DataFrame(dict(
        case_id=[1, 2], group=["TGH", "TGH"],
        date=pd.to_datetime(["2012-01-02", "2012-01-02"]),
        room=["OR1", "OR1"], surgeon=["S1", "S1"],
        booked=[100., 100.], actual=[110., 90.],
        split=["train", "train"]))
    events = pd.DataFrame(columns=[
        "case_id", "group", "surgeon", "monday", "weekday", "room", "date"])
    selected, components = assemble_components(cases, events, "train")
    assert len(selected) == 2
    assert sum(len(positions) for _, _, positions in components) == 2
    np.testing.assert_array_equal(
        np.sort(np.concatenate([positions for _, _, positions in components])),
        np.arange(2))

def test_frozen_displays_not_reclipped():
    b=np.array([100.,100.])
    advice=np.array([60.,-60.])
    original=advice.copy()
    np.testing.assert_allclose(b+response(advice,.8,30),[118.,82.])
    np.testing.assert_array_equal(advice,original)
    np.testing.assert_allclose(b+ResponseDC(b,.8,30).correction(advice),[124.,76.])
    np.testing.assert_array_equal(accuracy_display(b,advice),advice)

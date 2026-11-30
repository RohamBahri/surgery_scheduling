"""Cross-validation folds rebuild the offline feature encoder."""
import numpy as np
import pandas as pd
from experiments.prepare import make_context
from experiments.tune import fold_contexts
from surgery.instances import Week

def sample():
    weeks=pd.date_range("2012-01-02",periods=5,freq="W-MON")
    frame=pd.DataFrame(dict(case_id=np.arange(10),date=weeks.repeat(2),
        service="A",procedure=["P1","P2"]*5,surgeon=["S1","S2"]*5,
        booked=np.full(10,100.),actual=np.arange(10)+100.))
    items=[]
    for i,week in enumerate(weeks):
        rows=np.arange(2*i,2*i+2)
        comp=Week("TGH",str(week.date()),((0,"OR1"),),rows,("S1","S2"),
            np.array([0,1]),np.zeros(2,int),((0,),(0,)),((0,),(0,)),
            frame.booked.to_numpy()[rows],frame.actual.to_numpy()[rows],()).validate()
        items.append((str(i),comp,rows))
    return dict(metadata=dict(train_weeks=[str(w.date()) for w in weeks]),
                training_frame=frame,train=items)

def test_folds_are_whole_disjoint_weeks(tmp_path):
    ctx=sample()
    held=[]
    for fold in fold_contexts(ctx,tmp_path/"cv"):
        assert len(fold["train"])==4 and len(fold["eval"])==1
        assert not set(fold["fit"]["case_id"]) & set(fold["held"]["case_id"])
        held.extend(fold["held"]["case_id"])
    assert sorted(held)==list(range(10))

def test_held_outcomes_do_not_change_features(tmp_path):
    ctx=sample()
    original=next(fold_contexts(ctx,tmp_path/"original"))
    ctx["training_frame"].loc[:1,"actual"]+=10000
    changed=next(fold_contexts(ctx,tmp_path/"changed"))
    np.testing.assert_array_equal(original["fit"]["X"],changed["fit"]["X"])
    np.testing.assert_array_equal(original["held"]["X"],changed["held"]["X"])
    np.testing.assert_array_equal(original["H_eval"],changed["H_eval"])

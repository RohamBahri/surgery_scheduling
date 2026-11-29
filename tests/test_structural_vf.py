"""The ONLY retained feature representation: structural, outcome-blind context."""
import numpy as np
import pytest

from surgery.weekly_data import Week
from surgery.features import STRUCTURAL_NAMES, structural_features, standardize_features
from pilot.experiment import feature_matrices


def sample():
    # S2 and S3 compete for slot 1; S1 is flexible across slots 0 and 1.
    c=Week("TGH","2012-01-02",((0,"OR1"),(0,"OR2")),
        np.array([101,102,103,104]),("S1","S2","S3"),
        np.array([0,0,1,2]),np.array([0,0,1,1]),
        ((0,1),(1,),(1,)),((0,),(0,),(0,)),
        np.array([200.,250.,180.,210.]),
        np.array([190.,240.,195.,205.]),()).validate()
    items=[("toy",c,np.arange(c.n))]
    history=np.array([[.3,.2],[.4,.5],[.2,.7],[.9,.1]])
    return c,items,history


def test_structural_eligibility_bottleneck_uses_competing_surgeons():
    c,items,h=sample()
    z=structural_features(items,c.booked,h)
    assert z.shape==(c.n,6)
    # Component with 840 booked minutes and two 480-minute rooms.
    overall=np.arcsinh((840.-960.)/(120.*2.))
    np.testing.assert_allclose(z[:,0],overall)
    # E={1} must host BOTH S2 and S3.
    bottleneck=np.arcsinh((180.+210.-480.)/120.)
    assert z[2,1]==pytest.approx(bottleneck)
    assert z[3,1]==pytest.approx(bottleneck)
    assert z[0,1]==pytest.approx(overall)
    assert z[2,2]==pytest.approx(np.arcsinh((180.-480.)/120.))
    assert z[3,2]==pytest.approx(np.arcsinh((210.-480.)/120.))
    np.testing.assert_allclose(z[:,3],
                              np.log1p([2.,2.,1.,1.]))
    np.testing.assert_allclose(z[:,4],z[:,1]*h[:,0])
    np.testing.assert_allclose(z[:,5],z[:,1]*h[:,1])


def test_features_ignore_actual_durations():
    c, items, h = sample()
    original = structural_features(items, c.booked, h)
    c.actual[:] = [999., 1., 500., 8.]
    np.testing.assert_array_equal(original, structural_features(items, c.booked, h))
    assert len(STRUCTURAL_NAMES) == 6


def test_runner_features_fit_and_evaluation():
    c, items, h = sample()
    data = dict(booked=c.booked, actual=c.actual, X=np.ones((c.n, 77)))
    ctx = dict(fit=data, held=data, H=h, H_eval=h, train=items, eval=items)
    train, held = feature_matrices(ctx)
    np.testing.assert_array_equal(train, held)
    assert train.shape == (c.n, 83)
    np.testing.assert_allclose(train[:, :77], 1.)
    np.testing.assert_allclose(train[:, 77:].mean(axis=0), 0, atol=1e-11)


def test_scaler_is_fit_on_training_only():
    c,items,h=sample()
    raw=structural_features(items,c.booked,h)
    normalized,(mu,sd)=standardize_features(raw)
    assert (sd>0).all()
    new=raw.copy()
    new[:,0]+=3.
    test,_=standardize_features(new,(mu,sd))
    np.testing.assert_allclose(test[:,0]-normalized[:,0],3./sd[0])
    with pytest.raises(ValueError,match="schema"):
        standardize_features(new,(mu[:4],sd[:4]))


def test_missing_or_overlapping_rows_fail_closed():
    c,items,h=sample()
    with pytest.raises(ValueError,match="Incomplete"):
        structural_features([],c.booked,h)
    repeated=[("a",c,np.arange(c.n)),("b",c,np.arange(c.n))]
    with pytest.raises(ValueError,match="Overlapping"):
        structural_features(repeated,c.booked,h)

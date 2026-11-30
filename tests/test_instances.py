"""Old context pickles still resolve the Week class after renaming."""
import pickle

from surgery.instances import Week


def test_legacy_week_pickle():
    assert pickle.loads(b"csurgery.weekly_data\nWeek\n.") is Week

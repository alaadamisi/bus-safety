import pytest

from bus_safety.domain.persistence import PersistenceConfig, PersistenceFilter


def feed(f: PersistenceFilter, frames: str) -> list[bool]:
    """'T' = suspicious frame, '.' = clean frame. Returns the answer for each frame."""
    return [f.update(c == "T") for c in frames]


def test_four_hits_do_not_confirm_and_five_do():
    out = feed(PersistenceFilter(), "TTTTT")
    assert out == [False, False, False, False, True]  # 4 no, 5 yes


def test_a_single_glimpse_never_confirms():
    assert not any(feed(PersistenceFilter(), "T.......T......."))


def test_hits_do_not_need_to_be_consecutive():
    out = feed(PersistenceFilter(), "T.T.T.TT")  # 5 hits inside 8 frames
    assert out[6] is False   # after 7 frames: 4 hits
    assert out[7] is True    # after 8 frames: 5 hits


def test_old_hits_fall_out_of_the_window():
    f = PersistenceFilter()
    assert feed(f, "TTTTT")[-1] is True
    out = feed(f, "........")  # 8 clean frames push every hit out
    assert out[-1] is False


def test_confirmation_stops_as_soon_as_hits_drop_below_five():
    f = PersistenceFilter()
    feed(f, "TTTTT")
    # window now holds 5 hits; one clean frame keeps 5 of the last 6 -> still True
    assert f.update(False) is True


def test_reset_forgets_everything():
    f = PersistenceFilter()
    feed(f, "TTTT")
    f.reset()
    assert f.update(True) is False  # starts again from zero


def test_each_window_has_its_own_memory():
    left, right = PersistenceFilter(), PersistenceFilter()
    feed(left, "TTTT")
    assert right.update(True) is False
    assert left.update(True) is True


def test_custom_config_three_of_four():
    f = PersistenceFilter(PersistenceConfig(window_size=4, required_hits=3))
    assert feed(f, "TT.T") == [False, False, False, True]


@pytest.mark.parametrize("size,hits", [(0, 1), (8, 0), (8, 9), (-1, 1)])
def test_invalid_config_is_rejected(size, hits):
    with pytest.raises(ValueError):
        PersistenceConfig(window_size=size, required_hits=hits)

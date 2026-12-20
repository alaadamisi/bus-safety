"""The YOLO adapter with a FAKE model: no ultralytics, no weights, no photo."""
from types import SimpleNamespace

import numpy as np
import pytest

from bus_safety.adapters.pose_yolo import (
    LEFT_WRIST, NOSE, RIGHT_WRIST, YoloPoseDetector, person_from_keypoints,
)
from bus_safety.application.ports import PoseDetector


def blank():
    return np.zeros((17, 3))


def person_array(nose=None, left=None, right=None):
    a = blank()
    for index, value in ((NOSE, nose), (LEFT_WRIST, left), (RIGHT_WRIST, right)):
        if value is not None:
            a[index] = value
    return a


def fake_model(people):
    """Returns what Ultralytics returns: a list with one result holding .keypoints.data"""
    data = np.array(people).reshape(-1, 17, 3)
    result = SimpleNamespace(keypoints=SimpleNamespace(data=data))
    return lambda image, **kwargs: [result]


# --- person_from_keypoints ---

def test_reads_nose_and_both_wrists():
    p = person_from_keypoints(0, person_array(nose=(10, 20, 0.9), left=(30, 40, 0.8), right=(50, 60, 0.7)))
    assert (p.head.x, p.head.y, p.head.confidence) == (10, 20, 0.9)
    assert (p.left_hand.x, p.left_hand.y) == (30, 40)
    assert (p.right_hand.x, p.right_hand.y) == (50, 60)


def test_point_with_zero_confidence_is_none():
    p = person_from_keypoints(0, person_array(left=(30, 40, 0.8)))
    assert p.head is None
    assert p.right_hand is None
    assert p.left_hand is not None


def test_nan_point_is_none():
    p = person_from_keypoints(0, person_array(nose=(float("nan"), 5, 0.9)))
    assert p.head is None


def test_low_but_positive_confidence_is_kept():
    # the RULE decides to ignore it, the adapter does not hide it
    p = person_from_keypoints(0, person_array(nose=(1, 2, 0.01)))
    assert p.head.confidence == pytest.approx(0.01)


def test_wrong_number_of_key_points_raises():
    with pytest.raises(ValueError):
        person_from_keypoints(0, np.zeros((5, 3)))


def test_person_id_is_kept():
    assert person_from_keypoints(7, blank()).person_id == 7


# --- YoloPoseDetector ---

def test_detector_follows_the_port():
    assert isinstance(YoloPoseDetector(model=fake_model([blank()])), PoseDetector)


def test_one_person_in_the_frame():
    det = YoloPoseDetector(model=fake_model([person_array(left=(30, 40, 0.8))]))
    frame = det.detect(object(), 1.5)
    assert frame.timestamp == 1.5
    assert len(frame.persons) == 1
    assert frame.persons[0].left_hand.x == 30


def test_two_people_get_ids_0_and_1():
    det = YoloPoseDetector(model=fake_model([blank(), blank()]))
    assert [p.person_id for p in det.detect(object(), 0.0).persons] == [0, 1]


def test_nobody_in_the_frame():
    det = YoloPoseDetector(model=fake_model(np.zeros((0, 17, 3))))
    assert det.detect(object(), 0.0).persons == ()


def test_model_without_keypoints_gives_no_persons():
    model = lambda image, **kw: [SimpleNamespace(keypoints=None)]
    assert YoloPoseDetector(model=model).detect(object(), 0.0).persons == ()


def test_image_size_is_passed_to_the_model():
    seen = {}

    def model(image, **kwargs):
        seen.update(kwargs)
        return [SimpleNamespace(keypoints=None)]

    YoloPoseDetector(model=model, imgsz=320).detect(object(), 0.0)
    assert seen["imgsz"] == 320


def test_person_confidence_limit_is_passed_to_the_model():
    seen = {}

    def model(image, **kwargs):
        seen.update(kwargs)
        return [SimpleNamespace(keypoints=None)]

    YoloPoseDetector(model=model).detect(object(), 0.0)
    assert seen["conf"] == 0.5          # the provisional default


def test_person_confidence_limit_can_be_changed():
    seen = {}

    def model(image, **kwargs):
        seen.update(kwargs)
        return [SimpleNamespace(keypoints=None)]

    YoloPoseDetector(model=model, min_person_confidence=0.7).detect(object(), 0.0)
    assert seen["conf"] == 0.7


# --- device option (from Samer's window work) ---

def recording_model(people):
    inner = fake_model(people)
    calls = []

    def model(image, **kwargs):
        calls.append(kwargs)
        return inner(image, **kwargs)
    return model, calls


def test_device_is_not_sent_when_not_given():
    model, calls = recording_model([blank()])
    YoloPoseDetector(model=model).detect(object(), 0)
    assert "device" not in calls[0]


def test_device_is_sent_when_given():
    model, calls = recording_model([blank()])
    YoloPoseDetector(model=model, device="cpu").detect(object(), 0)
    assert calls[0]["device"] == "cpu"

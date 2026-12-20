from types import SimpleNamespace

import pytest

from bus_safety.adapters.window_alert import WindowAlertSink
from bus_safety.adapters.window_camera import OpenCVFrameSource
from bus_safety.adapters.window_config import WindowConfig, calibrate
from bus_safety.adapters.pose_yolo import CachedPoseDetector, YoloPoseDetector
from bus_safety.application.ports import AlertSink
from bus_safety.application.window_cycle import WindowMonitor
from bus_safety.domain.models import Alert, AlertLevel, AlertSource
from bus_safety.domain.window_rule import WindowZone
from test_pose_yolo import fake_model, person_array


class CountingModel:
    """A fake model that remembers how many times it was called."""

    def __init__(self, people):
        self._inner = fake_model(people)
        self.calls = []

    def __call__(self, image, **kwargs):
        self.calls.append((image, kwargs))
        return self._inner(image, **kwargs)


def one_person():
    return [person_array(nose=(10, 20, .9), left=(30, 40, .9), right=(50, 60, .9))]


def test_cache_reuses_only_same_frame():
    model = CountingModel(one_person())
    cache = CachedPoseDetector(YoloPoseDetector(model=model))
    image = object()
    assert cache.detect(image, 0) is cache.detect(image, 0)
    cache.detect(image, 1)
    cache.detect(object(), 1)
    assert len(model.calls) == 3


def test_config_roundtrip(tmp_path):
    c = WindowConfig(100, 80, {"w1": WindowZone(5, 5, 25, 25),
                               "w2": WindowZone(30, 40, 60, 70)})
    path = tmp_path / "zones.json"
    c.save(path)
    assert WindowConfig.load(path) == c
    c.check_frame(SimpleNamespace(shape=(80, 100, 3)))
    with pytest.raises(ValueError, match="recalibrate"):
        c.check_frame(SimpleNamespace(shape=(81, 100, 3)))


def test_config_rejects_out_of_bounds():
    with pytest.raises(ValueError):
        WindowConfig(100, 80, {"w1": WindowZone(5, 5, 100, 25)})


def test_calibration_converts_roi_and_cancel():
    cv = SimpleNamespace(WINDOW_NORMAL=0, namedWindow=lambda *args: None,
                         selectROI=lambda *args: (5, 6, 10, 20),
                         destroyWindow=lambda *args: None)
    config = calibrate(SimpleNamespace(shape=(80, 100, 3)), 1, cv)
    assert config.zones["w1"] == WindowZone(5, 6, 14, 25)
    cv.selectROI = lambda *args: (0, 0, 0, 0)
    with pytest.raises(RuntimeError):
        calibrate(SimpleNamespace(shape=(80, 100, 3)), 1, cv)


class Capture:
    def __init__(self):
        self.frames = iter([(True, "a"), (True, "b"), (False, None)])
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        return 25

    def read(self):
        return next(self.frames)

    def release(self):
        self.released = True


def fake_cv(cap):
    return SimpleNamespace(VideoCapture=lambda source: cap, CAP_PROP_FPS=5)


def test_video_timestamps_and_release():
    cap = Capture()
    with OpenCVFrameSource("clip.mp4", cv=fake_cv(cap)) as source:
        assert source.read() == ("a", 0)
        assert source.read() == ("b", .04)
        assert source.read() is None
    assert cap.released


def test_camera_failure_is_visible():
    cap = Capture()
    with OpenCVFrameSource(0, cv=fake_cv(cap), clock=lambda: 1) as source:
        source.read()
        source.read()
        with pytest.raises(RuntimeError, match="stopped"):
            source.read()


def test_sink_sound_and_message_expire():
    now = [0.]
    sounds = []
    sink = WindowAlertSink(sound=sounds.append, clock=lambda: now[0])
    alert = Alert(AlertSource.WINDOW, AlertLevel.CRITICAL, "w1", "Danger", 0)
    assert isinstance(sink, AlertSink)
    sink.emit(alert)
    assert sounds == [alert] and sink.active_alerts() == (alert,)
    now[0] = 3
    assert sink.active_alerts() == ()


def test_sink_sound_failure_keeps_message():
    def broken(alert):
        raise OSError("no speaker")
    sink = WindowAlertSink(sound=broken)
    alert = Alert(AlertSource.WINDOW, AlertLevel.CRITICAL, "w1", "Danger", 0)
    sink.emit(alert)
    assert sink.active_alerts() == (alert,)


def test_actual_window_cycle_with_adapter_and_two_windows():
    model = CountingModel(one_person())
    cache = CachedPoseDetector(YoloPoseDetector(model=model))
    sounds = []
    sink = WindowAlertSink(sound=sounds.append)
    w1 = WindowMonitor(cache, sink, WindowZone(25, 35, 35, 45), "w1")
    w2 = WindowMonitor(cache, sink, WindowZone(80, 80, 90, 90), "w2")
    for i in range(5):
        image = object()
        a = w1.process(image, i / 10)
        b = w2.process(image, i / 10)
        assert b is None
        if i < 4:
            assert a is None
    assert len(model.calls) == 5
    assert a.key == "w1" and a.level == AlertLevel.CRITICAL
    assert sounds == [a] and sink.count == 1

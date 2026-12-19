"""The video reader on a tiny video made by the test itself."""
import cv2
import numpy as np
import pytest

from bus_safety.adapters.video_source import read_video

FPS = 10
N = 20


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "t.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (64, 48))
    for i in range(N):
        writer.write(np.full((48, 64, 3), i * 10, dtype=np.uint8))
    writer.release()
    return path


def test_reads_every_frame(video):
    assert len(list(read_video(video))) == N


def test_timestamps_are_frame_number_over_fps(video):
    times = [t for _, t in read_video(video)]
    assert times[0] == 0.0
    assert times[1] == pytest.approx(1 / FPS)
    assert times[-1] == pytest.approx((N - 1) / FPS)


def test_image_has_the_video_size(video):
    image, _ = next(read_video(video))
    assert image.shape == (48, 64, 3)


def test_every_2_skips_frames_but_keeps_real_times(video):
    frames = list(read_video(video, every=2))
    assert len(frames) == N // 2
    assert [round(t, 2) for _, t in frames[:3]] == [0.0, 0.2, 0.4]


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(read_video(tmp_path / "nope.mp4"))


def test_every_below_1_raises(video):
    with pytest.raises(ValueError):
        list(read_video(video, every=0))

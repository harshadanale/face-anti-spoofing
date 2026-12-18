import numpy as np
import pytest

from detection import camera as camera_module
from detection.camera import CameraError, CameraStream


class FakeCapture:
    """Stand-in for cv2.VideoCapture. `script` decides what read() returns."""
    opened = True
    reads_ok = True
    instances = []

    def __init__(self, *args, **kwargs):
        self.released = False
        self.read_calls = 0
        FakeCapture.instances.append(self)

    def isOpened(self):
        return FakeCapture.opened and not self.released

    def set(self, *args):
        return True

    def read(self):
        self.read_calls += 1
        if FakeCapture.reads_ok:
            return True, np.zeros((480, 640, 3), np.uint8)
        return False, None

    def release(self):
        self.released = True


@pytest.fixture(autouse=True)
def fake_capture(monkeypatch):
    FakeCapture.opened, FakeCapture.reads_ok, FakeCapture.instances = True, True, []
    monkeypatch.setattr(camera_module.cv2, "VideoCapture", FakeCapture)


def test_opens_warms_up_reads_and_releases():
    with CameraStream(warmup_frames=3) as stream:
        assert stream.is_open
        assert stream.read().shape == (480, 640, 3)
        capture = FakeCapture.instances[0]
        assert capture.read_calls == 3 + 1 + 1  # warm-up + verification + our read
    assert capture.released and not stream.is_open
    stream.release()  # releasing twice is harmless


def test_camera_that_cannot_open_gives_clear_error():
    FakeCapture.opened = False
    with pytest.raises(CameraError, match="Could not open camera"):
        CameraStream().open()


def test_camera_without_frames_is_released_and_reported():
    FakeCapture.reads_ok = False
    with pytest.raises(CameraError, match="no frames"):
        CameraStream(warmup_frames=2).open()
    assert FakeCapture.instances[0].released


def test_repeated_read_failures_raise():
    stream = CameraStream(warmup_frames=1, max_read_failures=3)
    stream.open()
    FakeCapture.reads_ok = False
    assert stream.read() is None and stream.read() is None
    with pytest.raises(CameraError, match="stopped"):
        stream.read()
    stream.release()


def test_read_before_open_raises():
    with pytest.raises(CameraError):
        CameraStream().read()

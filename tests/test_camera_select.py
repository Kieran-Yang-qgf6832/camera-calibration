import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QThread, Signal

from ui.camera_select import (CameraDevice, CameraSelection, list_video_nodes,
                              normalize_device_path, persist_selection, read_device_name)


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    yield app


class FakeScanWorker(QThread):
    device_ready = Signal(object)
    frame_ready = Signal(str, object)
    notice = Signal(str)

    def __init__(self, resolution, parent=None):
        super().__init__(parent)

    def start(self):
        pass

    def isRunning(self):
        return False

    def stop(self):
        pass


def test_list_video_nodes_filters_and_sorts(tmp_path):
    for name in ("video0", "video10", "video2", "videoX", "notvideo1", "video"):
        (tmp_path / name).touch()
    assert list_video_nodes(str(tmp_path)) == [
        (0, str(tmp_path / "video0")),
        (2, str(tmp_path / "video2")),
        (10, str(tmp_path / "video10")),
    ]


def test_read_device_name_and_fallback(tmp_path):
    name_file = tmp_path / "video3" / "name"
    name_file.parent.mkdir(parents=True)
    name_file.write_text("USB Camera\n", encoding="utf-8")
    assert read_device_name("/dev/video3", sysfs_root=str(tmp_path)) == "USB Camera"
    assert read_device_name("/dev/video9", sysfs_root=str(tmp_path)) == "未知设备"


def test_normalize_device_path():
    assert normalize_device_path(0) == "/dev/video0"
    assert normalize_device_path("2") == "/dev/video2"
    assert normalize_device_path(" /dev/video4 ") == "/dev/video4"
    assert normalize_device_path(None) is None
    assert normalize_device_path("") is None


def test_single_selection_toggle_replace_and_cancel():
    selection = CameraSelection(False)
    selection.toggle("/dev/video0")
    assert selection.chosen() == {"mono": "/dev/video0"}
    assert selection.complete()
    selection.toggle("/dev/video1")
    assert selection.chosen() == {"mono": "/dev/video1"}
    selection.toggle("/dev/video1")
    assert selection.mono is None
    assert not selection.complete()


def test_stereo_selection_assigns_left_then_right():
    selection = CameraSelection(True)
    selection.toggle("/dev/video0")
    selection.toggle("/dev/video1")
    assert (selection.left, selection.right) == ("/dev/video0", "/dev/video1")
    assert selection.role("/dev/video0") == "left"
    assert selection.role("/dev/video1") == "right"
    assert selection.complete()
    selection.toggle("/dev/video0")
    assert selection.left is None
    assert selection.right == "/dev/video1"
    assert not selection.complete()


def test_stereo_selection_ignores_third_and_unavailable():
    selection = CameraSelection(True)
    selection.toggle("/dev/video0")
    selection.toggle("/dev/video1")
    selection.toggle("/dev/video2")
    assert (selection.left, selection.right) == ("/dev/video0", "/dev/video1")
    selection.toggle("/dev/video9", available=False)
    assert selection.role("/dev/video9") is None


def test_persist_selection_preserves_other_fields(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"pattern_size": [11, 8], "mono_device": 0, "capture": {"x": 1}}), encoding="utf-8")
    selection = CameraSelection(False)
    selection.toggle("/dev/video2")
    persist_selection(config, False, selection)
    data = json.loads(config.read_text(encoding="utf-8"))
    assert data["mono_device"] == "/dev/video2"
    assert data["pattern_size"] == [11, 8]
    assert data["capture"] == {"x": 1}


def test_camera_page_single_flow(qt_app, monkeypatch, tmp_path):
    import ui.app as ui_app
    monkeypatch.setattr(ui_app, "CameraScanWorker", FakeScanWorker)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"mono_device": 0, "pattern_size": [11, 8]}), encoding="utf-8")
    window = ui_app.CalibrationWindow(
        {"mono_device": 0, "resolution": [1280, 720]}, tmp_path, config_path=config_path)

    window._begin("pinhole_mono")
    assert window.stack.currentIndex() == 1
    assert not window.camera_start_button.isEnabled()

    worker = window.camera_worker
    worker.device_ready.emit(CameraDevice(0, "/dev/video0", "Cam A", True, "", "1280×720"))
    worker.device_ready.emit(CameraDevice(1, "/dev/video1", "Cam B", False, "无法打开设备"))
    assert len(window.camera_cards) == 2
    assert window.camera_selection.mono == "/dev/video0"
    assert window.camera_start_button.isEnabled()

    window._camera_clicked("/dev/video0")
    assert window.camera_selection.mono is None
    assert not window.camera_start_button.isEnabled()
    window._camera_clicked("/dev/video1")
    assert window.camera_selection.mono is None

    window._camera_clicked("/dev/video0")
    started = []
    window._start_capture = lambda: started.append(True)
    window._confirm_camera_selection()
    assert started == [True]
    data = json.loads(config_path.read_text(encoding="utf-8"))
    assert data["mono_device"] == "/dev/video0"
    assert data["pattern_size"] == [11, 8]


def test_camera_page_stereo_preset_roles_ignore_order(qt_app, monkeypatch, tmp_path):
    import ui.app as ui_app
    monkeypatch.setattr(ui_app, "CameraScanWorker", FakeScanWorker)
    window = ui_app.CalibrationWindow(
        {"stereo_left_device": "/dev/video1", "stereo_right_device": "/dev/video0",
         "resolution": [1280, 720]}, tmp_path)

    window._begin("pinhole_stereo")
    worker = window.camera_worker
    worker.device_ready.emit(CameraDevice(0, "/dev/video0", "Cam A", True, "", "1280×720"))
    worker.device_ready.emit(CameraDevice(1, "/dev/video1", "Cam B", True, "", "1280×720"))

    assert window.camera_selection.left == "/dev/video1"
    assert window.camera_selection.right == "/dev/video0"
    assert window.camera_start_button.isEnabled()


def test_camera_page_stereo_manual_selection(qt_app, monkeypatch, tmp_path):
    import ui.app as ui_app
    monkeypatch.setattr(ui_app, "CameraScanWorker", FakeScanWorker)
    window = ui_app.CalibrationWindow({"resolution": [1280, 720]}, tmp_path)

    window._begin("fisheye_stereo")
    worker = window.camera_worker
    for index in range(3):
        worker.device_ready.emit(
            CameraDevice(index, f"/dev/video{index}", f"Cam {index}", True, "", "1280×720"))

    window._camera_clicked("/dev/video0")
    assert window.camera_selection.left == "/dev/video0"
    window._camera_clicked("/dev/video1")
    assert window.camera_selection.right == "/dev/video1"
    assert window.camera_start_button.isEnabled()
    window._camera_clicked("/dev/video2")
    assert (window.camera_selection.left, window.camera_selection.right) == ("/dev/video0", "/dev/video1")


def test_camera_page_reports_empty_scan(qt_app, monkeypatch, tmp_path):
    import ui.app as ui_app
    monkeypatch.setattr(ui_app, "CameraScanWorker", FakeScanWorker)
    window = ui_app.CalibrationWindow({"resolution": [1280, 720]}, tmp_path)
    window._begin("pinhole_mono")
    window.camera_worker.finished.emit()
    assert "未发现" in window.camera_status.text()
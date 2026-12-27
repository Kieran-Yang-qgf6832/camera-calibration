"""Camera discovery, selection state, and live preview for the Qt UI."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QThread, Signal
import cv2

_VIDEO_NODE = re.compile(r"^video(\d+)$")
UNKNOWN_DEVICE_NAME = "未知设备"


@dataclass
class CameraDevice:
    index: int
    path: str
    name: str
    available: bool = False
    reason: str = ""
    resolution: str = ""


def normalize_device_path(device):
    """Return a /dev/videoN path for numeric or path-like devices."""
    if device is None:
        return None
    if isinstance(device, int):
        return f"/dev/video{device}" if device >= 0 else None
    text = str(device).strip()
    if not text:
        return None
    if text.isdigit():
        return f"/dev/video{int(text)}"
    return text


def list_video_nodes(dev_root="/dev"):
    """Return (index, path) pairs for /dev/video* nodes, sorted by index."""
    try:
        entries = list(Path(dev_root).iterdir())
    except OSError:
        return []
    nodes = []
    for entry in entries:
        match = _VIDEO_NODE.match(entry.name)
        if match:
            nodes.append((int(match.group(1)), str(entry)))
    return sorted(nodes)


def read_device_name(path, sysfs_root="/sys/class/video4linux"):
    """Read the human-readable V4L2 device name, falling back to a placeholder."""
    name_file = Path(sysfs_root) / Path(path).name / "name"
    try:
        name = name_file.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return UNKNOWN_DEVICE_NAME
    return name or UNKNOWN_DEVICE_NAME


def probe_camera(path, resolution):
    """Open a camera and verify it delivers frames at the configured resolution."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError("无法打开设备")
        width, height = map(int, resolution)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("无法读取画面")
        actual = tuple(int(value) for value in frame.shape[1::-1])
        if actual != (width, height):
            raise RuntimeError(f"分辨率 {actual[0]}×{actual[1]} 与配置 {width}×{height} 不符")
        return cap
    except Exception:
        cap.release()
        raise


class CameraSelection:
    """Tracks which camera is assigned to each role for the current mode."""

    def __init__(self, stereo):
        self.stereo = bool(stereo)
        self.mono = None
        self.left = None
        self.right = None

    def role(self, path):
        if not self.stereo:
            return "mono" if self.mono == path else None
        if self.left == path:
            return "left"
        if self.right == path:
            return "right"
        return None

    def assign(self, role, path, available=True):
        if not available or not path:
            return
        if role == "mono" and not self.stereo:
            self.mono = path
        elif role == "left" and self.stereo:
            self.left = path
        elif role == "right" and self.stereo:
            self.right = path

    def toggle(self, path, available=True):
        if not available or not path:
            return
        if not self.stereo:
            self.mono = None if self.mono == path else path
            return
        if path == self.left:
            self.left = None
            return
        if path == self.right:
            self.right = None
            return
        if self.left is None:
            self.left = path
        elif self.right is None:
            self.right = path

    def complete(self):
        if not self.stereo:
            return self.mono is not None
        return self.left is not None and self.right is not None

    def chosen(self):
        if not self.stereo:
            return {"mono": self.mono}
        return {"left": self.left, "right": self.right}


def persist_selection(config_path, stereo, selection):
    """Write the chosen devices back to the JSON config, preserving other fields."""
    target = Path(config_path)
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("配置文件顶层必须是 JSON 对象")
    if stereo:
        data["stereo_left_device"] = selection.left
        data["stereo_right_device"] = selection.right
    else:
        data["mono_device"] = selection.mono
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class CameraScanWorker(QThread):
    """Enumerate cameras, probe them, and stream low-rate preview frames."""

    device_ready = Signal(object)
    frame_ready = Signal(str, object)
    notice = Signal(str)

    def __init__(self, resolution, dev_root="/dev", fps=12.0, parent=None):
        super().__init__(parent)
        self.resolution = tuple(map(int, resolution))
        self.dev_root = dev_root
        self.interval = 1.0 / max(float(fps), 1.0)
        self._stop_requested = False

    def stop(self):
        self._stop_requested = True

    def run(self):
        caps = {}
        try:
            nodes = list_video_nodes(self.dev_root)
            if not nodes:
                self.notice.emit("未发现 /dev/video* 设备。")
                return
            for index, path in nodes:
                if self._stop_requested:
                    return
                device = CameraDevice(index=index, path=path, name=read_device_name(path))
                try:
                    caps[path] = probe_camera(path, self.resolution)
                    device.available = True
                    device.resolution = f"{self.resolution[0]}×{self.resolution[1]}"
                except Exception as exc:
                    device.available = False
                    device.reason = str(exc)
                self.device_ready.emit(device)
            self.notice.emit(f"扫描完成，共发现 {len(nodes)} 个设备节点。")
            while not self._stop_requested and caps:
                started = time.monotonic()
                for path in list(caps):
                    if self._stop_requested:
                        break
                    ok, frame = caps[path].read()
                    if ok and frame is not None:
                        self.frame_ready.emit(path, frame)
                    else:
                        caps.pop(path).release()
                        self.notice.emit(f"{path} 画面读取失败，已从预览中移除。")
                elapsed = time.monotonic() - started
                if elapsed < self.interval:
                    self.msleep(max(1, int((self.interval - elapsed) * 1000)))
        finally:
            for cap in caps.values():
                cap.release()
"""Background acquisition, quality gates, and saved-data coverage for the Qt UI."""
from __future__ import annotations

import math
import os
import time
from pathlib import Path

from PySide6.QtCore import QThread, Signal
import cv2
import numpy as np


class CaptureWorker(QThread):
    preview = Signal(str, object)
    count_changed = Signal(int, int)
    coverage_changed = Signal(str, object)
    notice = Signal(str)
    failed = Signal(str)

    def __init__(self, config, mode, data_dir, target, parent=None):
        super().__init__(parent)
        self.config = dict(config)
        self.options = self.config.get("capture", {})
        self.mode, self.data_dir, self.target = mode, Path(data_dir), target
        self.stereo = mode.endswith("stereo")
        self.fisheye = mode.startswith("fisheye")
        self.keys = ("left", "right") if self.stereo else ("mono",)
        self._resume = True
        self._stop_requested = False
        self.completed = False
        self._captures = []
        self._previous = {}
        self._stable_count = {}
        self._corners = {key: [] for key in self.keys}
        self._poses = {key: [] for key in self.keys}
        self._shapes = {}
        self._last_notice = ""

    def resume(self):
        self._resume = True

    def stop(self):
        self._stop_requested = True
        self.requestInterruption()

    def _camera(self, device):
        if isinstance(device, str) and device.strip().isdigit():
            device = int(device.strip())
        elif isinstance(device, str) and device.strip().startswith("/dev/video"):
            suffix = device.strip()[len("/dev/video"):]
            device = int(suffix) if suffix.isdigit() else device.strip()
        cap = cv2.VideoCapture(device)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"无法打开相机 {device}。检查连接、设备编号和设备权限。")
            width, height = map(int, self.config.get("resolution", [1280, 720]))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"相机 {device} 无法读取画面。检查设备连接和分辨率设置。")
            if frame.shape[1::-1] != (width, height):
                actual = frame.shape[1::-1]
                raise RuntimeError(f"相机 {device} 不支持请求的 {width}×{height}；实际为 {actual[0]}×{actual[1]}。请修改配置中的 resolution。")
            return cap
        except Exception:
            cap.release()
            raise

    def _detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        pattern = tuple(map(int, self.config.get("pattern_size", [11, 8])))
        corners = None
        if self.fisheye:
            found, candidate = cv2.findChessboardCornersSB(gray, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
            if found:
                corners = candidate[::-1].copy()
        if corners is None:
            found, candidate = cv2.findChessboardCorners(gray, pattern, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
            if found:
                criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                corners = cv2.cornerSubPix(gray, candidate, (11, 11), (-1, -1), criteria)
        return gray, corners

    def _pose(self, corners, shape):
        pts = corners.reshape(-1, 2)
        width = int(self.config.get("pattern_size", [11, 8])[0])
        h, w = shape[:2]
        center = pts.mean(axis=0) / np.array([w, h])
        area = max(cv2.contourArea(cv2.convexHull(pts.astype(np.float32))), 1.0) / (w * h)
        edge = pts[width - 1] - pts[0]
        angle = math.degrees(math.atan2(float(edge[1]), float(edge[0]))) % 180
        top = np.linalg.norm(edge)
        bottom = np.linalg.norm(pts[-1] - pts[-width])
        skew = float(top / max(bottom, 1.0))
        return float(center[0]), float(center[1]), math.sqrt(area), angle, skew

    def _distinct(self, key, pose):
        for old in self._poses[key]:
            center = math.hypot(pose[0] - old[0], pose[1] - old[1])
            scale = abs(pose[2] - old[2]) / max(old[2], 1e-6)
            delta = abs(pose[3] - old[3])
            angle = min(delta, 180 - delta)
            if (center < float(self.options.get("pose_center_fraction", 0.08))
                    and scale < float(self.options.get("pose_scale_fraction", 0.12))
                    and angle < float(self.options.get("pose_angle_degrees", 10))
                    and abs(pose[4] - old[4]) < 0.12):
                return False
        return True

    def _coverage(self, key):
        from utils import check_quadrant_coverage
        shape = self._shapes.get(key, (720, 1280))
        return check_quadrant_coverage(self._corners[key], shape)

    def _emit_coverage(self):
        for key in self.keys:
            self.coverage_changed.emit(key, self._coverage(key))

    def _goal_reached(self):
        """Count goal reached; fisheye additionally requires real quadrant coverage."""
        if len(self._captures) < self.target:
            return False
        if not self.fisheye:
            return True
        return all(self._coverage(key)["passed"] for key in self.keys)

    def _notify(self, message):
        """Emit a notice only when the text actually changes."""
        if message != self._last_notice:
            self._last_notice = message
            self.notice.emit(message)

    def _load_existing(self):
        folders = {key: self.data_dir / key if self.stereo else self.data_dir for key in self.keys}
        extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.JPG", "*.JPEG", "*.PNG", "*.BMP")
        names = [set(p.name for pattern in extensions for p in folder.glob(pattern))
                 for folder in folders.values()]
        for name in sorted(set.intersection(*names)):
            entries = {}
            for key, folder in folders.items():
                frame = cv2.imread(str(folder / name))
                if frame is None:
                    break
                _, corners = self._detect(frame)
                if corners is None:
                    break
                entries[key] = (corners, frame.shape)
            if len(entries) != len(self.keys):
                continue
            self._captures.append(name)
            for key, (corners, shape) in entries.items():
                self._corners[key].append(corners)
                self._shapes[key] = shape
                self._poses[key].append(self._pose(corners, shape))
        self.count_changed.emit(len(self._captures), self.target)
        self._emit_coverage()

    def _valid(self, key, gray, corners):
        if corners is None:
            self._previous.pop(key, None)
            self._stable_count[key] = 0
            return False
        points = corners.reshape(-1, 2)
        previous = self._previous.get(key)
        self._previous[key] = points.copy()
        jitter = float(self.options.get("stability_max_corner_jitter_px", 1.5))
        stable = previous is not None and float(np.sqrt(np.mean(np.sum((points - previous) ** 2, axis=1)))) <= jitter
        self._stable_count[key] = self._stable_count.get(key, 0) + 1 if stable else 1
        x, y, width, height = cv2.boundingRect(points.astype(np.float32))
        crop = gray[max(0, y):y + height, max(0, x):x + width]
        sharp = crop.size > 0 and cv2.Laplacian(crop, cv2.CV_64F).var() >= float(self.options.get("sharpness_min_variance", 35))
        return sharp and self._stable_count[key] >= int(self.options.get("stable_frames", 8)) and self._distinct(key, self._pose(corners, gray.shape))

    def _save(self, frames, corners):
        name = f"capture_{time.time_ns()}.jpg"
        paths = []
        staged = []
        try:
            for key in self.keys:
                folder = self.data_dir / key if self.stereo else self.data_dir
                path = folder / name
                temporary = folder / f".{name}.tmp.jpg"
                paths.append(path)
                staged.append(temporary)
                if not cv2.imwrite(str(temporary), frames[key], [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise RuntimeError(f"无法保存照片：{path}。检查目录权限和磁盘空间。")
            for temporary, path in zip(staged, paths):
                os.replace(temporary, path)
        except Exception:
            for path in staged + paths:
                path.unlink(missing_ok=True)
            raise
        self._captures.append(name)
        for key in self.keys:
            self._corners[key].append(corners[key].copy())
            self._shapes[key] = frames[key].shape
            self._poses[key].append(self._pose(corners[key], frames[key].shape))
            self._stable_count[key] = 0
        self.count_changed.emit(len(self._captures), self.target)
        self._emit_coverage()

    def run(self):
        caps = {}
        try:
            for key in self.keys:
                (self.data_dir / key if self.stereo else self.data_dir).mkdir(parents=True, exist_ok=True)
            devices = {"left": self.config.get("left_device"), "right": self.config.get("right_device")} if self.stereo else {"mono": self.config.get("mono_device", 0)}
            if any(value is None or value == "" for value in devices.values()):
                raise RuntimeError("双目设备未配置。请填写 stereo_left_device 和 stereo_right_device（或 left_device / right_device）。")
            if self.stereo and str(devices["left"]) == str(devices["right"]):
                raise RuntimeError("左右相机必须使用两个不同的设备。")
            self._load_existing()
            timeout = float(self.options.get("camera_read_timeout_seconds", 3))
            last_good = {}
            while not self._stop_requested:
                if self._goal_reached():
                    self.completed = True
                    break
                if not self._resume:
                    self.msleep(60)
                    continue
                if not caps:
                    try:
                        for key, device in devices.items():
                            caps[key] = self._camera(device)
                            last_good[key] = time.monotonic()
                        self._previous.clear()
                        self._stable_count.clear()
                        self._notify("相机已就绪。缓慢改变棋盘格位置、距离和倾斜角度，保持片刻后会自动保存。")
                    except Exception as exc:
                        for cap in caps.values():
                            cap.release()
                        caps.clear()
                        self._resume = False
                        self._notify(f"{exc} 采集已暂停，修复后按 Resume 重试。")
                        continue
                frames, corners, grays = {}, {}, {}
                grabbed = {key: cap.grab() for key, cap in caps.items()}
                for key, cap in caps.items():
                    ok, frame = cap.retrieve() if grabbed[key] else (False, None)
                    if ok and frame is not None:
                        expected = tuple(map(int, self.config.get("resolution", [1280, 720])))
                        if frame.shape[1::-1] != expected:
                            raise RuntimeError(f"相机 {key} 画面分辨率发生变化，请检查 resolution 配置。")
                        frames[key] = frame
                        last_good[key] = time.monotonic()
                missing = [key for key in self.keys if time.monotonic() - last_good[key] >= timeout]
                if missing:
                    for cap in caps.values():
                        cap.release()
                    caps.clear()
                    self._resume = False
                    self._notify(f"相机 {missing} 连续 {timeout:g} 秒无画面，采集已暂停。检查连接后按 Resume 重新连接。")
                    continue
                valid = {}
                for key, frame in frames.items():
                    grays[key], corners[key] = self._detect(frame)
                    valid[key] = self._valid(key, grays[key], corners[key])
                    shown = frame.copy()
                    if corners[key] is not None:
                        cv2.drawChessboardCorners(shown, tuple(self.config.get("pattern_size", [11, 8])), corners[key], True)
                    self.preview.emit(key, shown)
                if all(valid.get(key, False) for key in self.keys):
                    self._save(frames, corners)
                else:
                    self._notify("请保持棋盘格完整、清晰且稳定；移动到新的位置或改变角度后稍作停留。")
                self.msleep(12)
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            for cap in caps.values():
                cap.release()

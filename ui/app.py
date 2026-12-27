"""Four-mode PySide6 wizard for automatic camera calibration."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer, Signal, QUrl
from PySide6.QtGui import QDesktopServices, QFont, QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QMessageBox, QPushButton, QScrollArea, QSizePolicy, QStackedWidget,
                               QVBoxLayout, QWidget)
import cv2

try:
    from .capture import CaptureWorker
    from .camera_select import (CameraScanWorker, CameraSelection, normalize_device_path,
                                persist_selection)
except ImportError:
    from capture import CaptureWorker
    from camera_select import (CameraScanWorker, CameraSelection, normalize_device_path,
                               persist_selection)

MODES = (
    ("pinhole_mono", "针孔单目", "一台相机 · 30 张有效图片"),
    ("pinhole_stereo", "针孔双目", "左右相机 · 30 组有效配对"),
    ("fisheye_mono", "鱼眼单目", "一台相机 · 至少 10 张且四象限覆盖通过"),
    ("fisheye_stereo", "鱼眼双目", "左右相机 · 至少 10 组且双方四象限覆盖通过"),
)


class CalibrationWorker(QThread):
    log_line = Signal(str)
    done = Signal(object)

    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.config = config

    def run(self):
        try:
            from pipeline import run
            outcome = run(self.config, log=self.log_line.emit)
        except Exception as exc:
            outcome = exc
        self.done.emit(outcome)


class CameraCard(QFrame):
    clicked = Signal(str)

    def __init__(self, device, parent=None):
        super().__init__(parent)
        self.device = device
        self._role = None
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setCursor(Qt.CursorShape.PointingHandCursor if device.available else Qt.CursorShape.ArrowCursor)
        if not device.available:
            self.setEnabled(False)
        box = QVBoxLayout(self)
        self.preview_label = QLabel()
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(360, 200)
        self.preview_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self.preview_label.setStyleSheet("background:#15191f;color:#d8dee9;border:1px solid #303842")
        box.addWidget(self.preview_label, 1)
        self.title_label = QLabel()
        self.title_label.setStyleSheet("font-weight:600")
        self.title_label.setWordWrap(True)
        self.title_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.meta_label = QLabel()
        self.meta_label.setWordWrap(True)
        box.addWidget(self.title_label)
        box.addWidget(self.meta_label)
        self._update_texts()
        self._apply_style()

    def _update_texts(self):
        badge = {"left": "【左】", "right": "【右】", "mono": "【已选】"}.get(self._role, "")
        prefix = f"{badge} " if badge else ""
        self.title_label.setText(f"{prefix}{self.device.path} · {self.device.name}")
        if self.device.available:
            self.meta_label.setText(self.device.resolution)
        else:
            self.meta_label.setText(f"不可用：{self.device.reason}")

    def _apply_style(self):
        if not self.device.available:
            style = "CameraCard{border:1px dashed #9aa0a6;border-radius:10px}"
        elif self._role:
            style = "CameraCard{border:3px solid #2f7de1;border-radius:10px}"
        else:
            style = "CameraCard{border:1px solid #8a919c;border-radius:10px}"
        self.setStyleSheet(style)

    def set_role(self, role):
        self._role = role
        self._update_texts()
        self._apply_style()

    def set_frame(self, frame):
        if not self.device.available:
            return
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = image.shape
        qimage = QImage(image.data, width, height, int(image.strides[0]), QImage.Format.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qimage).scaled(
            self.preview_label.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation)
        self.preview_label.setPixmap(pixmap)

    def mousePressEvent(self, event):
        if self.device.available:
            self.clicked.emit(self.device.path)
        super().mousePressEvent(event)


class CalibrationWindow(QWidget):
    def __init__(self, config, root_dir, session_dir=None, config_path=None):
        super().__init__()
        self.settings = dict(config or {})
        self.options = self.settings.get("capture", {})
        if not isinstance(self.options, dict):
            raise ValueError("capture 配置必须是对象")
        for side in ("left", "right"):
            device = self.settings.get(f"{side}_device")
            if device is None or device == "":
                device = self.settings.get(f"stereo_{side}_device")
            self.settings[f"{side}_device"] = device
        self.root_dir = Path(root_dir).resolve()
        self.config_path = Path(config_path).resolve() if config_path else None
        self.session_dir = Path(session_dir).resolve() if session_dir else self._session_path()
        self.data_dir = self.session_dir / "data"
        self.output_dir = self.session_dir / "output"
        self.mode = None
        self.target = 30
        self.attempt = 0
        self.capture_worker = None
        self.calibration_worker = None
        self.camera_worker = None
        self.camera_cards = {}
        self.camera_selection = CameraSelection(False)
        self._camera_presets = {}
        self._threads = []
        self._closing = False
        self._pending_reason = ""
        self.coverage_state = {}
        self.setWindowTitle("相机标定")
        self.resize(1200, 820)
        self.stack = QStackedWidget(self)
        root = QVBoxLayout(self)
        root.addWidget(self.stack)
        self.stack.addWidget(self._mode_page())
        self.stack.addWidget(self._camera_page())
        self.stack.addWidget(self._capture_page())
        self.stack.addWidget(self._result_page())
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._check_capture)

    def _session_path(self):
        return self.root_dir / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    def _mode_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        title = QLabel("选择标定模式")
        title.setStyleSheet("font-size:36px;font-weight:700")
        layout.addWidget(title)
        layout.addWidget(QLabel("选择后只需移动相机或棋盘格。系统将自动保存清晰、稳定且姿态不同的画面。"))
        grid = QGridLayout()
        for index, (mode, label, detail) in enumerate(MODES):
            card = QFrame()
            card.setFrameShape(QFrame.Shape.StyledPanel)
            box = QVBoxLayout(card)
            name = QLabel(label)
            name.setStyleSheet("font-size:28px;font-weight:600")
            box.addWidget(name)
            box.addWidget(QLabel(detail))
            choose = QPushButton("选择并开始")
            choose.clicked.connect(lambda checked=False, selected=mode: self._begin(selected))
            box.addWidget(choose)
            grid.addWidget(card, index // 2, index % 2)
        layout.addLayout(grid)
        layout.addStretch()
        return page

    def _camera_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        title = QLabel("选择相机")
        title.setStyleSheet("font-size:36px;font-weight:700")
        layout.addWidget(title)
        self.camera_hint = QLabel()
        self.camera_hint.setWordWrap(True)
        layout.addWidget(self.camera_hint)
        self.camera_status = QLabel()
        self.camera_status.setWordWrap(True)
        layout.addWidget(self.camera_status)
        grid_host = QWidget()
        self.camera_grid = QGridLayout(grid_host)
        self.camera_grid.setSpacing(12)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(grid_host)
        layout.addWidget(scroll, 1)
        buttons = QHBoxLayout()
        back = QPushButton("返回模式选择")
        back.clicked.connect(self._leave_camera_page)
        refresh = QPushButton("刷新设备")
        refresh.clicked.connect(self._refresh_camera_page)
        self.camera_start_button = QPushButton("开始采集")
        self.camera_start_button.setEnabled(False)
        self.camera_start_button.clicked.connect(self._confirm_camera_selection)
        buttons.addWidget(back)
        buttons.addWidget(refresh)
        buttons.addStretch()
        buttons.addWidget(self.camera_start_button)
        layout.addLayout(buttons)
        return page

    def _capture_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.capture_title = QLabel()
        self.capture_title.setStyleSheet("font-size:32px;font-weight:700")
        layout.addWidget(self.capture_title)
        previews = QHBoxLayout()
        self.preview_labels = {}
        for key in ("mono", "left", "right"):
            label = QLabel(key)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setMinimumSize(240, 180)
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
            label.setStyleSheet("background:#15191f;color:#d8dee9;border:1px solid #46505c")
            self.preview_labels[key] = label
            previews.addWidget(label, 1)
        layout.addLayout(previews, 1)
        self.count_label = QLabel()
        self.coverage_label = QLabel()
        self.next_label = QLabel()
        self.status_label = QLabel()
        for label in (self.count_label, self.coverage_label, self.next_label, self.status_label):
            label.setWordWrap(True)
            layout.addWidget(label)
        buttons = QHBoxLayout()
        self.resume_button = QPushButton("Resume")
        self.resume_button.clicked.connect(self._resume)
        self.resume_button.hide()
        cancel = QPushButton("取消并退出（保留照片）")
        cancel.clicked.connect(self.close)
        buttons.addWidget(self.resume_button)
        buttons.addStretch()
        buttons.addWidget(cancel)
        layout.addLayout(buttons)
        return page

    def _result_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.result_title = QLabel()
        self.result_title.setStyleSheet("font-size:36px;font-weight:700")
        self.result_text = QLabel()
        self.result_text.setWordWrap(True)
        self.result_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.result_title)
        layout.addWidget(self.result_text)
        layout.addStretch()
        buttons = QHBoxLayout()
        self.open_button = QPushButton("打开结果目录")
        self.open_button.clicked.connect(self._open_directory)
        new_button = QPushButton("新建会话")
        new_button.clicked.connect(self._new_session)
        exit_button = QPushButton("退出")
        exit_button.clicked.connect(self.close)
        buttons.addWidget(self.open_button)
        buttons.addStretch()
        buttons.addWidget(new_button)
        buttons.addWidget(exit_button)
        layout.addLayout(buttons)
        return page

    def _open_directory(self):
        folder = self.output_dir if self.output_dir.exists() else self.session_dir
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
            QMessageBox.warning(self, "无法打开目录", f"请手动打开：{folder}")

    def _begin(self, mode):
        self.mode = mode
        self.target = int(self.options.get(
            "initial_fisheye_images" if mode.startswith("fisheye") else "initial_pinhole_images",
            10 if mode.startswith("fisheye") else 30,
        ))
        self.attempt = 0
        self._open_camera_page()

    def _preset_roles(self):
        presets = {}
        if self.mode.endswith("stereo"):
            for role, key in (("left", "left_device"), ("right", "right_device")):
                path = normalize_device_path(self.settings.get(key))
                if path:
                    presets[path] = role
        else:
            path = normalize_device_path(self.settings.get("mono_device"))
            if path:
                presets[path] = "mono"
        return presets

    def _open_camera_page(self):
        self.stack.setCurrentIndex(1)
        self.camera_selection = CameraSelection(self.mode.endswith("stereo"))
        self._camera_presets = self._preset_roles()
        self._start_camera_scan()

    def _refresh_camera_page(self):
        self.camera_selection = CameraSelection(self.mode.endswith("stereo"))
        self._camera_presets = self._preset_roles()
        self._start_camera_scan()

    def _start_camera_scan(self):
        self._stop_camera_worker()
        while self.camera_grid.count():
            item = self.camera_grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.camera_cards = {}
        self.camera_start_button.setEnabled(False)
        self.camera_status.setText("正在扫描 /dev/video* 设备…")
        self._refresh_camera_state()
        worker = CameraScanWorker(self.settings.get("resolution", [1280, 720]))
        self.camera_worker = worker
        self._threads.append(worker)
        worker.device_ready.connect(self._camera_device_ready)
        worker.frame_ready.connect(self._camera_frame_ready)
        worker.notice.connect(self.camera_status.setText)
        worker.finished.connect(self._camera_scan_finished)
        worker.start()

    def _stop_camera_worker(self):
        worker = self.camera_worker
        self.camera_worker = None
        if worker and worker.isRunning():
            worker.stop()
            worker.wait(3000)

    def _camera_device_ready(self, device):
        if self.sender() is not self.camera_worker:
            return
        card = CameraCard(device)
        card.clicked.connect(self._camera_clicked)
        position = len(self.camera_cards)
        self.camera_grid.addWidget(card, position // 2, position % 2)
        self.camera_cards[device.path] = card
        role = self._camera_presets.get(device.path)
        if role:
            self.camera_selection.assign(role, device.path, device.available)
        self._refresh_camera_cards()
        self._refresh_camera_state()

    def _camera_frame_ready(self, path, frame):
        if self.sender() is not self.camera_worker:
            return
        card = self.camera_cards.get(path)
        if card is not None:
            card.set_frame(frame)

    def _camera_clicked(self, path):
        card = self.camera_cards.get(path)
        if card is None or not card.device.available:
            return
        self.camera_selection.toggle(path, True)
        self._refresh_camera_cards()
        self._refresh_camera_state()

    def _refresh_camera_cards(self):
        for path, card in self.camera_cards.items():
            card.set_role(self.camera_selection.role(path))

    def _refresh_camera_state(self):
        selection = self.camera_selection
        self.camera_start_button.setEnabled(selection.complete())
        if not self.mode.endswith("stereo"):
            if selection.mono:
                self.camera_hint.setText(f"已选择 {selection.mono}。点击“开始采集”进入下一步，或点击已选卡片取消。")
            else:
                self.camera_hint.setText("点击要用于采集的相机画面。")
            return
        if not selection.left:
            self.camera_hint.setText("请先点击作为左相机的画面，再点击右相机画面。")
        elif not selection.right:
            self.camera_hint.setText(f"左相机：{selection.left}。请再点击右相机画面。")
        else:
            self.camera_hint.setText(f"左相机：{selection.left}；右相机：{selection.right}。点击已选卡片可取消重选。")

    def _camera_scan_finished(self):
        if self.sender() is not self.camera_worker:
            return
        if not self.camera_cards:
            self.camera_status.setText("未发现 /dev/video* 设备。请检查相机连接和权限后点击“刷新设备”。")
        else:
            self.camera_status.setText(f"扫描完成，共发现 {len(self.camera_cards)} 个设备节点。")

    def _confirm_camera_selection(self):
        selection = self.camera_selection
        if not selection.complete():
            return
        self._stop_camera_worker()
        stereo = self.mode.endswith("stereo")
        if stereo:
            self.settings["left_device"] = selection.left
            self.settings["right_device"] = selection.right
        else:
            self.settings["mono_device"] = selection.mono
        if self.config_path is not None:
            try:
                persist_selection(self.config_path, stereo, selection)
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "配置保存失败", f"相机选择仅在当前会话生效：{exc}")
        self._start_capture()

    def _leave_camera_page(self):
        self._stop_camera_worker()
        self.stack.setCurrentIndex(0)

    def _start_capture(self):
        if self._closing:
            return
        self.stack.setCurrentIndex(2)
        self.capture_title.setText(dict((m, name) for m, name, _ in MODES)[self.mode])
        self.count_label.setText(f"有效采集：正在读取 / {self.target}")
        self.coverage_state = {}
        self.coverage_label.setText("正在读取已保存照片的四象限覆盖…")
        self.next_label.setText("下一步：缓慢改变棋盘格位置、距离和倾斜角度，然后保持片刻。")
        self.status_label.setText(self._pending_reason or "正在连接相机…")
        self.resume_button.hide()
        for key, label in self.preview_labels.items():
            label.clear()
            label.setVisible((key != "mono") == self.mode.endswith("stereo"))
        worker = CaptureWorker(self.settings, self.mode, self.data_dir, self.target, self)
        self.capture_worker = worker
        self._threads.append(worker)
        worker.preview.connect(self._show_preview)
        worker.count_changed.connect(self._count_changed)
        worker.coverage_changed.connect(self._coverage_changed)
        worker.notice.connect(self._capture_notice)
        worker.failed.connect(self._capture_failed)
        worker.start()
        self.timer.start(150)

    def _show_preview(self, key, frame):
        if self._closing:
            return
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, channels = image.shape
        qimage = QImage(image.data, w, h, int(image.strides[0]), QImage.Format.Format_RGB888).copy()
        label = self.preview_labels[key]
        label.setPixmap(QPixmap.fromImage(qimage).scaled(label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def _count_changed(self, count, target):
        self.count_label.setText(f"有效采集：{count} / {target}" + (" 组" if self.mode.endswith("stereo") else " 张"))

    def _coverage_changed(self, key, report):
        self.coverage_state[key] = report
        keys = ("left", "right") if self.mode.endswith("stereo") else ("mono",)
        parts, missing = [], []
        for name in keys:
            coverage = self.coverage_state.get(name, {})
            cells = []
            for quadrant in coverage.get("quadrants", []):
                qname = quadrant["name"]
                images, ratio = quadrant["images"], quadrant["ratio"]
                mark = "✓" if quadrant["passed"] else "○"
                cells.append(f"{mark}{qname} {images}张 {ratio:.0%}")
                if not quadrant["passed"]:
                    missing.append((name, qname))
            parts.append(f"{name}：" + (" / ".join(cells) or "正在读取"))
        self.coverage_label.setText("四象限覆盖（每象限≥2张且角点占比≥10%）\n" + "\n".join(parts))
        if missing:
            name, quadrant = missing[0]
            self.next_label.setText(f"下一步：将棋盘格移向 {name} 相机画面的{quadrant}区域，改变距离或倾斜角度后停稳。")
        else:
            self.next_label.setText("四象限覆盖已通过。继续改变棋盘格位置、距离和倾斜角度。")

    def _capture_notice(self, message):
        if self._closing:
            return
        prefix = self._pending_reason + "\n" if self._pending_reason else ""
        self.status_label.setText(prefix + message)
        self.resume_button.setVisible("暂停" in message)

    def _capture_failed(self, message):
        self.timer.stop()
        self.status_label.setText(message)
        self.resume_button.show()
        self._pending_reason = message

    def _resume(self):
        if self.capture_worker and self.capture_worker.isRunning():
            self.capture_worker.resume()
        else:
            self._start_capture()
        self.resume_button.hide()

    def _check_capture(self):
        worker = self.capture_worker
        if not worker or worker.isRunning():
            return
        self.timer.stop()
        if self._closing or getattr(worker, "_ui_handled", False):
            return
        worker._ui_handled = True
        if not worker.completed:
            return
        if self.mode.startswith("fisheye"):
            keys = ("left", "right") if self.mode.endswith("stereo") else ("mono",)
            if any(not self.coverage_state.get(key, {}).get("passed", False) for key in keys):
                # CaptureWorker itself keeps running until coverage passes; this is only a guard
                # for a worker that ended early. Resume capture without raising the target.
                self._pending_reason = "鱼眼四象限覆盖不足；请按下一步提示补充缺失区域。"
                self._start_capture()
                return
        self._calibrate()

    def _calibrate(self):
        from pipeline import CalibrationConfig
        self.status_label.setText("正在后台执行标定，请稍候…")
        self._pending_reason = ""
        config = CalibrationConfig(
            model="fisheye" if self.mode.startswith("fisheye") else "pinhole",
            stereo=self.mode.endswith("stereo"), input_dir=str(self.data_dir),
            output_dir=str(self.output_dir), pattern_size=tuple(self.settings.get("pattern_size", [11, 8])),
            square_size=float(self.settings.get("square_size", 4.0)),
        )
        worker = CalibrationWorker(config, self)
        self.calibration_worker = worker
        self._threads.append(worker)
        worker.log_line.connect(self.status_label.setText)
        worker.done.connect(self._calibration_done)
        worker.start()

    def _calibration_done(self, outcome):
        if self._closing:
            return
        if isinstance(outcome, Exception):
            self._retry(f"标定计算失败：{outcome}")
            return
        metrics = "\n".join(f"{key}: {value:.4g}" if isinstance(value, (int, float)) else f"{key}: {value}"
                              for key, value in (outcome.metrics or {}).items() if value is not None)
        if outcome.success and outcome.acceptance_passed:
            self._show_result(True, f"{outcome.message}\n\n{metrics}\n\n结果目录：{self.output_dir}")
        else:
            reason = outcome.message if not outcome.success else "标定已计算并保存，但误差未达到验收标准。"
            self._retry(reason + ("\n" + metrics if metrics else ""))

    def _retry(self, reason):
        self.attempt += 1
        maximum = int(self.options.get("max_images", 100))
        increment = int(self.options.get("retry_increment", 10))
        if self.target >= maximum:
            self._show_result(False, f"已达到 {maximum} 张/组上限，当前数据仍未通过。\n{reason}\n\n照片：{self.data_dir}\n结果目录：{self.output_dir}")
            return
        self.target = min(maximum, self.target + increment)
        self._pending_reason = f"{reason}\n照片已保留，自动继续采集至 {self.target} 张/组。"
        QTimer.singleShot(500, self._start_capture)

    def _show_result(self, success, text):
        self.result_title.setText("标定完成" if success else "本次会话结束")
        self.result_text.setText(text)
        self.stack.setCurrentIndex(3)

    def _new_session(self):
        self._stop_camera_worker()
        self.session_dir = self._session_path()
        self.data_dir = self.session_dir / "data"
        self.output_dir = self.session_dir / "output"
        self._pending_reason = ""
        self.mode = None
        self.coverage_state = {}
        self.stack.setCurrentIndex(0)

    def closeEvent(self, event):
        self._closing = True
        self.timer.stop()
        if self.camera_worker and self.camera_worker.isRunning():
            self.camera_worker.stop()
        if self.capture_worker and self.capture_worker.isRunning():
            self.capture_worker.stop()
        if any(worker.isRunning() for worker in self._threads):
            event.ignore()
            self.setEnabled(False)
            self.status_label.setText("正在安全结束后台工作；已采集照片会保留。")
            QTimer.singleShot(100, self.close)
            return
        event.accept()


def launch(config, root_dir, session_dir=None, config_path=None):
    """Launch settings dict with optional explicit session directory; return Qt exit code."""
    root_path = Path(root_dir).resolve()
    for import_path in (str(root_path / "src"), str(root_path / "ui")):
        if import_path not in sys.path:
            sys.path.insert(0, import_path)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    font = QFont(app.font())
    font.setPointSize(14)
    app.setFont(font)
    window = CalibrationWindow(config, root_path, session_dir, config_path)
    window.show()
    app._calibration_window = window
    return app.exec()


def run(config_path, root_dir):
    """Load a JSON settings file and launch the calibration wizard."""
    path = Path(config_path).expanduser()
    with path.open("r", encoding="utf-8") as config_file:
        config = json.load(config_file)
    if not isinstance(config, dict):
        raise ValueError("配置文件顶层必须是 JSON 对象")
    return launch(config, root_dir, config_path=path)


def main(argv=None):
    parser = argparse.ArgumentParser(description="棋盘格相机标定")
    parser.add_argument("--config", required=True, help="相机标定配置 JSON 文件")
    args = parser.parse_args(argv)
    try:
        return run(args.config, Path(__file__).resolve().parent.parent)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        parser.error(f"无法启动标定界面：{exc}")


if __name__ == "__main__":
    raise SystemExit(main())

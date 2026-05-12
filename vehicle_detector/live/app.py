"""PySide6 live UI for SafeCross AI."""

from __future__ import annotations

import argparse
import json
from queue import Empty, Queue
from pathlib import Path
from threading import Event, Thread
from time import sleep

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QImage, QMouseEvent, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..config import DEFAULT_CONFIG_PATH
from ..geometry import Point
from .audio import WarningSoundPlayer
from .camera import CameraCapture, probe_cameras
from .processor import LiveProcessingResult, LiveProcessor, TrajectorySettings, WarningSettings


DEFAULT_LIVE_CALIBRATION = Path("configs/crosswalk_live.json")


class FrameView(QLabel):
    """Aspect-preserving image widget with click-to-frame coordinate mapping."""

    frame_clicked = Signal(float, float)

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(960, 540)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background: #111; color: #bbb;")
        self.setText("No camera frame")
        self._source_size: tuple[int, int] | None = None
        self._current_pixmap: QPixmap | None = None
        self._scaled_rect = QRect()

    def set_frame(self, frame: np.ndarray) -> None:
        if frame is None or not frame.size:
            return

        height, width = frame.shape[:2]
        self._source_size = (width, height)
        self._current_pixmap = _bgr_to_pixmap(frame)
        self._rescale_pixmap()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._rescale_pixmap()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        point = self.map_widget_to_frame(event.position().toPoint())
        if point is not None:
            self.frame_clicked.emit(point[0], point[1])
        super().mousePressEvent(event)

    def map_widget_to_frame(self, point: QPoint) -> Point | None:
        if self._source_size is None or self._scaled_rect.isNull():
            return None
        if not self._scaled_rect.contains(point):
            return None

        source_width, source_height = self._source_size
        x = (point.x() - self._scaled_rect.x()) * source_width / self._scaled_rect.width()
        y = (point.y() - self._scaled_rect.y()) * source_height / self._scaled_rect.height()
        return float(x), float(y)

    def _rescale_pixmap(self) -> None:
        if self._current_pixmap is None:
            return

        scaled = self._current_pixmap.scaled(
            self.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.setPixmap(scaled)
        x = (self.width() - scaled.width()) // 2
        y = (self.height() - scaled.height()) // 2
        self._scaled_rect = QRect(x, y, scaled.width(), scaled.height())


class CameraWorker(QThread):
    """Camera preview worker."""

    frame_ready = Signal(object, int, float)
    status = Signal(str)
    error = Signal(str)

    def __init__(self, *, camera_index: int, target_fps: float = 20.0) -> None:
        super().__init__()
        self.camera_index = camera_index
        self.target_fps = target_fps
        self._stop_requested = False

    def stop(self) -> None:
        self._stop_requested = True

    def run(self) -> None:
        try:
            camera = CameraCapture(self.camera_index)
        except Exception as exc:  # pragma: no cover - exercised manually
            self.error.emit(str(exc))
            return

        self.status.emit(
            f"Preview camera {self.camera_index}: {camera.width}x{camera.height} @ {camera.fps:.1f} FPS"
        )
        delay_s = 1.0 / self.target_fps if self.target_fps > 0 else 0.0
        try:
            while not self._stop_requested:
                sample = camera.read()
                if sample is None:
                    self.error.emit(f"Camera {self.camera_index} returned no frame.")
                    break
                frame, frame_index, timestamp_s = sample
                self.frame_ready.emit(frame, frame_index, timestamp_s)
                if delay_s:
                    sleep(delay_s)
        finally:
            camera.release()
            self.status.emit("Preview stopped.")


class LiveWorker:
    """Live camera + model worker.

    This intentionally uses a standard Python thread rather than QThread. On macOS,
    running Continuity Camera + OpenCV + PyTorch inside QThread can crash in native code.
    """

    def __init__(
        self,
        *,
        camera_index: int,
        calibration_path: str | Path,
        config_path: str | Path,
        device: str,
        tracker_config: str,
        target_fps: float,
        camera_size: tuple[int, int] | None,
        warning_settings: WarningSettings,
        trajectory_settings: TrajectorySettings,
    ) -> None:
        self.camera_index = camera_index
        self.calibration_path = Path(calibration_path)
        self.config_path = Path(config_path)
        self.device = device
        self.tracker_config = tracker_config
        self.target_fps = target_fps
        self.camera_size = camera_size
        self.warning_settings = warning_settings
        self.trajectory_settings = trajectory_settings
        self._stop_requested = Event()
        self._thread = Thread(target=self.run, name="SafeCrossLiveWorker", daemon=True)
        self.frames: Queue[LiveProcessingResult] = Queue(maxsize=1)
        self.statuses: Queue[str] = Queue()
        self.errors: Queue[str] = Queue()

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_requested.set()

    def wait(self, timeout_ms: int) -> None:
        self._thread.join(timeout_ms / 1000.0)

    def is_running(self) -> bool:
        return self._thread.is_alive()

    def run(self) -> None:
        camera = None
        try:
            self._emit_status("Loading YOLO tracker...")
            processor = LiveProcessor(
                calibration_path=self.calibration_path,
                config_path=self.config_path,
                device=self.device or "cpu",
                tracker_config=self.tracker_config,
                warning_settings=self.warning_settings,
                trajectory_settings=self.trajectory_settings,
            )
            self._emit_status("Opening camera...")
            camera = CameraCapture(
                self.camera_index,
                width=self.camera_size[0] if self.camera_size else None,
                height=self.camera_size[1] if self.camera_size else None,
            )
            requested = (
                f" requested {self.camera_size[0]}x{self.camera_size[1]},"
                if self.camera_size
                else ""
            )
            self._emit_status(
                f"Live camera {self.camera_index}:{requested} actual {camera.width}x{camera.height} "
                f"@ {camera.fps:.1f} FPS"
            )
        except Exception as exc:  # pragma: no cover - exercised manually
            self._emit_error(str(exc))
            return

        delay_s = 1.0 / self.target_fps if self.target_fps > 0 else 0.0
        missed_frames = 0
        try:
            while not self._stop_requested.is_set():
                sample = camera.read()
                if sample is None:
                    missed_frames += 1
                    if missed_frames >= 10:
                        self._emit_error(f"Camera {self.camera_index} returned no frame.")
                        break
                    sleep(0.05)
                    continue
                missed_frames = 0
                frame, frame_index, timestamp_s = sample
                try:
                    result = processor.process(
                        frame,
                        timestamp_s=timestamp_s,
                        source_frame_index=frame_index,
                    )
                except Exception as exc:  # pragma: no cover - exercised manually
                    self._emit_error(str(exc))
                    break
                self._put_latest(self.frames, result)
                if delay_s:
                    sleep(delay_s)
        finally:
            if camera is not None:
                camera.release()
            self._emit_status("Live processing stopped.")

    def _emit_status(self, message: str) -> None:
        self.statuses.put(message)

    def _emit_error(self, message: str) -> None:
        self.errors.put(message)

    def _put_latest(self, queue: Queue, value) -> None:
        if queue.full():
            try:
                queue.get_nowait()
            except Empty:
                pass
        queue.put(value)


class MainWindow(QMainWindow):
    """Main SafeCross live desktop window."""

    def __init__(
        self,
        *,
        camera_index: int,
        calibration_path: str | Path,
        config_path: str | Path,
        device: str,
    ) -> None:
        super().__init__()
        self.setWindowTitle("SafeCross AI Live")
        self.resize(1400, 850)

        self.config_path = Path(config_path)
        self.current_frame: np.ndarray | None = None
        self.frozen_frame: np.ndarray | None = None
        self.calibration_points: list[Point] = []
        self.calibration_source_size: tuple[int, int] | None = None
        self.preview_worker: CameraWorker | None = None
        self.live_worker: LiveWorker | None = None
        self.live_poll_timer = QTimer(self)
        self.live_poll_timer.setInterval(30)
        self.live_poll_timer.timeout.connect(self.poll_live_worker)
        self.warning_sound = WarningSoundPlayer()

        self.frame_view = FrameView()
        self.frame_view.frame_clicked.connect(self.handle_frame_click)

        controls = self._build_controls(camera_index, calibration_path, device)
        root = QWidget()
        layout = QHBoxLayout(root)
        layout.addWidget(self.frame_view, stretch=1)
        layout.addWidget(controls)
        self.setCentralWidget(root)
        self.load_calibration(silent=True)

    def _build_controls(self, camera_index: int, calibration_path: str | Path, device: str) -> QWidget:
        self.tabs = QTabWidget()
        self.tabs.setMinimumWidth(360)
        self.tabs.addTab(self._build_camera_tab(camera_index), "Camera")
        self.tabs.addTab(self._build_calibration_tab(calibration_path), "Calibration")
        self.tabs.addTab(self._build_live_tab(device), "Live")
        self.tabs.currentChanged.connect(self.refresh_display)
        return self.tabs

    def _build_camera_tab(self, camera_index: int) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        form = QFormLayout()
        self.camera_index_input = QSpinBox()
        self.camera_index_input.setRange(0, 20)
        self.camera_index_input.setValue(camera_index)
        form.addRow("Camera index", self.camera_index_input)
        layout.addLayout(form)

        refresh = QPushButton("Probe Cameras")
        refresh.clicked.connect(self.probe_cameras)
        start = QPushButton("Start Preview")
        start.clicked.connect(self.start_preview)
        stop = QPushButton("Stop Preview")
        stop.clicked.connect(self.stop_preview)

        layout.addWidget(refresh)
        layout.addWidget(start)
        layout.addWidget(stop)

        self.camera_status = QLabel("Camera not started.")
        self.camera_status.setWordWrap(True)
        self.probe_output = QPlainTextEdit()
        self.probe_output.setReadOnly(True)
        self.probe_output.setMaximumHeight(220)

        layout.addWidget(self.camera_status)
        layout.addWidget(self.probe_output)
        layout.addStretch(1)
        return tab

    def _build_calibration_tab(self, calibration_path: str | Path) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        path_group = QGroupBox("Calibration File")
        path_layout = QVBoxLayout(path_group)
        self.calibration_path_input = QLineEdit(str(calibration_path))
        path_layout.addWidget(self.calibration_path_input)

        path_buttons = QHBoxLayout()
        browse = QPushButton("Browse")
        browse.clicked.connect(self.browse_calibration)
        load = QPushButton("Load")
        load.clicked.connect(self.load_calibration)
        save = QPushButton("Save")
        save.clicked.connect(self.save_calibration)
        path_buttons.addWidget(browse)
        path_buttons.addWidget(load)
        path_buttons.addWidget(save)
        path_layout.addLayout(path_buttons)
        layout.addWidget(path_group)

        size_form = QFormLayout()
        self.world_width_input = QDoubleSpinBox()
        self.world_width_input.setRange(0.1, 1000.0)
        self.world_width_input.setValue(12.0)
        self.world_width_input.setDecimals(2)
        self.world_height_input = QDoubleSpinBox()
        self.world_height_input.setRange(0.1, 1000.0)
        self.world_height_input.setValue(3.5)
        self.world_height_input.setDecimals(2)
        size_form.addRow("World width", self.world_width_input)
        size_form.addRow("World height", self.world_height_input)
        layout.addLayout(size_form)

        freeze = QPushButton("Freeze Current Frame")
        freeze.clicked.connect(self.freeze_frame)
        resume = QPushButton("Resume Live Frame")
        resume.clicked.connect(self.resume_calibration_preview)
        undo = QPushButton("Undo Point")
        undo.clicked.connect(self.undo_point)
        reset = QPushButton("Reset Points")
        reset.clicked.connect(self.reset_points)

        layout.addWidget(freeze)
        layout.addWidget(resume)
        layout.addWidget(undo)
        layout.addWidget(reset)

        self.calibration_status = QLabel(self._points_status())
        self.calibration_status.setWordWrap(True)
        layout.addWidget(self.calibration_status)
        layout.addStretch(1)
        return tab

    def _build_live_tab(self, device: str) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        form = QFormLayout()
        self.device_input = QLineEdit(device)
        self.tracker_input = QLineEdit("bytetrack.yaml")
        self.live_fps_input = QDoubleSpinBox()
        self.live_fps_input.setRange(0.1, 60.0)
        self.live_fps_input.setValue(15.0)
        self.live_fps_input.setDecimals(1)
        form.addRow("Device", self.device_input)
        form.addRow("Tracker", self.tracker_input)
        form.addRow("Target FPS", self.live_fps_input)
        layout.addLayout(form)

        warning_group = QGroupBox("Warning Sensitivity")
        warning_form = QFormLayout(warning_group)
        self.warning_horizon_input = QDoubleSpinBox()
        self.warning_horizon_input.setRange(0.2, 10.0)
        self.warning_horizon_input.setValue(4.0)
        self.warning_horizon_input.setDecimals(1)
        self.warning_horizon_input.setSingleStep(0.1)

        self.warning_margin_input = QDoubleSpinBox()
        self.warning_margin_input.setRange(0.0, 5.0)
        self.warning_margin_input.setValue(0.05)
        self.warning_margin_input.setDecimals(2)
        self.warning_margin_input.setSingleStep(0.05)

        self.warning_stop_speed_input = QDoubleSpinBox()
        self.warning_stop_speed_input.setRange(0.0, 10.0)
        self.warning_stop_speed_input.setValue(1.0)
        self.warning_stop_speed_input.setDecimals(2)
        self.warning_stop_speed_input.setSingleStep(0.05)

        self.warning_entry_speed_input = QDoubleSpinBox()
        self.warning_entry_speed_input.setRange(0.0, 10.0)
        self.warning_entry_speed_input.setValue(1.0)
        self.warning_entry_speed_input.setDecimals(2)
        self.warning_entry_speed_input.setSingleStep(0.05)

        self.warning_grace_input = QDoubleSpinBox()
        self.warning_grace_input.setRange(0.0, 5.0)
        self.warning_grace_input.setValue(1.5)
        self.warning_grace_input.setDecimals(1)
        self.warning_grace_input.setSingleStep(0.1)

        self.warning_min_frames_input = QSpinBox()
        self.warning_min_frames_input.setRange(1, 10)
        self.warning_min_frames_input.setValue(3)

        self.warning_max_position_uncertainty_input = QDoubleSpinBox()
        self.warning_max_position_uncertainty_input.setRange(0.0, 100.0)
        self.warning_max_position_uncertainty_input.setValue(2.0)
        self.warning_max_position_uncertainty_input.setDecimals(2)
        self.warning_max_position_uncertainty_input.setSingleStep(0.1)

        self.warning_max_velocity_uncertainty_input = QDoubleSpinBox()
        self.warning_max_velocity_uncertainty_input.setRange(0.0, 100.0)
        self.warning_max_velocity_uncertainty_input.setValue(5.0)
        self.warning_max_velocity_uncertainty_input.setDecimals(2)
        self.warning_max_velocity_uncertainty_input.setSingleStep(0.1)

        warning_form.addRow("Prediction horizon (s)", self.warning_horizon_input)
        warning_form.addRow("Crosswalk margin", self.warning_margin_input)
        warning_form.addRow("Stop speed threshold", self.warning_stop_speed_input)
        warning_form.addRow("Entry speed threshold", self.warning_entry_speed_input)
        warning_form.addRow("Warning grace (s)", self.warning_grace_input)
        warning_form.addRow("Consecutive risky frames", self.warning_min_frames_input)
        warning_form.addRow("Max position uncertainty", self.warning_max_position_uncertainty_input)
        warning_form.addRow("Max velocity uncertainty", self.warning_max_velocity_uncertainty_input)
        layout.addWidget(warning_group)

        trajectory_group = QGroupBox("Trajectory Smoothing")
        trajectory_form = QFormLayout(trajectory_group)
        self.trajectory_use_kalman_input = QCheckBox("Use Kalman filter")
        self.trajectory_use_kalman_input.setChecked(True)

        self.trajectory_max_history_input = QSpinBox()
        self.trajectory_max_history_input.setRange(2, 200)
        self.trajectory_max_history_input.setValue(30)

        self.trajectory_min_velocity_input = QSpinBox()
        self.trajectory_min_velocity_input.setRange(2, 50)
        self.trajectory_min_velocity_input.setValue(3)

        self.trajectory_min_acceleration_input = QSpinBox()
        self.trajectory_min_acceleration_input.setRange(3, 80)
        self.trajectory_min_acceleration_input.setValue(8)

        self.trajectory_velocity_window_input = QSpinBox()
        self.trajectory_velocity_window_input.setRange(1, 80)
        self.trajectory_velocity_window_input.setValue(8)

        self.trajectory_acceleration_window_input = QSpinBox()
        self.trajectory_acceleration_window_input.setRange(1, 80)
        self.trajectory_acceleration_window_input.setValue(8)

        self.trajectory_stale_after_input = QDoubleSpinBox()
        self.trajectory_stale_after_input.setRange(0.1, 10.0)
        self.trajectory_stale_after_input.setValue(2.0)
        self.trajectory_stale_after_input.setDecimals(1)
        self.trajectory_stale_after_input.setSingleStep(0.1)

        self.trajectory_kalman_process_noise_input = QDoubleSpinBox()
        self.trajectory_kalman_process_noise_input.setRange(0.001, 100.0)
        self.trajectory_kalman_process_noise_input.setValue(0.5)
        self.trajectory_kalman_process_noise_input.setDecimals(3)
        self.trajectory_kalman_process_noise_input.setSingleStep(0.05)

        self.trajectory_kalman_measurement_noise_input = QDoubleSpinBox()
        self.trajectory_kalman_measurement_noise_input.setRange(0.001, 100.0)
        self.trajectory_kalman_measurement_noise_input.setValue(0.2)
        self.trajectory_kalman_measurement_noise_input.setDecimals(3)
        self.trajectory_kalman_measurement_noise_input.setSingleStep(0.05)

        trajectory_form.addRow(self.trajectory_use_kalman_input)
        trajectory_form.addRow("Max history", self.trajectory_max_history_input)
        trajectory_form.addRow("Min velocity samples", self.trajectory_min_velocity_input)
        trajectory_form.addRow("Min acceleration samples", self.trajectory_min_acceleration_input)
        trajectory_form.addRow("Velocity avg window", self.trajectory_velocity_window_input)
        trajectory_form.addRow("Acceleration avg window", self.trajectory_acceleration_window_input)
        trajectory_form.addRow("Drop stale after (s)", self.trajectory_stale_after_input)
        trajectory_form.addRow("Kalman process noise", self.trajectory_kalman_process_noise_input)
        trajectory_form.addRow("Kalman measurement noise", self.trajectory_kalman_measurement_noise_input)
        layout.addWidget(trajectory_group)

        start = QPushButton("Start Live Monitor")
        start.clicked.connect(self.start_live)
        stop = QPushButton("Stop Live Monitor")
        stop.clicked.connect(self.stop_live)
        layout.addWidget(start)
        layout.addWidget(stop)

        self.speaker_enabled = QCheckBox("Enable Speaker Alerts")
        test_speaker = QPushButton("Test Speaker")
        test_speaker.clicked.connect(self.play_warning_sound)
        layout.addWidget(self.speaker_enabled)
        layout.addWidget(test_speaker)

        self.live_status = QLabel("Live monitor stopped.")
        self.live_status.setWordWrap(True)
        self.warning_status = QLabel("Warning: inactive")
        self.stats_status = QLabel("Tracks: 0")
        self.settings_status = QLabel("Settings: not running")
        for label in (self.live_status, self.warning_status, self.stats_status, self.settings_status):
            label.setWordWrap(True)
            layout.addWidget(label)

        layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(tab)
        return scroll

    def probe_cameras(self) -> None:
        self.probe_output.setPlainText("Probing cameras...")
        QApplication.processEvents()
        results = probe_cameras(max_index=6, snapshot_dir="tmp/camera_probe")
        lines = []
        for result in results:
            if not result.opened:
                lines.append(f"{result.index}: unavailable")
                continue
            lines.append(
                f"{result.index}: {result.width}x{result.height} @ {result.fps:.1f} FPS "
                f"read_ok={result.read_ok}"
            )
        self.probe_output.setPlainText("\n".join(lines))

    def start_preview(self) -> None:
        if self.live_worker is not None:
            self.show_error("Stop live monitoring before starting preview.")
            return
        self.stop_preview()
        self.preview_worker = CameraWorker(camera_index=self.camera_index_input.value())
        self.preview_worker.frame_ready.connect(self.handle_preview_frame)
        self.preview_worker.status.connect(self.camera_status.setText)
        self.preview_worker.error.connect(self.show_error)
        self.preview_worker.start()

    def stop_preview(self) -> None:
        if self.preview_worker is None:
            return
        self.preview_worker.stop()
        self.preview_worker.wait(1500)
        self.preview_worker = None

    def handle_preview_frame(self, frame: np.ndarray, _frame_index: int, _timestamp_s: float) -> None:
        self.current_frame = frame
        if self.tabs.currentIndex() == 1 and self.frozen_frame is not None:
            return
        if self.tabs.currentIndex() == 1:
            self.frame_view.set_frame(self._calibration_overlay(frame))
        else:
            self.frame_view.set_frame(frame)

    def freeze_frame(self) -> None:
        if self.current_frame is None:
            self.show_error("Start preview before freezing a calibration frame.")
            return
        self.frozen_frame = self.current_frame.copy()
        self.refresh_display()

    def resume_calibration_preview(self) -> None:
        self.frozen_frame = None
        self.refresh_display()

    def handle_frame_click(self, x: float, y: float) -> None:
        if self.tabs.currentIndex() != 1:
            return
        if self.frozen_frame is None:
            if self.current_frame is None:
                self.show_error("Start preview before selecting calibration points.")
                return
            self.frozen_frame = self.current_frame.copy()
        if len(self.calibration_points) >= 4:
            self.show_error("Four calibration points are already selected. Reset or undo to change them.")
            return
        self.calibration_points.append((x, y))
        self.refresh_display()

    def undo_point(self) -> None:
        if self.calibration_points:
            self.calibration_points.pop()
        self.refresh_display()

    def reset_points(self) -> None:
        self.calibration_points.clear()
        self.refresh_display()

    def browse_calibration(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select calibration JSON",
            str(Path(self.calibration_path_input.text()).parent),
            "JSON files (*.json);;All files (*)",
        )
        if path:
            self.calibration_path_input.setText(path)

    def load_calibration(self, *, silent: bool = False) -> None:
        path = Path(self.calibration_path_input.text())
        if not path.exists():
            if not silent:
                self.show_error(f"Calibration file does not exist: {path}")
            return
        try:
            values = json.loads(path.read_text())
            points = values["image_points"]
            if len(points) != 4:
                raise ValueError("image_points must contain four points.")
            self.calibration_points = [(float(x), float(y)) for x, y in points]
            frame_size = values.get("frame_size")
            self.calibration_source_size = (
                (int(frame_size[0]), int(frame_size[1]))
                if frame_size and len(frame_size) == 2
                else None
            )
            world_size = values.get("world_size", [12.0, 3.5])
            self.world_width_input.setValue(float(world_size[0]))
            self.world_height_input.setValue(float(world_size[1]))
        except Exception as exc:
            if not silent:
                self.show_error(f"Could not load calibration: {exc}")
            return
        self.refresh_display()

    def save_calibration(self) -> bool:
        if len(self.calibration_points) != 4:
            self.show_error("Select exactly four crosswalk points before saving.")
            return False

        path = Path(self.calibration_path_input.text())
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = self.frozen_frame if self.frozen_frame is not None else self.current_frame
        if frame is not None:
            height, width = frame.shape[:2]
            self.calibration_source_size = (width, height)
        values = {
            "description": (
                "Live SafeCross crosswalk calibration. Points are ordered top-left, "
                "top-right, bottom-right, bottom-left in the crosswalk ground plane."
            ),
            "image_points": [[round(x, 3), round(y, 3)] for x, y in self.calibration_points],
            "frame_size": list(self.calibration_source_size) if self.calibration_source_size else None,
            "world_size": [self.world_width_input.value(), self.world_height_input.value()],
        }
        path.write_text(json.dumps(values, indent=2) + "\n")
        self.calibration_status.setText(f"Saved {path}\n{self._points_status()}")
        return True

    def start_live(self) -> None:
        if self.live_worker is not None:
            return
        calibration_path = Path(self.calibration_path_input.text())
        if self.calibration_points:
            if not self.save_calibration():
                return
        elif not calibration_path.exists():
            if not self.save_calibration():
                return

        self.stop_preview()
        self.live_worker = LiveWorker(
            camera_index=self.camera_index_input.value(),
            calibration_path=calibration_path,
            config_path=self.config_path,
            device=self.device_input.text().strip() or "cpu",
            tracker_config=self.tracker_input.text().strip() or "bytetrack.yaml",
            target_fps=self.live_fps_input.value(),
            camera_size=self.calibration_source_size,
            warning_settings=self._warning_settings(),
            trajectory_settings=self._trajectory_settings(),
        )
        self.live_worker.start()
        self.live_poll_timer.start()
        self.live_status.setText("Starting live monitor...")

    def stop_live(self) -> None:
        if self.live_worker is None:
            return
        self.live_poll_timer.stop()
        self.live_worker.stop()
        self.live_worker.wait(2500)
        self.live_worker = None
        self.live_status.setText("Live monitor stopped.")

    def poll_live_worker(self) -> None:
        worker = self.live_worker
        if worker is None:
            self.live_poll_timer.stop()
            return

        while True:
            try:
                status = worker.statuses.get_nowait()
            except Empty:
                break
            self.live_status.setText(status)

        error_message = None
        while True:
            try:
                error_message = worker.errors.get_nowait()
            except Empty:
                break

        latest_result = None
        while True:
            try:
                latest_result = worker.frames.get_nowait()
            except Empty:
                break
        if latest_result is not None:
            self.handle_live_result(latest_result)

        if error_message is not None:
            self.stop_live()
            self.show_error(error_message)
            return

        if not worker.is_running():
            self.live_poll_timer.stop()
            self.live_worker = None

    def handle_live_result(self, result: LiveProcessingResult) -> None:
        self.frame_view.set_frame(result.annotated_frame)
        risky_ids = [risk.track_id for risk in result.warning.risks]
        warning_text = "active" if result.warning.active else "inactive"
        self.warning_status.setText(f"Warning: {warning_text} | risky tracks: {risky_ids}")
        height, width = result.annotated_frame.shape[:2]
        frame_note = f"frame={width}x{height}"
        if self.calibration_source_size and self.calibration_source_size != (width, height):
            frame_note += (
                f" | calibration={self.calibration_source_size[0]}x{self.calibration_source_size[1]}"
                " rescaled"
            )
        self.stats_status.setText(
            f"Tracks: {len(result.states)} | "
            f"predictions={len(result.warning.predictions)} | "
            f"processing={result.processing_time_s * 1000:.0f} ms | "
            f"fps={result.processing_fps:.2f} | "
            f"source_frame={result.source_frame_index} | "
            f"{frame_note} | "
            f"{self._uncertainty_summary(result.states)}"
        )
        settings = result.warning_settings
        self.settings_status.setText(
            "Settings seen by processor: "
            f"horizon={settings.horizon_s:.1f}s, "
            f"margin={settings.margin:.2f}, "
            f"stop_speed={settings.stop_speed:.2f}, "
            f"entry_speed={settings.entry_speed:.2f}, "
            f"grace={settings.grace_s:.1f}s, "
            f"min_frames={settings.min_risky_frames}, "
            f"max_pos_unc={_format_optional(settings.max_position_uncertainty)}, "
            f"max_vel_unc={_format_optional(settings.max_velocity_uncertainty)}\n"
            "Trajectory smoothing: "
            f"model={'kalman_constant_acceleration' if result.trajectory_settings.use_kalman else 'finite_difference'}, "
            f"history={result.trajectory_settings.max_history}, "
            f"min_v={result.trajectory_settings.min_velocity_samples}, "
            f"min_a={result.trajectory_settings.min_acceleration_samples}, "
            f"v_window={result.trajectory_settings.velocity_window}, "
            f"a_window={result.trajectory_settings.acceleration_window}, "
            f"stale={result.trajectory_settings.stale_after_s:.1f}s, "
            f"q={result.trajectory_settings.kalman_process_noise:.3f}, "
            f"r={result.trajectory_settings.kalman_measurement_noise:.3f}"
        )

        if result.warning.active and self.speaker_enabled.isChecked():
            if not self.warning_sound.play():
                self.live_status.setText(f"Could not play warning sound: {self.warning_sound.sound_path}")
        else:
            self.warning_sound.stop()

    def play_warning_sound(self) -> None:
        if not self.warning_sound.play():
            self.show_error(f"Could not play warning sound: {self.warning_sound.sound_path}")

    def refresh_display(self) -> None:
        if self.tabs.currentIndex() == 1:
            frame = self.frozen_frame if self.frozen_frame is not None else self.current_frame
            if frame is not None:
                self.frame_view.set_frame(self._calibration_overlay(frame))
            self.calibration_status.setText(self._points_status())

    def _calibration_overlay(self, frame: np.ndarray) -> np.ndarray:
        output = frame.copy()
        points = [(int(round(x)), int(round(y))) for x, y in self.calibration_points]
        if len(points) >= 2:
            color = (40, 210, 240)
            cv2.polylines(
                output,
                [np.array(points, dtype=np.int32)],
                isClosed=len(points) == 4,
                color=color,
                thickness=3,
                lineType=cv2.LINE_AA,
            )
            if len(points) == 4:
                overlay = output.copy()
                cv2.fillPoly(overlay, [np.array(points, dtype=np.int32)], (0, 180, 255))
                cv2.addWeighted(overlay, 0.18, output, 0.82, 0, output)
        for index, point in enumerate(points, start=1):
            cv2.circle(output, point, 8, (40, 40, 235), -1, lineType=cv2.LINE_AA)
            cv2.putText(
                output,
                str(index),
                (point[0] + 10, point[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return output

    def _points_status(self) -> str:
        labels = ["top-left", "top-right", "bottom-right", "bottom-left"]
        lines = [f"Click points in order: {', '.join(labels)}."]
        for index, point in enumerate(self.calibration_points):
            lines.append(f"{index + 1}. {labels[index]}: ({point[0]:.1f}, {point[1]:.1f})")
        lines.append(f"Selected {len(self.calibration_points)}/4 points.")
        if self.calibration_source_size:
            lines.append(
                f"Calibration frame: {self.calibration_source_size[0]}x{self.calibration_source_size[1]}"
            )
        return "\n".join(lines)

    def _warning_settings(self) -> WarningSettings:
        max_position_uncertainty = self.warning_max_position_uncertainty_input.value()
        max_velocity_uncertainty = self.warning_max_velocity_uncertainty_input.value()
        return WarningSettings(
            horizon_s=self.warning_horizon_input.value(),
            stop_speed=self.warning_stop_speed_input.value(),
            entry_speed=self.warning_entry_speed_input.value(),
            margin=self.warning_margin_input.value(),
            grace_s=self.warning_grace_input.value(),
            min_risky_frames=self.warning_min_frames_input.value(),
            max_position_uncertainty=max_position_uncertainty if max_position_uncertainty > 0 else None,
            max_velocity_uncertainty=max_velocity_uncertainty if max_velocity_uncertainty > 0 else None,
        )

    def _trajectory_settings(self) -> TrajectorySettings:
        max_history = self.trajectory_max_history_input.value()
        min_velocity_samples = self.trajectory_min_velocity_input.value()
        min_acceleration_samples = self.trajectory_min_acceleration_input.value()
        velocity_window = min(self.trajectory_velocity_window_input.value(), max(1, max_history - 1))
        acceleration_window = min(self.trajectory_acceleration_window_input.value(), max(1, max_history - 2))

        return TrajectorySettings(
            use_kalman=self.trajectory_use_kalman_input.isChecked(),
            max_history=max_history,
            min_velocity_samples=min(min_velocity_samples, max_history),
            min_acceleration_samples=min(min_acceleration_samples, max_history),
            velocity_window=velocity_window,
            acceleration_window=acceleration_window,
            stale_after_s=self.trajectory_stale_after_input.value(),
            kalman_process_noise=self.trajectory_kalman_process_noise_input.value(),
            kalman_measurement_noise=self.trajectory_kalman_measurement_noise_input.value(),
        )

    def _uncertainty_summary(self, states) -> str:
        position_values = [state.position_uncertainty for state in states if state.position_uncertainty is not None]
        velocity_values = [state.velocity_uncertainty for state in states if state.velocity_uncertainty is not None]
        acceleration_values = [
            (state.acceleration[0] ** 2 + state.acceleration[1] ** 2) ** 0.5
            for state in states
            if state.acceleration is not None
        ]
        if not position_values and not velocity_values and not acceleration_values:
            return "uncertainty=n/a"

        parts = []
        if acceleration_values:
            parts.append(f"max_acc={max(acceleration_values):.2f}")
        if position_values:
            parts.append(f"max_pos_unc={max(position_values):.2f}")
        if velocity_values:
            parts.append(f"max_vel_unc={max(velocity_values):.2f}")
        return ", ".join(parts)

    def show_error(self, message: str) -> None:
        self.camera_status.setText(message)
        self.live_status.setText(message)
        QMessageBox.warning(self, "SafeCross AI", message)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self.stop_preview()
        self.stop_live()
        self.warning_sound.stop()
        event.accept()


def _bgr_to_pixmap(frame: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    contiguous = np.ascontiguousarray(rgb)
    height, width, channels = contiguous.shape
    image = QImage(contiguous.data, width, height, channels * width, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(image)


def _format_optional(value: float | None) -> str:
    return "off" if value is None else f"{value:.2f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-index", type=int, default=2)
    parser.add_argument("--calibration", default=str(DEFAULT_LIVE_CALIBRATION))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    app = QApplication([])
    window = MainWindow(
        camera_index=args.camera_index,
        calibration_path=args.calibration,
        config_path=args.config,
        device=args.device,
    )
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

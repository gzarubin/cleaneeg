"""Scrollable 21-channel viewer.

The band-passed signal is drawn in black until rASR is applied, then in gray
under the green corrected traces. Before calibration finishes, the library
output is zero, so that stretch is drawn from the uncorrected signal.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtGui, QtWidgets

from eeg.config import (
    CORRECTED_DIR,
    DEFAULT_SENSITIVITY_UV,
    DEFAULT_WINDOW_S,
    DISPLAY_POINTS,
    INITIAL_VIEW_S,
    RASR_CALIBRATION_DURATION_S,
    RASR_CALIBRATION_MIN_S,
    RASR_CALIBRATION_START_S,
    RASR_CUTOFF_MAX,
    RASR_CUTOFF_MIN,
    RASR_DEFAULT_CUTOFF,
    SENSITIVITY_UV,
    WINDOW_SECONDS,
)
from eeg.io import Recording, load_recording, save_corrected_volts
from eeg.rasr import RasrStream, apply_rasr

PLOT_BACKGROUND = "#2d2d2d"
RAW_COLOR = (228, 228, 228)
RAW_COLOR_UNDER = (150, 150, 150)
CORRECTED_COLOR = (0, 190, 0)
_ART_STEP_S = 1.2

pg.setConfigOptions(antialias=True, background="#ffffff", foreground="#1a1a1a")


def format_clock(seconds: float) -> str:
    if not np.isfinite(seconds) or seconds < 0:
        seconds = 0.0
    tenths = int(round(seconds * 10))
    frac = tenths % 10
    whole = tenths // 10
    minutes, secs = divmod(whole, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}.{frac}"
    return f"{minutes}:{secs:02d}.{frac}"


def _envelope_channels(i0: int, values: np.ndarray, sample_rate: float, target: int):
    """Return time (s) and values shaped (channels, points).

    Pages that fit the display keep every sample and share one time axis.
    Longer pages keep the min and max of each bucket so spikes stay visible.
    """
    n_channels, count = values.shape
    if count <= target:
        time = (i0 + np.arange(count, dtype=np.float64)) / sample_rate
        return time, values

    pairs = max(1, target // 2)
    bucket = int(np.ceil(count / pairs))
    usable = (count // bucket) * bucket
    shaped = values[:, :usable].reshape(n_channels, -1, bucket)
    n_pairs = shaped.shape[1]
    argmin = shaped.argmin(axis=2)
    argmax = shaped.argmax(axis=2)
    first_is_min = argmin <= argmax
    pair_index = np.arange(n_pairs)
    channel_index = np.arange(n_channels)[:, None]
    mins = shaped[channel_index, pair_index, argmin]
    maxs = shaped[channel_index, pair_index, argmax]
    base = np.arange(n_pairs, dtype=np.float64) * bucket
    time_min = (i0 + base + argmin) / sample_rate
    time_max = (i0 + base + argmax) / sample_rate

    out_t = np.empty((n_channels, n_pairs * 2), dtype=np.float64)
    out_y = np.empty((n_channels, n_pairs * 2), dtype=np.float32)
    out_t[:, 0::2] = np.where(first_is_min, time_min, time_max)
    out_t[:, 1::2] = np.where(first_is_min, time_max, time_min)
    out_y[:, 0::2] = np.where(first_is_min, mins, maxs)
    out_y[:, 1::2] = np.where(first_is_min, maxs, mins)
    if usable < count:
        tail = (i0 + np.arange(usable, count, dtype=np.float64)) / sample_rate
        out_t = np.concatenate((out_t, np.broadcast_to(tail, (n_channels, tail.size))), axis=1)
        out_y = np.concatenate((out_y, values[:, usable:]), axis=1)
    return out_t, out_y


class TimeAxis(pg.AxisItem):
    def tickStrings(self, values, scale, spacing):
        labels = []
        for value in values:
            if not np.isfinite(value):
                labels.append("")
                continue
            whole = int(round(value)) if spacing >= 0.8 else value
            if spacing >= 0.8:
                minutes, secs = divmod(max(0, whole), 60)
                labels.append(f"{minutes}:{secs:02d}")
            else:
                labels.append(format_clock(max(0.0, float(value))))
        return labels


class _RasrThread(QtCore.QThread):
    progress = QtCore.pyqtSignal(int, int)
    succeeded = QtCore.pyqtSignal(object, float, int, int)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, microvolts: np.ndarray, cutoff: float, calibration_start_s: int, calibration_end_s: int):
        super().__init__()
        self._microvolts = microvolts
        self._cutoff = cutoff
        self._calibration_start_s = int(calibration_start_s)
        self._calibration_end_s = int(calibration_end_s)
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            def on_progress(done: int, total: int):
                self.progress.emit(done, total)
                return not self._cancel

            result = apply_rasr(
                self._microvolts,
                self._cutoff,
                on_progress=on_progress,
                calibration_start_s=self._calibration_start_s,
                calibration_duration_s=self._calibration_end_s - self._calibration_start_s,
            )
            if self._cancel:
                return
            self.succeeded.emit(result, self._cutoff, self._calibration_start_s, self._calibration_end_s)
        except InterruptedError:
            return
        except Exception as exc:
            self.failed.emit(str(exc))


class _WheelEater(QtCore.QObject):
    """Keep the toolbar from changing a combo when the mouse wheel is used to scroll."""

    def eventFilter(self, watched, event):
        if event.type() == QtCore.QEvent.Type.Wheel:
            event.ignore()
            return True
        return False


class _ColoredTraces(pg.GraphicsObject):
    """All colored channels in one paint. Separate curves were too slow to animate."""

    def __init__(self) -> None:
        super().__init__()
        self._paths: list[QtGui.QPainterPath] = []
        self._pens: list[QtGui.QPen] = []
        self._bounds = QtCore.QRectF()

    def boundingRect(self) -> QtCore.QRectF:
        return self._bounds

    def set_traces(self, time: np.ndarray, series: np.ndarray, pens: list[QtGui.QPen]) -> None:
        paths: list[QtGui.QPainterPath] = []
        for index in range(series.shape[0]):
            x = time if time.ndim == 1 else time[index]
            paths.append(
                pg.functions.arrayToQPath(
                    np.ascontiguousarray(x, dtype=np.float64),
                    np.ascontiguousarray(series[index], dtype=np.float64),
                    connect="all",
                    finiteCheck=False,
                )
            )
        xmin = float(np.min(time))
        xmax = float(np.max(time))
        ymin = float(np.min(series))
        ymax = float(np.max(series))
        self.prepareGeometryChange()
        self._paths = paths
        self._pens = pens
        self._bounds = QtCore.QRectF(xmin, ymin - 1.0, max(xmax - xmin, 1e-6), max(ymax - ymin, 1e-6) + 2.0)
        self.update()

    def clear(self) -> None:
        self.prepareGeometryChange()
        self._paths = []
        self._pens = []
        self._bounds = QtCore.QRectF()
        self.update()

    def paint(self, painter, option, widget) -> None:
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, False)
        for path, pen in zip(self._paths, self._pens):
            painter.setPen(pen)
            painter.drawPath(path)


class EegPlot(pg.PlotWidget):
    def __init__(self, window: "EegWindow"):
        super().__init__(axisItems={"bottom": TimeAxis(orientation="bottom")})
        self._window = window
        self._drag_x: float | None = None
        self._drag_pos = 0
        self.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)
        self.setMouseEnabled(x=False, y=False)
        self.getViewBox().setMenuEnabled(False)

    def wheelEvent(self, event):
        self._window.on_wheel(event)
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._drag_x = float(event.position().x())
            self._drag_pos = self._window.position
            self.setCursor(QtCore.Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_x is not None and event.buttons() & QtCore.Qt.MouseButton.LeftButton:
            delta = float(event.position().x()) - self._drag_x
            self._window.drag_scroll(self._drag_pos, delta, max(1.0, float(self.width())))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._drag_x = None
        self.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)
        self._window.flush_scroll()
        super().mouseReleaseEvent(event)


class EegWindow(QtWidgets.QMainWindow):
    def __init__(self, recording: Recording):
        super().__init__()
        self.recording = recording
        self.fs = float(recording.sample_rate_hz)
        self.n_samples = recording.n_samples
        self.n_channels = recording.n_channels
        self.names = recording.names
        self.data = recording.microvolts
        self.win_samples = int(round(DEFAULT_WINDOW_S * self.fs))
        self.max_pos = 0
        self._pos = 0
        self._drawn = False
        self.sensitivity_uv = float(DEFAULT_SENSITIVITY_UV)
        self._y_min = -0.65
        self._y_max = self.n_channels - 0.35
        self.corrected: np.ndarray | None = None
        self._applied_cutoff: float | None = None
        self._rasr_thread: _RasrThread | None = None
        self._rasr_progress: QtWidgets.QProgressDialog | None = None
        self._rasr_ok_this_run = False
        self._rasr_banner_before = "rASR off"
        self._scroll_timer = QtCore.QTimer(self)
        self._scroll_timer.setSingleShot(True)
        self._scroll_timer.timeout.connect(self.flush_scroll)
        self._queued_pos: int | None = None
        self._queued_from_scroll = False
        self._calibration_end = int((RASR_CALIBRATION_START_S + RASR_CALIBRATION_DURATION_S) * self.fs)
        self._pack: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._play_when_done = False
        self._play_active = False
        self._full_session_corrected = False
        self._export_was_ready = False
        self._spectra_window = None
        self._aeeg_window = None
        self._stream: RasrStream | None = None
        self._reveal_start: int | None = None
        self._play_phase = "calibrate"
        self._play_index = 0
        self._play_edge = 0
        self._play_origin = 0
        self._play_cal_limit = 0
        self._play_cal_count = 0
        self._cal_end_sample = self._calibration_end
        self._reveal_end: int | None = None
        self._rasr_step = max(1, int(round(self.fs)) // 10)
        self._rasr_window = max(self._rasr_step, int(round(self.fs)) // 2)
        self._play_timer = QtCore.QTimer(self)
        self._play_timer.setSingleShot(True)
        self._play_timer.timeout.connect(self._on_play_tick)
        self.offsets = (self.n_channels - 1 - np.arange(self.n_channels)).astype(np.float32)

        self.setWindowTitle(self._title())
        self.resize(1480, 920)
        self.setMinimumSize(1000, 640)

        self._wheel_eater = _WheelEater(self)
        self._build_toolbar()
        self._build_plot()
        self._build_shortcuts()

        self._apply_window(DEFAULT_WINDOW_S)
        initial = int(round(min(INITIAL_VIEW_S, max(0.0, recording.duration_s - DEFAULT_WINDOW_S)) * self.fs))
        self.set_position(initial)

    def _title(self) -> str:
        return (
            f"EEG 21 ch  —  {self.recording.folder}  —  "
            f"{format_clock(self.recording.duration_s)}  —  "
            + ", ".join(self.recording.filter_labels)
        )

    def _build_toolbar(self) -> None:
        toolbar = QtWidgets.QToolBar()
        toolbar.setMovable(False)
        toolbar.setIconSize(QtCore.QSize(16, 16))
        self.addToolBar(toolbar)

        toolbar.addWidget(QtWidgets.QLabel("Window"))
        self.window_combo = QtWidgets.QComboBox()
        for seconds in WINDOW_SECONDS:
            self.window_combo.addItem(f"{seconds:g} s", seconds)
        self.window_combo.setCurrentIndex(WINDOW_SECONDS.index(DEFAULT_WINDOW_S))
        self.window_combo.setToolTip("Length of the page on screen")
        self.window_combo.installEventFilter(self._wheel_eater)
        self.window_combo.currentIndexChanged.connect(self._on_window_changed)
        toolbar.addWidget(self.window_combo)

        toolbar.addWidget(QtWidgets.QLabel("  Scale"))
        self.scale_combo = QtWidgets.QComboBox()
        for microvolts in SENSITIVITY_UV:
            self.scale_combo.addItem(f"{microvolts:g} µV", microvolts)
        self.scale_combo.setCurrentIndex(SENSITIVITY_UV.index(DEFAULT_SENSITIVITY_UV))
        self.scale_combo.setToolTip("Microvolts between two channel baselines. Up / Down changes it.")
        self.scale_combo.installEventFilter(self._wheel_eater)
        self.scale_combo.currentIndexChanged.connect(self._on_scale_changed)
        toolbar.addWidget(self.scale_combo)

        toolbar.addWidget(QtWidgets.QLabel("  Position"))
        self.position_box = QtWidgets.QDoubleSpinBox()
        self.position_box.setDecimals(1)
        self.position_box.setSuffix(" s")
        self.position_box.setSingleStep(1.0)
        self.position_box.setRange(0.0, max(0.0, self.recording.duration_s))
        self.position_box.setKeyboardTracking(False)
        self.position_box.setToolTip("Time at the left edge of the page")
        self.position_box.installEventFilter(self._wheel_eater)
        self.position_box.valueChanged.connect(self._on_position_edited)
        toolbar.addWidget(self.position_box)

        toolbar.addWidget(QtWidgets.QLabel("  Cutoff"))
        self.cutoff_box = QtWidgets.QDoubleSpinBox()
        self.cutoff_box.setRange(RASR_CUTOFF_MIN, RASR_CUTOFF_MAX)
        self.cutoff_box.setDecimals(1)
        self.cutoff_box.setSingleStep(0.5)
        self.cutoff_box.setValue(RASR_DEFAULT_CUTOFF)
        self.cutoff_box.setToolTip(
            "rASR reject cutoff, applied when the button is pressed. "
            "3 removes more, 9 removes less."
        )
        self.cutoff_box.installEventFilter(self._wheel_eater)
        toolbar.addWidget(self.cutoff_box)

        toolbar.addWidget(QtWidgets.QLabel("  Cal"))
        record_end_s = int(self.n_samples // self.fs)
        self.cal_start = QtWidgets.QSpinBox()
        self.cal_end = QtWidgets.QSpinBox()
        for box in (self.cal_start, self.cal_end):
            box.setSuffix(" s")
            box.setKeyboardTracking(False)
            box.installEventFilter(self._wheel_eater)
        self.cal_start.setRange(0, max(0, record_end_s - RASR_CALIBRATION_MIN_S))
        self.cal_end.setRange(min(record_end_s, RASR_CALIBRATION_MIN_S), record_end_s)
        self.cal_start.setValue(min(RASR_CALIBRATION_START_S, self.cal_start.maximum()))
        default_end = self.cal_start.value() + RASR_CALIBRATION_DURATION_S
        self.cal_end.setValue(min(record_end_s, max(self.cal_end.minimum(), default_end)))
        self.cal_start.setToolTip(
            f"Start of the rASR calibration interval. The interval must be at least {RASR_CALIBRATION_MIN_S} s."
        )
        self.cal_end.setToolTip(
            f"End of the rASR calibration interval. The interval must be at least {RASR_CALIBRATION_MIN_S} s."
        )
        self.cal_start.valueChanged.connect(self._on_cal_start_changed)
        self.cal_end.valueChanged.connect(self._on_cal_end_changed)
        toolbar.addWidget(self.cal_start)
        toolbar.addWidget(QtWidgets.QLabel("–"))
        toolbar.addWidget(self.cal_end)

        self.apply_button = QtWidgets.QPushButton("Apply rASR")
        self.apply_button.setToolTip(
            "Run rASR on the whole recording. Gray traces are the original "
            "band-passed signal. Green traces are the corrected signal."
        )
        self.apply_button.clicked.connect(self._on_apply_clicked)
        toolbar.addWidget(self.apply_button)

        self.play_button = QtWidgets.QPushButton("Apply rASR (show iterations)")
        self.play_button.setToolTip(
            "Step through rASR one window at a time, starting at calibration. "
            "Each iteration adds the green trace for that step. Nothing ahead of the window is processed."
        )
        self.play_button.clicked.connect(self._on_play_clicked)
        toolbar.addWidget(self.play_button)

        self.export_button = QtWidgets.QPushButton("Export corrected")
        self.export_button.setEnabled(False)
        self.export_button.setToolTip(
            "Write every rASR-corrected channel as float64 volts, "
            f"EEGSignal_<name>.bin, into {CORRECTED_DIR}. "
            "Available after rASR has been applied to the whole recording."
        )
        self.export_button.clicked.connect(self._on_export_corrected)
        toolbar.addWidget(self.export_button)

        self.spectra_button = QtWidgets.QPushButton("Spectra")
        self.spectra_button.setToolTip(
            "Open compressed and density spectral arrays for one channel. "
            "The newest epoch is at the bottom."
        )
        self.spectra_button.clicked.connect(self._open_spectra)
        toolbar.addWidget(self.spectra_button)

        self.aeeg_button = QtWidgets.QPushButton("aEEG")
        self.aeeg_button.setToolTip(
            "Open the amplitude-integrated EEG and the envelope. "
            "The newest sample is at the right."
        )
        self.aeeg_button.clicked.connect(self._open_aeeg)
        toolbar.addWidget(self.aeeg_button)

        self.artistic_box = QtWidgets.QCheckBox("Artistic")
        self.artistic_box.setToolTip(
            "Give each channel an unrelated color. Colors then travel downward, so each trace takes the color of the one above it. During iterative rASR, only the corrected signal left of the cursor is colored."
        )
        self.artistic_box.toggled.connect(self._on_artistic_toggled)
        toolbar.addWidget(self.artistic_box)

        self.wave_box = QtWidgets.QCheckBox("Color wave")
        self.wave_box.setToolTip(
            "Color neighboring traces in hue order and let that sequence travel downward. "
            "During iterative rASR, only the corrected signal left of the cursor is colored."
        )
        self.wave_box.toggled.connect(self._on_wave_toggled)
        toolbar.addWidget(self.wave_box)

        self.raw_key = QtWidgets.QLabel("  raw")
        self.raw_key.setStyleSheet("color: #e4e4e4; font-weight: 600;")
        self.raw_key.setToolTip("Band-passed signal, before rASR")
        toolbar.addWidget(self.raw_key)
        corrected_key = QtWidgets.QLabel("  rASR")
        corrected_key.setStyleSheet("color: #00be00; font-weight: 600;")
        corrected_key.setToolTip("rASR-corrected signal, drawn over the raw traces")
        toolbar.addWidget(corrected_key)

        spacer = QtWidgets.QWidget()
        spacer.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Preferred)
        toolbar.addWidget(spacer)

        self.time_label = QtWidgets.QLabel()
        self.time_label.setStyleSheet("padding-right: 8px;")
        toolbar.addWidget(self.time_label)

        filters = "   ·   ".join(self.recording.filter_labels)
        status = self.statusBar()
        self._help_message = (
            "Drag or use the wheel to scroll.  Left / Right: 1 s.  "
            "Page Up / Page Down: one page.  Up / Down: scale.  Home / End: start / end."
        )
        status.showMessage(self._help_message)
        self.rasr_state = QtWidgets.QLabel("rASR off")
        status.addPermanentWidget(self.rasr_state)
        status.addPermanentWidget(QtWidgets.QLabel(filters))

    def _build_plot(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QVBoxLayout(central)
        layout.setContentsMargins(6, 4, 6, 6)
        layout.setSpacing(4)

        self.plot = EegPlot(self)
        self.plot.setBackground(PLOT_BACKGROUND)
        self.plot.setLabel("bottom", "Time (min:sec)")
        self.plot.showGrid(x=True, y=False, alpha=0.15)
        axis_pen = pg.mkPen("#c8c8c8")
        for axis_name in ("left", "bottom"):
            axis = self.plot.getAxis(axis_name)
            axis.setPen(axis_pen)
            axis.setTextPen(pg.mkPen("#e4e4e4"))
        self.view = self.plot.getViewBox()
        self.view.disableAutoRange()
        self.view.setMouseEnabled(x=False, y=False)
        layout.addWidget(self.plot, 1)

        left = self.plot.getAxis("left")
        left.setWidth(46)
        ticks = [(float(self.offsets[i]), self.names[i]) for i in range(self.n_channels)]
        left.setTicks([ticks, []])
        font = QtGui.QFont("Segoe UI", 9)
        left.setTickFont(font)
        self.plot.getAxis("bottom").setTickFont(font)

        grid_pen = pg.mkPen(color=(78, 78, 78), width=1)
        for offset in self.offsets:
            line = pg.InfiniteLine(pos=float(offset), angle=0, pen=grid_pen, movable=False)
            line.setZValue(0)
            self.plot.addItem(line)

        # One curve per layer. Antialiasing 42 separate traces is what made
        # scrolling stall after rASR.
        self.raw_curve = self._make_trace(RAW_COLOR, 1.0, 2)
        self.corrected_curve = self._make_trace(CORRECTED_COLOR, 1.0, 3)
        self.corrected_curve.hide()
        self._artistic = False
        self._color_wave = False
        self._art_phase = 0.0
        ordered = np.linspace(0.0, 360.0, self.n_channels, endpoint=False)
        shuffled = ordered.copy()
        np.random.default_rng().shuffle(shuffled)
        self._wave_hues = ordered
        self._art_hues = shuffled
        self._art_raw = [self._make_trace(RAW_COLOR, 1.0, 2, smooth=True) for _ in range(self.n_channels)]
        self._art_corrected = [self._make_trace(CORRECTED_COLOR, 1.0, 3, smooth=True) for _ in range(self.n_channels)]
        for curve in self._art_raw + self._art_corrected:
            curve.hide()
        self._art_timer = QtCore.QTimer(self)
        self._art_timer.setInterval(40)
        self._art_timer.timeout.connect(self._advance_artistic)
        self._colored = _ColoredTraces()
        self._colored.setZValue(3)
        self.plot.addItem(self._colored)
        self._colored.hide()
        self.window_band = self._make_band((230, 150, 20, 55), (200, 120, 0, 200))
        self.step_band = self._make_band((0, 170, 0, 75), (0, 140, 0, 210))

        self.scale_line = self.plot.plot(pen=pg.mkPen(color=(228, 228, 228), width=2))
        self.scale_line.setZValue(4)
        self.scale_text = pg.TextItem(anchor=(1.0, 0.5), color="#e4e4e4")
        self.scale_text.setFont(QtGui.QFont("Segoe UI", 8))
        self.scale_text.setZValue(4)
        self.plot.addItem(self.scale_text)

        self.scroll = QtWidgets.QScrollBar(QtCore.Qt.Orientation.Horizontal)
        self.scroll.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.scroll.valueChanged.connect(self._on_scroll)
        layout.addWidget(self.scroll)

        span = self._y_max - self._y_min
        self.view.setYRange(self._y_min, self._y_max, padding=0)
        self.view.setLimits(
            yMin=self._y_min,
            yMax=self._y_max,
            minYRange=span,
            maxYRange=span,
        )

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QtCore.QTimer.singleShot(0, self._redraw)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._drawn:
            self._redraw()

    def _build_shortcuts(self) -> None:
        bindings = (
            (QtCore.Qt.Key.Key_Right, lambda: self.scroll_by(int(self.fs))),
            (QtCore.Qt.Key.Key_Left, lambda: self.scroll_by(-int(self.fs))),
            (QtCore.Qt.Key.Key_PageDown, lambda: self.scroll_by(self.win_samples)),
            (QtCore.Qt.Key.Key_PageUp, lambda: self.scroll_by(-self.win_samples)),
            (QtCore.Qt.Key.Key_Home, lambda: self.set_position(0)),
            (QtCore.Qt.Key.Key_End, lambda: self.set_position(self.max_pos)),
            (QtCore.Qt.Key.Key_Up, lambda: self._step_combo(self.scale_combo, -1)),
            (QtCore.Qt.Key.Key_Down, lambda: self._step_combo(self.scale_combo, 1)),
        )
        self._shortcuts = []
        for key, slot in bindings:
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            shortcut.activated.connect(slot)
            self._shortcuts.append(shortcut)

    @property
    def position(self) -> int:
        return self._pos

    def _apply_window(self, seconds: float) -> None:
        self.win_samples = max(1, int(round(float(seconds) * self.fs)))
        if self.win_samples > self.n_samples:
            self.win_samples = self.n_samples
        self.max_pos = max(0, self.n_samples - self.win_samples)
        self._pos = min(self._pos, self.max_pos)
        self.scroll.blockSignals(True)
        self.scroll.setRange(0, self.max_pos)
        self.scroll.setPageStep(max(1, self.win_samples))
        self.scroll.setSingleStep(max(1, int(round(self.fs))))
        self.scroll.setValue(self._pos)
        self.scroll.blockSignals(False)
        self._redraw()

    def set_position(self, sample: int, from_scroll: bool = False) -> None:
        sample = max(0, min(int(sample), self.max_pos))
        changed = sample != self._pos
        self._pos = sample
        if not from_scroll:
            self.scroll.blockSignals(True)
            self.scroll.setValue(sample)
            self.scroll.blockSignals(False)
        # While iterations run, the cursor advances even when the page is already
        # at the edge, so the corrected colors still have to be drawn.
        if changed or not self._drawn or self._play_active:
            self._redraw()

    def scroll_by(self, samples: int) -> None:
        if self._play_active:
            return
        self.set_position(self._pos + int(samples))

    def drag_scroll(self, origin: int, pixel_delta: float, width: float) -> None:
        if self._play_active:
            return
        samples = -pixel_delta / width * self.win_samples
        self._request_scroll(int(round(origin + samples)), from_scroll=False)

    def _request_scroll(self, sample: int, from_scroll: bool) -> None:
        """Collapse a burst of drag or scrollbar events into one redraw."""
        self._queued_pos = sample
        self._queued_from_scroll = from_scroll
        if not self._scroll_timer.isActive():
            self._scroll_timer.start(0)

    def flush_scroll(self) -> None:
        if self._scroll_timer.isActive():
            self._scroll_timer.stop()
        if self._queued_pos is None:
            return
        sample = self._queued_pos
        from_scroll = self._queued_from_scroll
        self._queued_pos = None
        self.set_position(sample, from_scroll=from_scroll)

    def on_wheel(self, event) -> None:
        steps = event.angleDelta().y() / 120.0
        if steps == 0:
            return
        if event.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier:
            self._step_combo(self.window_combo, -1 if steps > 0 else 1)
            return
        self.scroll_by(int(round(-steps * self.fs)))

    def _on_scroll(self, value: int) -> None:
        if self._play_active:
            return
        self._request_scroll(value, from_scroll=True)

    def _on_window_changed(self) -> None:
        self._apply_window(self.window_combo.currentData())

    def _on_scale_changed(self) -> None:
        self.sensitivity_uv = float(self.scale_combo.currentData())
        self._redraw()

    def _on_position_edited(self, seconds: float) -> None:
        if self._play_active:
            return
        self.set_position(int(round(seconds * self.fs)))

    def _step_combo(self, combo: QtWidgets.QComboBox, step: int) -> None:
        index = combo.currentIndex() + step
        if 0 <= index < combo.count():
            combo.setCurrentIndex(index)

    def _redraw(self) -> None:
        i0 = self._pos
        i1 = min(self.n_samples, i0 + self.win_samples)
        scale = np.float32(self.sensitivity_uv)
        # Coordinates far outside the axes make the trace painter slow. The
        # stored signal is unchanged; raise the scale to measure large swings.
        clip_lo = np.float32(self._y_min - 2.0)
        clip_hi = np.float32(self._y_max + 2.0)
        # Two samples per pixel keeps spikes, and stays inside what the
        # painter can redraw during a drag.
        pixels = int(self.view.width())
        if pixels < 80:
            pixels = 800
        point_target = min(DISPLAY_POINTS, pixels * 2)
        show_corrected = self.corrected is not None and (
            self.corrected_curve.isVisible()
            or any(curve.isVisible() for curve in self._art_corrected)
            or self._reveal_end is not None
        )
        # While iterations are revealing a cursor, color only the corrected
        # stretch to its left. The uncorrected signal keeps its usual color.
        color_corrected_only = self._artistic and self._reveal_end is not None
        if not color_corrected_only:
            self._colored.hide()
        if self._artistic and not color_corrected_only:
            self.raw_curve.hide()
            self.corrected_curve.hide()
            self._draw_channels(
                self._art_raw, self.data, i0, i1, scale, clip_lo, clip_hi, False, point_target, None, None
            )
            if show_corrected:
                self._draw_channels(
                    self._art_corrected,
                    self.corrected,
                    i0,
                    i1,
                    scale,
                    clip_lo,
                    clip_hi,
                    True,
                    point_target,
                    self._reveal_end,
                    self._reveal_start,
                )
            else:
                for curve in self._art_corrected:
                    curve.hide()
            self._apply_artistic_pens()
        elif color_corrected_only:
            for curve in self._art_raw + self._art_corrected:
                curve.hide()
            self.raw_curve.show()
            self.corrected_curve.hide()
            self._draw_layer(self.raw_curve, "raw", self.data, i0, i1, scale, clip_lo, clip_hi, False, point_target, None)
            if show_corrected:
                prepared = self._prepare_page(
                    self.corrected,
                    i0,
                    i1,
                    scale,
                    clip_lo,
                    clip_hi,
                    True,
                    point_target,
                    self._reveal_end,
                    self._reveal_start,
                )
            else:
                prepared = None
            if prepared is None:
                self._colored.clear()
                self._colored.hide()
            else:
                time, series = prepared
                pens = [self._artistic_pen(i, bright=True, smooth=False) for i in range(series.shape[0])]
                self._colored.set_traces(time, series, pens)
                self._colored.show()
        else:
            for curve in self._art_raw + self._art_corrected:
                curve.hide()
            self.raw_curve.show()
            self._draw_layer(self.raw_curve, "raw", self.data, i0, i1, scale, clip_lo, clip_hi, False, point_target, None)
            if show_corrected:
                self._draw_layer(
                    self.corrected_curve,
                    "corrected",
                    self.corrected,
                    i0,
                    i1,
                    scale,
                    clip_lo,
                    clip_hi,
                    True,
                    point_target,
                    self._reveal_end,
                    self._reveal_start,
                )
                self.corrected_curve.show()

        t0 = i0 / self.fs
        t1 = (i0 + self.win_samples) / self.fs
        self.view.setXRange(t0, t1, padding=0)

        bar_x = t1 - 0.018 * (t1 - t0)
        tick = 0.006 * (t1 - t0)
        nan = np.float64(np.nan)
        self.scale_line.setData(
            [bar_x, bar_x, nan, bar_x - tick, bar_x + tick, nan, bar_x - tick, bar_x + tick],
            [0.0, 1.0, nan, 1.0, 1.0, nan, 0.0, 0.0],
            connect="finite",
        )
        self.scale_text.setText(f"{self.sensitivity_uv:g} µV")
        self.scale_text.setPos(bar_x - 0.008 * (t1 - t0), 0.5)

        left = format_clock(t0)
        right = format_clock(min(t1, self.recording.duration_s))
        total = format_clock(self.recording.duration_s)
        note = ""
        if t0 < 6.0:
            note = "    High-pass is still settling from the DC offset."
        self.time_label.setText(f"{left}  –  {right}    of  {total}{note}")

        self.position_box.blockSignals(True)
        self.position_box.setValue(t0)
        self.position_box.blockSignals(False)
        self._drawn = True

    def _make_trace(self, color: tuple[int, int, int], width: float, z: int, *, smooth: bool = False):
        curve = self.plot.plot(pen=self._trace_pen(color, width, smooth), connect="finite")
        curve.setZValue(z)
        # Clinical scrolling stays on segmented lines. Colored animation uses
        # one antialiased stroke so the moving colors stay clear.
        curve.opts["antialias"] = smooth
        curve.curve.setSegmentedLineMode("off" if smooth else "on")
        return curve

    @staticmethod
    def _trace_pen(color, width: float, smooth: bool) -> QtGui.QPen:
        pen = pg.mkPen(color=color, width=1.2 if smooth else width)
        if smooth:
            pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(QtCore.Qt.PenJoinStyle.RoundJoin)
        return pen

    def _make_band(self, fill: tuple[int, int, int, int], edge: tuple[int, int, int, int]):
        band = pg.LinearRegionItem(
            values=(0.0, 0.1),
            brush=pg.mkBrush(*fill),
            pen=pg.mkPen(color=edge, width=1),
            movable=False,
        )
        band.setZValue(1)
        band.setAcceptedMouseButtons(QtCore.Qt.MouseButton.NoButton)
        for line in band.lines:
            line.setMovable(False)
            line.setAcceptedMouseButtons(QtCore.Qt.MouseButton.NoButton)
        band.hide()
        self.plot.addItem(band)
        return band

    def _draw_layer(
        self,
        curve,
        name: str,
        values: np.ndarray,
        i0: int,
        i1: int,
        scale,
        clip_lo,
        clip_hi,
        replace_zeros: bool,
        point_target: int,
        reveal_end: int | None,
        reveal_start: int | None = None,
    ) -> None:
        prepared = self._prepare_page(
            values, i0, i1, scale, clip_lo, clip_hi, replace_zeros, point_target, reveal_end, reveal_start
        )
        if prepared is None:
            curve.setData([], [])
            return
        time, series = prepared
        packed_x, packed_y = self._pack_channels(name, time, series)
        curve.setData(packed_x, packed_y, connect="finite")

    def _draw_channels(
        self,
        curves,
        values: np.ndarray,
        i0: int,
        i1: int,
        scale,
        clip_lo,
        clip_hi,
        replace_zeros: bool,
        point_target: int,
        reveal_end: int | None,
        reveal_start: int | None,
    ) -> None:
        prepared = self._prepare_page(
            values, i0, i1, scale, clip_lo, clip_hi, replace_zeros, point_target, reveal_end, reveal_start
        )
        if prepared is None:
            for curve in curves:
                curve.setData([], [])
                curve.hide()
            return
        time, series = prepared
        for index, curve in enumerate(curves):
            x = time if time.ndim == 1 else time[index]
            curve.setData(x, series[index])
            curve.show()

    def _prepare_page(
        self,
        values: np.ndarray,
        i0: int,
        i1: int,
        scale,
        clip_lo,
        clip_hi,
        replace_zeros: bool,
        point_target: int,
        reveal_end: int | None,
        reveal_start: int | None,
    ):
        block = values[:, i0:i1]
        if replace_zeros:
            block = self._fill_calibration_gap(block, i0)
        if reveal_end is not None:
            lo = 0 if reveal_start is None else max(0, int(reveal_start) - i0)
            hi = min(block.shape[1], int(reveal_end) - i0)
            if hi <= lo:
                return None
            if lo > 0 or hi < block.shape[1]:
                block = block[:, lo:hi]
                i0 = i0 + lo
        drawn = np.clip(block * (np.float32(1.0) / scale) + self.offsets[:, None], clip_lo, clip_hi)
        return _envelope_channels(i0, drawn, self.fs, point_target)

    def _on_artistic_toggled(self, checked: bool) -> None:
        if checked:
            self._set_checked(self.wave_box, False)
        self._apply_color_mode()

    def _on_wave_toggled(self, checked: bool) -> None:
        if checked:
            self._set_checked(self.artistic_box, False)
        self._apply_color_mode()

    @staticmethod
    def _set_checked(box: QtWidgets.QCheckBox, checked: bool) -> None:
        if box.isChecked() == checked:
            return
        box.blockSignals(True)
        box.setChecked(checked)
        box.blockSignals(False)

    def _apply_color_mode(self) -> None:
        self._color_wave = self.wave_box.isChecked()
        self._artistic = self.artistic_box.isChecked() or self._color_wave
        self._sync_art_timer()
        self._redraw()

    def _sync_art_timer(self) -> None:
        # Playback already repaints every step, so a second color timer only stacks paints.
        if self._artistic and not self._play_active:
            self._art_timer.start()
        else:
            self._art_timer.stop()

    def _advance_artistic(self) -> None:
        if not self._artistic:
            return
        self._art_phase = (self._art_phase + self._art_timer.interval() / 1000.0 / _ART_STEP_S) % self.n_channels
        self._apply_artistic_pens()

    def _apply_artistic_pens(self) -> None:
        corrected_on = self.corrected is not None and any(curve.isVisible() for curve in self._art_corrected)
        for index, curve in enumerate(self._art_raw):
            curve.setPen(self._artistic_pen(index, bright=not corrected_on))
        if corrected_on:
            for index, curve in enumerate(self._art_corrected):
                curve.setPen(self._artistic_pen(index, bright=True))

    def _artistic_pen(self, index: int, *, bright: bool, smooth: bool = True) -> QtGui.QPen:
        # Phase hands each color to the trace below. Artistic hues are shuffled;
        # color wave keeps them in order, so neighbors stay a smooth sequence.
        hues = self._wave_hues if self._color_wave else self._art_hues
        n = self.n_channels
        pos = index - self._art_phase
        lower = int(np.floor(pos))
        blend = pos - lower
        hue = self._blend_hue(hues[lower % n], hues[(lower + 1) % n], blend)
        color = QtGui.QColor.fromHsv(int(hue) % 360, 165 if bright else 90, 245 if bright else 150)
        return self._trace_pen(color, 1.0, smooth)

    @staticmethod
    def _blend_hue(start: float, end: float, amount: float) -> float:
        delta = (end - start + 540.0) % 360.0 - 180.0
        return (start + delta * amount) % 360.0

    def _fill_calibration_gap(self, block: np.ndarray, i0: int) -> np.ndarray:
        """Library samples are 0 until calibration finishes. Plot the raw signal there."""
        count = block.shape[1]
        i1 = i0 + count
        if i1 <= self._calibration_end:
            return self.data[:, i0:i1]
        if i0 >= self._calibration_end:
            return block
        mixed = np.array(block, dtype=np.float32, copy=True)
        mixed[:, : self._calibration_end - i0] = self.data[:, i0:self._calibration_end]
        return mixed

    def _pack_channels(self, name: str, time: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Stack channels into one polyline, with a NaN break between them."""
        n_channels, count = values.shape
        span = count + 1
        total = n_channels * span
        cached = self._pack.get(name)
        if cached is None or cached[0].size != total:
            packed_x = np.empty(total, dtype=np.float64)
            packed_y = np.empty(total, dtype=np.float32)
            self._pack[name] = (packed_x, packed_y)
        else:
            packed_x, packed_y = cached
        view_x = packed_x.reshape(n_channels, span)
        view_y = packed_y.reshape(n_channels, span)
        if time.ndim == 1:
            view_x[:, :count] = time
        else:
            view_x[:, :count] = time
        view_x[:, count] = np.nan
        view_y[:, :count] = values
        view_y[:, count] = np.nan
        return packed_x, packed_y

    def _on_apply_clicked(self) -> None:
        self._play_when_done = False
        self._begin_rasr()

    def _on_play_clicked(self) -> None:
        if self._play_active:
            self._stop_playback(finished=False)
            return
        if self._rasr_thread is not None and self._rasr_thread.isRunning():
            return
        self._start_iterative()

    def _set_run_controls(self, enabled: bool) -> None:
        self.apply_button.setEnabled(enabled)
        self.play_button.setEnabled(enabled)
        self.cutoff_box.setEnabled(enabled)
        self.cal_start.setEnabled(enabled)
        self.cal_end.setEnabled(enabled)
        self.export_button.setEnabled(enabled and self._full_session_corrected)

    def _on_export_corrected(self) -> None:
        if not self._full_session_corrected or self.corrected is None:
            return
        try:
            save_corrected_volts(CORRECTED_DIR, self.names, self.corrected)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Export corrected", str(exc))
            return
        self.statusBar().showMessage(f"Exported {len(self.names)} channels to {CORRECTED_DIR}")
        QtWidgets.QMessageBox.information(
            self,
            "Export corrected",
            f"Wrote {len(self.names)} channel files, float64 volts, to\n{CORRECTED_DIR}",
        )

    def _begin_rasr(self) -> None:
        if self._rasr_thread is not None and self._rasr_thread.isRunning():
            return
        if self._play_active:
            self._stop_playback(finished=False)
        cutoff = float(self.cutoff_box.value())
        cal_start = int(self.cal_start.value())
        cal_end = int(self.cal_end.value())
        self._rasr_ok_this_run = False
        self._rasr_banner_before = self.rasr_state.text()
        self._export_was_ready = self._full_session_corrected
        self._full_session_corrected = False
        self._set_run_controls(False)
        self._notify_spectra()
        self.rasr_state.setText("rASR running...")
        progress = QtWidgets.QProgressDialog(
            "Running rASR on the whole recording...",
            "Cancel",
            0,
            100,
            self,
        )
        progress.setWindowTitle("rASR")
        progress.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        progress.canceled.connect(self._cancel_rasr)
        self._rasr_progress = progress

        thread = _RasrThread(self.data, cutoff, cal_start, cal_end)
        thread.progress.connect(self._on_rasr_progress)
        thread.succeeded.connect(self._on_rasr_done)
        thread.failed.connect(self._on_rasr_failed)
        thread.finished.connect(self._on_rasr_finished)
        self._rasr_thread = thread
        thread.start()

    def _on_rasr_progress(self, done: int, total: int) -> None:
        progress = self._rasr_progress
        if progress is None:
            return
        progress.setMaximum(max(1, total))
        if done < total:
            progress.setValue(done)

    def _on_cal_start_changed(self, start: int) -> None:
        needed = start + RASR_CALIBRATION_MIN_S
        if self.cal_end.value() < needed:
            self.cal_end.blockSignals(True)
            self.cal_end.setValue(min(self.cal_end.maximum(), needed))
            self.cal_end.blockSignals(False)

    def _on_cal_end_changed(self, end: int) -> None:
        latest_start = end - RASR_CALIBRATION_MIN_S
        if self.cal_start.value() > latest_start:
            self.cal_start.blockSignals(True)
            self.cal_start.setValue(max(self.cal_start.minimum(), latest_start))
            self.cal_start.blockSignals(False)

    def _on_rasr_done(self, corrected: np.ndarray, cutoff: float, cal_start: int, cal_end: int) -> None:
        self.corrected = corrected
        self._applied_cutoff = cutoff
        self._calibration_end = int(cal_end * self.fs)
        self._cal_end_sample = self._calibration_end
        self._rasr_ok_this_run = True
        self.raw_curve.setPen(pg.mkPen(color=RAW_COLOR_UNDER, width=1))
        self.raw_key.setStyleSheet(f"color: rgb{RAW_COLOR_UNDER}; font-weight: 600;")
        self._reveal_start = None
        self._reveal_end = None
        self._full_session_corrected = True
        self.corrected_curve.show()
        self.rasr_state.setText(f"rASR cutoff {cutoff:.1f}  ·  cal {cal_start}–{cal_end} s")
        self._drawn = False
        self._redraw()
        self._notify_spectra()

    def _start_iterative(self) -> None:
        cal_start = int(self.cal_start.value())
        cal_end = int(self.cal_end.value())
        try:
            stream = RasrStream(
                self.data,
                float(self.cutoff_box.value()),
                self.fs,
                cal_start,
                cal_end - cal_start,
            )
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "rASR", str(exc))
            return
        # Samples before calibration are not part of the shown iterations.
        # Feed them so the library clock is right, without drawing them.
        shown_from = int(cal_start * self.fs)
        try:
            while stream.cursor + stream.step_samples <= shown_from:
                if not stream.step():
                    break
        except Exception as exc:
            stream.close()
            QtWidgets.QMessageBox.critical(self, "rASR", str(exc))
            return
        self._stream = stream
        self._play_origin = shown_from
        self._cal_end_sample = int(cal_end * self.fs)
        self._calibration_end = self._cal_end_sample
        self._play_index = 0
        self.corrected = stream.corrected
        self._full_session_corrected = False
        self._notify_spectra()
        self._reveal_start = shown_from
        self._reveal_end = shown_from
        self._applied_cutoff = float(self.cutoff_box.value())
        self.corrected_curve.show()
        self._play_active = True
        self._sync_art_timer()
        self._set_run_controls(False)
        self.play_button.setEnabled(True)
        self.play_button.setText("Stop")
        self.scroll.setEnabled(False)
        self._follow(shown_from)
        self._schedule_play(0)

    def _schedule_play(self, delay_ms: int) -> None:
        if self._play_active:
            self._play_timer.start(max(0, delay_ms))

    def _on_play_tick(self) -> None:
        if not self._play_active or self._stream is None:
            return
        try:
            advanced = self._stream.step()
        except Exception as exc:
            self._stop_playback(finished=False)
            QtWidgets.QMessageBox.critical(self, "rASR", str(exc))
            return
        if not advanced:
            self._stop_playback(finished=True)
            return
        right = self._stream.cursor
        left = max(self._play_origin, right - self._rasr_window)
        step_left = max(left, right - self._rasr_step)
        self._reveal_end = right
        self._play_index += 1
        if self._artistic:
            self._art_phase = (self._art_phase + 0.05 / _ART_STEP_S) % self.n_channels
        calibrating = right <= self._cal_end_sample
        self._show_bands(left, right, step_left, calibrating)
        self._follow(right)
        phase = "calibrating" if calibrating else "correcting"
        self._show_play_status(
            f"rASR {phase} · iteration {self._play_index} · "
            f"{step_left / self.fs:.1f}–{right / self.fs:.1f} s"
        )
        self._schedule_play(50)

    def _show_play_status(self, text: str) -> None:
        self.rasr_state.setText(text)
        self.statusBar().showMessage(text)

    def _paint_band(self, band, fill: tuple[int, int, int, int], edge: tuple[int, int, int, int]) -> None:
        pen = pg.mkPen(color=edge, width=1)
        band.setBrush(pg.mkBrush(*fill))
        for line in band.lines:
            line.setPen(pen)

    def _show_bands(self, left: int, right: int, step_left: int | None, calibrating: bool) -> None:
        fill = (230, 150, 20, 55) if calibrating else (40, 90, 180, 45)
        edge = (200, 120, 0, 200) if calibrating else (30, 70, 160, 200)
        self._paint_band(self.window_band, fill, edge)
        self.window_band.setRegion((left / self.fs, max(left + 1, right) / self.fs))
        self.window_band.show()
        if step_left is None:
            self.step_band.hide()
            return
        self.step_band.setRegion((step_left / self.fs, max(step_left + 1, right) / self.fs))
        self.step_band.show()

    def _follow(self, sample: int) -> None:
        """Keep the sliding window about 60% of the way across the page."""
        self.set_position(int(sample - 0.60 * self.win_samples))

    def _stop_playback(self, finished: bool = False) -> None:
        was_playing = self._play_active
        self._play_active = False
        self._sync_art_timer()
        self._play_when_done = False
        self._play_timer.stop()
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        self.window_band.hide()
        self.step_band.hide()
        self.scroll.setEnabled(True)
        if finished:
            self._full_session_corrected = True
        self._set_run_controls(True)
        self.play_button.setText("Apply rASR (show iterations)")
        if not was_playing:
            return
        cutoff = self._applied_cutoff if self._applied_cutoff is not None else float(self.cutoff_box.value())
        cal_start = int(round(self._play_origin / self.fs))
        cal_end = int(round(self._cal_end_sample / self.fs))
        if finished:
            self._reveal_start = None
            self._reveal_end = None
            self.raw_curve.setPen(pg.mkPen(color=RAW_COLOR_UNDER, width=1))
            self.raw_key.setStyleSheet(f"color: rgb{RAW_COLOR_UNDER}; font-weight: 600;")
            self.rasr_state.setText(f"rASR cutoff {cutoff:.1f}  ·  cal {cal_start}–{cal_end} s")
        else:
            reached = (self._reveal_end or self._play_origin) / self.fs
            self.rasr_state.setText(f"rASR stopped · iteration {self._play_index} · {reached:.1f} s")
        self.statusBar().showMessage(self._help_message)
        if self.corrected is not None:
            self.corrected_curve.show()
        self._drawn = False
        self._redraw()
        self._notify_spectra()

    def _on_rasr_failed(self, message: str) -> None:
        QtWidgets.QMessageBox.critical(self, "rASR", message)

    def _on_rasr_finished(self) -> None:
        progress = self._rasr_progress
        self._rasr_progress = None
        if progress is not None:
            progress.blockSignals(True)
            progress.close()
        if self._play_active:
            self.play_button.setEnabled(True)
            self.play_button.setText("Stop")
            return
        self._set_run_controls(True)
        self.play_button.setText("Apply rASR (show iterations)")
        if not self._rasr_ok_this_run:
            self._play_when_done = False
            self._full_session_corrected = self._export_was_ready
            self.export_button.setEnabled(self._full_session_corrected)
            self.rasr_state.setText(self._rasr_banner_before)
            self._notify_spectra()

    def _cancel_rasr(self) -> None:
        if self._rasr_thread is not None:
            self._rasr_thread.cancel()

    def _open_spectra(self) -> None:
        from eeg.spectra_window import SpectraWindow

        if self._spectra_window is None:
            self._spectra_window = SpectraWindow(self)
        self._spectra_window.note_source_changed()
        self._spectra_window.show()
        self._spectra_window.raise_()
        self._spectra_window.activateWindow()

    def _open_aeeg(self) -> None:
        from eeg.aeeg_window import AeegWindow

        if self._aeeg_window is None:
            self._aeeg_window = AeegWindow(self)
        self._aeeg_window.note_source_changed()
        self._aeeg_window.show()
        self._aeeg_window.raise_()
        self._aeeg_window.activateWindow()

    def _notify_spectra(self) -> None:
        if self._spectra_window is not None:
            self._spectra_window.note_source_changed()
        if self._aeeg_window is not None:
            self._aeeg_window.note_source_changed()

    def closeEvent(self, event) -> None:
        self._art_timer.stop()
        if self._spectra_window is not None:
            self._spectra_window.close()
            self._spectra_window = None
        if self._aeeg_window is not None:
            self._aeeg_window.close()
            self._aeeg_window = None
        self._stop_playback(finished=False)
        thread = self._rasr_thread
        if thread is not None and thread.isRunning():
            thread.cancel()
            thread.wait(120000)
        super().closeEvent(event)


def _load_with_progress(folder: Path) -> Recording:
    progress = QtWidgets.QProgressDialog("Loading EEG...", None, 0, 1)
    progress.setWindowTitle("EEG viewer")
    progress.setWindowModality(QtCore.Qt.WindowModality.ApplicationModal)
    progress.setCancelButton(None)
    progress.setMinimumDuration(0)
    progress.setValue(0)
    app = QtWidgets.QApplication.instance()

    def on_progress(step: int, total: int, message: str) -> None:
        progress.setMaximum(total)
        progress.setValue(step)
        progress.setLabelText(message)
        if app is not None:
            app.processEvents()

    try:
        return load_recording(folder, on_progress=on_progress)
    finally:
        progress.close()


def run_viewer(folder: Path) -> int:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName("EEG viewer")
    try:
        recording = _load_with_progress(Path(folder))
    except Exception as exc:
        QtWidgets.QMessageBox.critical(None, "EEG viewer", str(exc))
        return 1
    window = EegWindow(recording)
    window.show()
    return app.exec()

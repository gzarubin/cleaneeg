"""Amplitude-integrated EEG and envelope for one trace.

Time runs left to right. The newest sample is at the right edge. The top
plot is the semilog aEEG band. The bottom plot is the linear envelope.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtWidgets

from eeg.aeeg import AmplitudeTrend, amplitude_trend, semilog
from eeg.viewer import format_clock

_PAIRS = (("F3", "F4"), ("C3", "C4"), ("P3", "P4"), ("O1", "O2"))
_BANDS = (("2–15 Hz", (2.0, 15.0)), ("1–20 Hz", (1.0, 20.0)), ("2–20 Hz", (2.0, 20.0)))
_AEEG_SCALE_BASE = (25.0, 50.0, 100.0)
_ENVELOPE_SCALE_BASE = (50.0, 100.0, 200.0)
_ENVELOPE_MODES = (("Both", "both"), ("Peak", "peak"), ("Mean", "mean"))
_VIEWS = (
    ("1 min", 60.0),
    ("2 min", 120.0),
    ("5 min", 300.0),
    ("10 min", 600.0),
    ("30 min", 1800.0),
    ("1 h", 3600.0),
    ("3 h", 10800.0),
    ("6 h", 21600.0),
    ("All", None),
)
_PEAK_PEN = pg.mkPen((25, 80, 160), width=1.5)
_MEAN_PEN = pg.mkPen((190, 100, 20), width=1.5)
_BAND_PEN = pg.mkPen(0, 0, 0, width=1)
_BAND_BRUSH = pg.mkBrush(0, 0, 0, 210)


class _WheelEater(QtCore.QObject):
    """Keep a combo from changing when the wheel is used to scroll the plots."""

    def eventFilter(self, watched, event):
        if event.type() == QtCore.QEvent.Type.Wheel:
            event.ignore()
            return True
        return False


class _ClockAxis(pg.AxisItem):
    def tickStrings(self, values, scale, spacing):
        return [format_clock(float(value)) for value in values]


class _ScrollView(pg.ViewBox):
    def __init__(self, on_wheel):
        super().__init__()
        self._on_wheel = on_wheel
        self.setMenuEnabled(False)

    def wheelEvent(self, ev, axis=None):
        self._on_wheel(ev.delta())
        ev.accept()


def _uv_label(value: float) -> str:
    rounded = round(value)
    if abs(value - rounded) < 0.05:
        return f"{int(rounded)}"
    return f"{value:.1f}"


def _next_scale(value: float) -> float:
    """Next ceiling in the 1–2–5 sequence: 25, 50, 100, 200, 500, …"""
    decade = 10.0 ** np.floor(np.log10(value))
    factor = value / decade
    if factor < 2.0 - 1e-9:
        return 2.0 * decade
    if factor < 5.0 - 1e-9:
        return 5.0 * decade
    return 10.0 * decade


def _scale_tops(signal_max: float, base: tuple[float, ...]) -> list[float]:
    """Fixed scale tops from ``base`` through the first step that reaches ``signal_max``."""
    tops = [float(value) for value in base]
    limit = max(float(signal_max), tops[-1])
    while tops[-1] + 1e-9 < limit and tops[-1] < 1_000_000:
        tops.append(_next_scale(tops[-1]))
    return tops


def _same_option(left, right) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return abs(float(left) - float(right)) <= 1e-6


def _matching_scale_index(combo: QtWidgets.QComboBox, selected) -> int:
    if selected is None:
        return 0
    selected = float(selected)
    for index in range(1, combo.count()):
        if abs(float(combo.itemData(index)) - selected) <= 1e-6:
            return index
    for index in range(1, combo.count()):
        if float(combo.itemData(index)) + 1e-9 >= selected:
            return index
    return max(0, combo.count() - 1)


class AeegWindow(QtWidgets.QMainWindow):
    """Non-modal aEEG and envelope for the recording open in the EEG viewer."""

    def __init__(self, source):
        parent = source if isinstance(source, QtWidgets.QWidget) else None
        super().__init__(parent)
        self.setWindowFlag(QtCore.Qt.WindowType.Window)
        self.source = source
        self.setWindowTitle("aEEG and envelope")
        self.resize(1180, 760)
        self.setMinimumSize(860, 520)

        self._trend: AmplitudeTrend | None = None
        self._key: tuple | None = None
        self._total = 0.0
        self._span = 1.0
        self._t0 = 0.0
        self._wheel_eater = _WheelEater(self)

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        outer = QtWidgets.QVBoxLayout(central)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSpacing(4)
        self._build_toolbar()

        self.aeeg = self._make_plot("Amplitude-integrated EEG")
        self.envelope = self._make_plot("Envelope")
        self.envelope.setXLink(self.aeeg)
        self.aeeg.setLabel("left", "µV")
        self.envelope.setLabel("left", "µV")
        self.aeeg.setLabel("bottom", "Time")
        self.envelope.setLabel("bottom", "Time")

        self._lower = pg.PlotDataItem(pen=_BAND_PEN)
        self._upper = pg.PlotDataItem(pen=_BAND_PEN)
        self._fill = pg.FillBetweenItem(self._lower, self._upper, brush=_BAND_BRUSH)
        self.aeeg.addItem(self._fill)
        self.aeeg.addItem(self._lower)
        self.aeeg.addItem(self._upper)
        self._peak = pg.PlotDataItem(pen=_PEAK_PEN, name="Peak")
        self._mean = pg.PlotDataItem(pen=_MEAN_PEN, name="Mean")
        self.envelope.addItem(self._peak)
        self.envelope.addItem(self._mean)
        legend = self.envelope.addLegend(offset=(8, 8))
        legend.addItem(self._peak, "Peak")
        legend.addItem(self._mean, "Mean")

        self.scroll = QtWidgets.QScrollBar(QtCore.Qt.Orientation.Horizontal)
        self.scroll.setEnabled(False)
        self.scroll.valueChanged.connect(self._on_scroll)

        outer.addWidget(self.aeeg, 1)
        outer.addWidget(self.envelope, 1)
        outer.addWidget(self.scroll)

        self.statusBar().showMessage(
            "Newest sample is at the right. The wheel and the scrollbar move through time."
        )
        self._recompute()

    def note_source_changed(self) -> None:
        """The EEG window gained or lost a full-session rASR result."""
        ready = self._rasr_ready()
        item = self.signal_combo.model().item(1)
        if item is not None:
            item.setEnabled(ready)
        if self.signal_combo.currentData() == "rasr" and not ready:
            self.signal_combo.blockSignals(True)
            self.signal_combo.setCurrentIndex(0)
            self.signal_combo.blockSignals(False)
            self._recompute()
            return
        if self._cache_key() != self._key:
            self._recompute()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._draw()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._draw()

    def _rasr_ready(self) -> bool:
        corrected = getattr(self.source, "corrected", None)
        return bool(getattr(self.source, "_full_session_corrected", False) and corrected is not None)

    def _build_toolbar(self) -> None:
        bar = QtWidgets.QToolBar()
        bar.setMovable(False)
        self.addToolBar(bar)

        def combo(tip: str) -> QtWidgets.QComboBox:
            box = QtWidgets.QComboBox()
            box.setToolTip(tip)
            box.installEventFilter(self._wheel_eater)
            bar.addWidget(box)
            return box

        names = list(self.source.names)
        bar.addWidget(QtWidgets.QLabel("Trace"))
        self.trace_combo = combo("One channel, or a bipolar pair (the first channel minus the second).")
        for index, name in enumerate(names):
            self.trace_combo.addItem(name, ("ch", index))
        for left, right in _PAIRS:
            if left in names and right in names:
                self.trace_combo.addItem(f"{left}–{right}", ("pair", names.index(left), names.index(right)))
        cz = names.index("CZ") if "CZ" in names else 0
        self.trace_combo.setCurrentIndex(cz)

        bar.addWidget(QtWidgets.QLabel("  Signal"))
        self.signal_combo = combo("Display is the band-passed signal. rASR is available after a full-session correction.")
        self.signal_combo.addItem("Display", "display")
        self.signal_combo.addItem("rASR", "rasr")
        rasr_item = self.signal_combo.model().item(1)
        if rasr_item is not None:
            rasr_item.setEnabled(self._rasr_ready())

        bar.addWidget(QtWidgets.QLabel("  Band"))
        self.band_combo = combo("Extra band-pass used only for these trends.")
        for label, edges in _BANDS:
            self.band_combo.addItem(label, edges)
        self.band_combo.setCurrentIndex(0)

        bar.addWidget(QtWidgets.QLabel("  aEEG scale"))
        self.aeeg_scale_combo = combo(
            "Signal max sets the top of the scale to the highest peak-to-peak in the trace. "
            "The fixed ranges continue, in 1–2–5 steps, until they reach that maximum. "
            "The axis is linear from 0 to 10 µV and logarithmic above 10 µV."
        )
        self.aeeg_scale_combo.addItem("Signal max", None)

        bar.addWidget(QtWidgets.QLabel("  Envelope"))
        self.envelope_combo = combo("Peak is the highest 1 s peak-to-peak. Mean is the average absolute amplitude.")
        for label, mode in _ENVELOPE_MODES:
            self.envelope_combo.addItem(label, mode)
        self.envelope_combo.setCurrentIndex(0)

        bar.addWidget(QtWidgets.QLabel("  Env scale"))
        self.env_scale_combo = combo(
            "Signal max sets the top of the scale to the highest envelope value in the trace. "
            "The fixed ranges continue, in 1–2–5 steps, until they reach that maximum."
        )
        self.env_scale_combo.addItem("Signal max", None)

        bar.addWidget(QtWidgets.QLabel("  View"))
        self.view_combo = combo("How much time is on screen. The scrollbar moves through the rest.")
        for label, seconds in _VIEWS:
            self.view_combo.addItem(label, seconds)
        self.view_combo.setCurrentIndex(self.view_combo.findData(3600.0))

        self.trace_combo.currentIndexChanged.connect(self._recompute)
        self.signal_combo.currentIndexChanged.connect(self._recompute)
        self.band_combo.currentIndexChanged.connect(self._recompute)
        self.aeeg_scale_combo.currentIndexChanged.connect(self._draw)
        self.envelope_combo.currentIndexChanged.connect(self._draw)
        self.env_scale_combo.currentIndexChanged.connect(self._draw)
        self.view_combo.currentIndexChanged.connect(self._apply_view)

    def _make_plot(self, title: str) -> pg.PlotWidget:
        plot = pg.PlotWidget(
            viewBox=_ScrollView(self._on_wheel),
            axisItems={"bottom": _ClockAxis(orientation="bottom")},
        )
        plot.setBackground("w")
        plot.setTitle(title)
        plot.showGrid(x=False, y=False)
        plot.hideButtons()
        plot.setMouseEnabled(x=False, y=False)
        plot.enableAutoRange(x=False, y=False)
        plot.setMenuEnabled(False)
        plot.getAxis("left").setWidth(48)
        return plot

    def _source_array(self) -> np.ndarray:
        if self.signal_combo.currentData() == "rasr" and self._rasr_ready():
            return self.source.corrected
        return self.source.data

    def _samples(self) -> np.ndarray:
        data = self._source_array()
        kind = self.trace_combo.currentData()
        if kind[0] == "pair":
            return data[kind[1]] - data[kind[2]]
        return data[kind[1]]

    def _cache_key(self) -> tuple:
        use_rasr = self.signal_combo.currentData() == "rasr" and self._rasr_ready()
        low, high = self.band_combo.currentData()
        return (self.trace_combo.currentData(), use_rasr, id(self._source_array()), float(low), float(high))

    def _recompute(self) -> None:
        key = self._cache_key()
        if key != self._key or self._trend is None:
            low, high = self.band_combo.currentData()
            self._trend = amplitude_trend(self._samples(), float(self.source.fs), float(low), float(high))
            self._key = key
        self._publish()

    def _publish(self) -> None:
        trend = self._trend
        name = self.trace_combo.currentText()
        if trend is None or trend.peak_to_peak.size == 0:
            self._total = 0.0
            self._lower.setData([], [])
            self._upper.setData([], [])
            self._peak.setData([], [])
            self._mean.setData([], [])
            self.scroll.setEnabled(False)
            self.statusBar().showMessage(f"{name}: the recording is shorter than 1 s.")
            return
        self._total = float(trend.peak_to_peak.size * trend.step_seconds)
        self._apply_view()
        signal = "rASR" if self.signal_combo.currentData() == "rasr" and self._rasr_ready() else "display"
        self.statusBar().showMessage(
            f"{name} · {signal} · {self.band_combo.currentText()} · "
            f"1 s · {format_clock(self._total)} · newest at the right"
        )

    def _apply_view(self) -> None:
        requested = self.view_combo.currentData()
        total = self._total
        if total <= 0:
            self.scroll.setEnabled(False)
            return
        span = total if requested is None else min(float(requested), total)
        self._span = span
        max_t0 = max(0.0, total - span)
        self._t0 = min(max(0.0, self._t0), max_t0)
        self.scroll.blockSignals(True)
        self.scroll.setRange(0, int(round(max_t0 * 1000)))
        self.scroll.setPageStep(max(1, int(round(span * 1000))))
        self.scroll.setSingleStep(max(1, int(round(span * 100))))
        self.scroll.setValue(int(round(self._t0 * 1000)))
        self.scroll.setEnabled(max_t0 > 0.05)
        self.scroll.blockSignals(False)
        self._draw()

    def _on_scroll(self, value: int) -> None:
        self._t0 = value / 1000.0
        self._draw()

    def _on_wheel(self, delta: float) -> None:
        if self._total <= 0 or self._span >= self._total:
            return
        self._t0 -= (delta / 120.0) * self._span * 0.15
        self._t0 = min(max(0.0, self._t0), max(0.0, self._total - self._span))
        self.scroll.blockSignals(True)
        self.scroll.setValue(int(round(self._t0 * 1000)))
        self.scroll.blockSignals(False)
        self._draw()

    def _column_count(self) -> int:
        width = int(self.aeeg.getViewBox().width())
        if width < 20:
            width = 800
        return min(4000, max(2, width))

    def _compress(self, n_cols: int):
        trend = self._trend
        step = float(trend.step_seconds)
        n_bins = trend.peak_to_peak.size
        t1 = self._t0 + self._span
        edges = np.linspace(self._t0, t1, n_cols + 1)
        starts = np.clip(np.floor(edges[:-1] / step).astype(int), 0, n_bins)
        stops = np.clip(np.ceil(edges[1:] / step).astype(int), 0, n_bins)
        stops = np.maximum(stops, np.minimum(starts + 1, n_bins))
        lower = np.empty(n_cols, dtype=np.float64)
        upper = np.empty(n_cols, dtype=np.float64)
        mean = np.empty(n_cols, dtype=np.float64)
        peaks = trend.peak_to_peak
        means = trend.mean_abs
        for index in range(n_cols):
            stop = int(stops[index])
            start = int(starts[index])
            if start >= stop:
                lower[index] = upper[index] = mean[index] = np.nan
                continue
            block = peaks[start:stop]
            lower[index] = block.min()
            upper[index] = block.max()
            mean[index] = means[start:stop].mean()
        x_band = np.empty(n_cols * 2, dtype=np.float64)
        x_band[0::2] = edges[:-1]
        x_band[1::2] = edges[1:]
        y_lower = np.repeat(lower, 2)
        y_upper = np.repeat(upper, 2)
        centers = 0.5 * (edges[:-1] + edges[1:])
        return x_band, y_lower, y_upper, centers, upper, mean

    def _draw(self) -> None:
        if self._trend is None or self._trend.peak_to_peak.size == 0 or self._total <= 0:
            return
        mode = self.envelope_combo.currentData()
        self._ensure_scale_options(mode)
        x_band, y_lower, y_upper, centers, upper, mean = self._compress(self._column_count())
        chosen = self.aeeg_scale_combo.currentData()
        top = self._series_max(self._trend.peak_to_peak) if chosen is None else float(chosen)
        tick_values = [0.0, 5.0, 10.0]
        tick_values.extend(value for value in _scale_tops(top, _AEEG_SCALE_BASE) if value <= top + 1e-9)
        if not any(abs(value - top) <= max(0.05, top * 1e-3) for value in tick_values):
            tick_values.append(top)
        ticks = [(float(semilog(value, top)), _uv_label(value)) for value in tick_values]
        self.aeeg.getAxis("left").setTicks([ticks])
        self._lower.setData(x_band, semilog(y_lower, top))
        self._upper.setData(x_band, semilog(y_upper, top))
        self._peak.setVisible(mode in ("peak", "both"))
        self._mean.setVisible(mode in ("mean", "both"))
        self._peak.setData(centers, upper)
        self._mean.setData(centers, mean)
        self.aeeg.setXRange(self._t0, self._t0 + self._span, padding=0)
        self.aeeg.setYRange(0.0, float(semilog(top, top)), padding=0)
        env_chosen = self.env_scale_combo.currentData()
        if env_chosen is None:
            series = []
            if mode in ("peak", "both"):
                series.append(self._trend.peak_to_peak)
            if mode in ("mean", "both"):
                series.append(self._trend.mean_abs)
            env_top = self._series_max(np.concatenate(series))
        else:
            env_top = float(env_chosen)
        self.envelope.setYRange(0.0, env_top, padding=0)

    def _ensure_scale_options(self, mode: str) -> None:
        peak_max = self._series_max(self._trend.peak_to_peak)
        self._set_scale_options(self.aeeg_scale_combo, _scale_tops(peak_max, _AEEG_SCALE_BASE))
        series = []
        if mode in ("peak", "both"):
            series.append(self._trend.peak_to_peak)
        if mode in ("mean", "both"):
            series.append(self._trend.mean_abs)
        env_max = self._series_max(np.concatenate(series)) if series else peak_max
        self._set_scale_options(self.env_scale_combo, _scale_tops(env_max, _ENVELOPE_SCALE_BASE))

    def _set_scale_options(self, combo: QtWidgets.QComboBox, tops: list[float]) -> None:
        wanted = [None, *tops]
        have = [combo.itemData(i) for i in range(combo.count())]
        if len(have) == len(wanted) and all(_same_option(left, right) for left, right in zip(have, wanted)):
            return
        selected = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("Signal max", None)
        for top in tops:
            combo.addItem(f"0–{_uv_label(top)} µV", float(top))
        combo.setCurrentIndex(_matching_scale_index(combo, selected))
        combo.blockSignals(False)

    def _series_max(self, values: np.ndarray) -> float:
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return 1.0
        return max(float(finite.max()), 1e-3)

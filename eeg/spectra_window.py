"""Compressed and density spectral arrays for one channel.

Time increases downward: the oldest epoch is at the top and the newest is
at the bottom. The CSA starts as a hidden-line drawing of linear power and
can be switched to stacked traces. Both plots share frequency and time.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtWidgets

from eeg.spectrum import EpochSpectrum, epoch_psd
from eeg.viewer import format_clock

# A typical epoch peak (95th percentile of the per-epoch maximum) rises this
# many hop-lengths, so neighboring hidden-line ridges overlap.
_PEAK_HOPS = 3.0
_DB_FLOOR = 1e-20

_EPOCH_SECONDS = (2.0, 4.0, 8.0, 16.0, 30.0, 60.0)
_OVERLAPS = (("0%", 0.0), ("50%", 0.5), ("75%", 0.75))
_FMAX_HZ = (15.0, 30.0, 40.0, 60.0)
_COLOR_SPANS = (
    ("Auto", None),
    ("0–20 dB", (0.0, 20.0)),
    ("0–30 dB", (0.0, 30.0)),
    ("0–40 dB", (0.0, 40.0)),
    ("10–40 dB", (10.0, 40.0)),
)
_VIEW_SECONDS = (
    ("1 min", 60.0),
    ("2 min", 120.0),
    ("5 min", 300.0),
    ("10 min", 600.0),
    ("All", None),
)


class _WheelEater(QtCore.QObject):
    """Keep a combo from changing when the wheel is used to scroll the plots."""

    def eventFilter(self, watched, event):
        if event.type() == QtCore.QEvent.Type.Wheel:
            event.ignore()
            return True
        return False


class _TimeAxis(pg.AxisItem):
    """Clock labels. Data y is minus seconds, so the newest epoch is lowest."""

    def tickStrings(self, values, scale, spacing):
        return [format_clock(-float(value)) for value in values]


class _ScrollView(pg.ViewBox):
    def __init__(self, on_wheel):
        super().__init__()
        self._on_wheel = on_wheel
        self.setMenuEnabled(False)

    def wheelEvent(self, ev, axis=None):
        self._on_wheel(ev.delta())
        ev.accept()


class SpectraWindow(QtWidgets.QMainWindow):
    """Non-modal CSA and DSA for the recording open in the EEG viewer."""

    def __init__(self, source):
        parent = source if isinstance(source, QtWidgets.QWidget) else None
        super().__init__(parent)
        self.setWindowFlag(QtCore.Qt.WindowType.Window)
        self.source = source
        self.setWindowTitle("Spectra — CSA and DSA")
        self.resize(1240, 900)
        self.setMinimumSize(900, 560)

        self._spectrum: EpochSpectrum | None = None
        self._key: tuple | None = None
        self._freqs = np.zeros(0)
        self._power = np.zeros((0, 0))
        self._db = np.zeros((0, 0))
        self._times = np.zeros(0)
        self._step = 1.0
        self._gain = 0.0
        self._df = 1.0
        self._total = 0.0
        self._span = 1.0
        self._t0 = 0.0
        self._curves: list[pg.PlotDataItem] = []
        self._pen = pg.mkPen(0, 0, 0, width=1)
        self._fill = pg.mkBrush(255, 255, 255, 255)
        self._wheel_eater = _WheelEater(self)

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        outer = QtWidgets.QVBoxLayout(central)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSpacing(4)
        self._build_toolbar()

        self.csa = self._make_plot("Compressed spectral array")
        self.dsa = self._make_plot("Density spectral array")
        self.dsa.setYLink(self.csa)
        self.dsa.setXLink(self.csa)

        self.image = pg.ImageItem(axisOrder="row-major")
        self.dsa.addItem(self.image)
        self.bar = pg.ColorBarItem(
            values=(0, 30),
            width=16,
            colorMap="turbo",
            label="dB",
            interactive=True,
            rounding=1,
        )
        self.bar.setImageItem(self.image, insert_in=self.dsa.plotItem)

        self.scroll = QtWidgets.QScrollBar(QtCore.Qt.Orientation.Vertical)
        self.scroll.setEnabled(False)
        self.scroll.valueChanged.connect(self._on_scroll)

        body = QtWidgets.QHBoxLayout()
        body.setSpacing(6)
        body.addWidget(self.csa, 1)
        body.addWidget(self.dsa, 1)
        body.addWidget(self.scroll)
        outer.addLayout(body, 1)

        self.statusBar().showMessage(
            "Newest epoch is at the bottom. The wheel and the scrollbar move through time."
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

        bar.addWidget(QtWidgets.QLabel("Channel"))
        self.channel_combo = combo("Channel. The spectrum uses the band-passed display signal.")
        names = list(self.source.names)
        for index, name in enumerate(names):
            self.channel_combo.addItem(name, index)
        cz = names.index("CZ") if "CZ" in names else 0
        self.channel_combo.setCurrentIndex(cz)

        bar.addWidget(QtWidgets.QLabel("  Signal"))
        self.signal_combo = combo("Display is the band-passed signal. rASR is available after a full-session correction.")
        self.signal_combo.addItem("Display", "display")
        self.signal_combo.addItem("rASR", "rasr")
        rasr_item = self.signal_combo.model().item(1)
        if rasr_item is not None:
            rasr_item.setEnabled(self._rasr_ready())

        bar.addWidget(QtWidgets.QLabel("  Epoch"))
        self.epoch_combo = combo("Epoch length. Bin width is 1 / epoch.")
        for seconds in _EPOCH_SECONDS:
            label = "1 min" if seconds == 60.0 else f"{seconds:g} s"
            self.epoch_combo.addItem(label, seconds)
        self.epoch_combo.setCurrentIndex(_EPOCH_SECONDS.index(4.0))

        bar.addWidget(QtWidgets.QLabel("  Overlap"))
        self.overlap_combo = combo("Fraction of each epoch shared with the next one.")
        for label, value in _OVERLAPS:
            self.overlap_combo.addItem(label, value)
        self.overlap_combo.setCurrentIndex(1)

        bar.addWidget(QtWidgets.QLabel("  Max Hz"))
        self.fmax_combo = combo("Highest frequency drawn. The transform itself is not cut.")
        for hz in _FMAX_HZ:
            self.fmax_combo.addItem(f"{hz:g}", hz)
        self.fmax_combo.setCurrentIndex(_FMAX_HZ.index(30.0))

        bar.addWidget(QtWidgets.QLabel("  CSA"))
        self.style_combo = combo("Hidden line covers older ridges. Stacked draws every trace.")
        self.style_combo.addItem("Hidden line", "hidden")
        self.style_combo.addItem("Stacked", "stacked")

        bar.addWidget(QtWidgets.QLabel("  DSA"))
        self.color_combo = combo("Color scale in dB relative to 1 µV²/Hz. Auto uses the 2nd and 98th percentiles.")
        for label, span in _COLOR_SPANS:
            self.color_combo.addItem(label, span)

        bar.addWidget(QtWidgets.QLabel("  View"))
        self.view_combo = combo("How much time is on screen. The scrollbar moves through the rest.")
        for label, seconds in _VIEW_SECONDS:
            self.view_combo.addItem(label, seconds)
        self.view_combo.setCurrentIndex(1)

        self.channel_combo.currentIndexChanged.connect(self._recompute)
        self.signal_combo.currentIndexChanged.connect(self._recompute)
        self.epoch_combo.currentIndexChanged.connect(self._recompute)
        self.overlap_combo.currentIndexChanged.connect(self._recompute)
        self.fmax_combo.currentIndexChanged.connect(self._apply_fmax)
        self.style_combo.currentIndexChanged.connect(self._draw_csa)
        self.color_combo.currentIndexChanged.connect(self._apply_levels)
        self.view_combo.currentIndexChanged.connect(self._apply_view)

    def _make_plot(self, title: str) -> pg.PlotWidget:
        plot = pg.PlotWidget(
            viewBox=_ScrollView(self._on_wheel),
            axisItems={"left": _TimeAxis(orientation="left")},
        )
        plot.setBackground("w")
        plot.setTitle(title)
        plot.setLabel("bottom", "Frequency", units="Hz")
        plot.setLabel("left", "Time")
        plot.showGrid(x=False, y=False)
        plot.hideButtons()
        plot.setMouseEnabled(x=False, y=False)
        plot.enableAutoRange(x=False, y=False)
        plot.setMenuEnabled(False)
        return plot

    def _channel_index(self) -> int:
        return int(self.channel_combo.currentData())

    def _samples(self) -> np.ndarray:
        index = self._channel_index()
        if self.signal_combo.currentData() == "rasr" and self._rasr_ready():
            return self.source.corrected[index]
        return self.source.data[index]

    def _cache_key(self) -> tuple:
        use_rasr = self.signal_combo.currentData() == "rasr" and self._rasr_ready()
        data = self.source.corrected if use_rasr else self.source.data
        return (
            self._channel_index(),
            use_rasr,
            id(data),
            float(self.epoch_combo.currentData()),
            float(self.overlap_combo.currentData()),
        )

    def _recompute(self) -> None:
        key = self._cache_key()
        if key != self._key or self._spectrum is None:
            self._spectrum = epoch_psd(
                self._samples(),
                float(self.source.fs),
                float(self.epoch_combo.currentData()),
                float(self.overlap_combo.currentData()),
            )
            self._key = key
        self._publish()

    def _apply_fmax(self) -> None:
        if self._spectrum is None:
            self._recompute()
            return
        self._publish()

    def _publish(self) -> None:
        spectrum = self._spectrum
        name = self.channel_combo.currentText()
        if spectrum is None or spectrum.times.size == 0:
            self._freqs = np.zeros(0)
            self._power = np.zeros((0, 0))
            self._db = np.zeros((0, 0))
            self._times = np.zeros(0)
            self._total = 0.0
            self.image.clear()
            self._draw_csa()
            self._apply_view()
            self.statusBar().showMessage(f"{name}: the epoch is longer than the recording.")
            return

        fmax = float(self.fmax_combo.currentData())
        keep = spectrum.freqs <= fmax + 1e-9
        if not np.any(keep):
            keep = np.zeros(spectrum.freqs.shape, dtype=bool)
            keep[0] = True
        self._freqs = spectrum.freqs[keep]
        self._power = np.maximum(spectrum.power[:, keep], 0.0)
        self._times = spectrum.times
        self._step = float(spectrum.step_seconds)
        if self._freqs.size > 1:
            self._df = float(self._freqs[1] - self._freqs[0])
        else:
            self._df = float(spectrum.sample_rate_hz / 2.0)
        self._db = 10.0 * np.log10(np.maximum(self._power, _DB_FLOOR))
        self._total = float(self._times[-1] + self._step)
        self._gain = self._peak_gain()
        self._show_image()
        self._apply_levels()
        self._apply_view()

        signal = "rASR" if self.signal_combo.currentData() == "rasr" and self._rasr_ready() else "display"
        self.statusBar().showMessage(
            f"{name} · {signal} · {self.epoch_combo.currentText()} epochs · "
            f"{self.overlap_combo.currentText()} overlap · 0–{self._freqs[-1]:.2f} Hz · "
            f"{self._times.size} epochs · {self._df:.3f} Hz bins · newest at the bottom"
        )

    def _peak_gain(self) -> float:
        if self._power.size == 0 or self._step <= 0:
            return 0.0
        peaks = self._power.max(axis=1)
        typical = float(np.percentile(peaks, 95))
        if typical <= 0:
            return 0.0
        return (_PEAK_HOPS * self._step) / typical

    def _show_image(self) -> None:
        # ImageItem maps array row 0 to the bottom of the rectangle. Flip so
        # the newest epoch, stored last, is that bottom row.
        shown = np.ascontiguousarray(self._db[::-1])
        self.image.setImage(shown, autoLevels=False, axisOrder="row-major")
        n_bins = self._freqs.size
        x0 = float(self._freqs[0] - 0.5 * self._df)
        y0 = -self._total
        self.image.setRect(x0, y0, n_bins * self._df, self._total - float(self._times[0]))

    def _apply_levels(self) -> None:
        if self._db.size == 0:
            return
        span = self.color_combo.currentData()
        if span is None:
            finite = self._db[np.isfinite(self._db)]
            if finite.size == 0:
                low, high = 0.0, 1.0
            else:
                low, high = (float(v) for v in np.percentile(finite, (2, 98)))
                if high <= low:
                    high = low + 1.0
        else:
            low, high = span
        self.bar.setLevels((low, high))

    def _apply_view(self) -> None:
        requested = self.view_combo.currentData()
        total = self._total
        if total <= 0:
            self.scroll.setEnabled(False)
            self._draw_csa()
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
        self._show_range()

    def _on_scroll(self, value: int) -> None:
        self._t0 = value / 1000.0
        self._show_range()

    def _on_wheel(self, delta: float) -> None:
        if self._total <= 0 or self._span >= self._total:
            return
        notches = delta / 120.0
        self._t0 -= notches * self._span * 0.15
        self._t0 = min(max(0.0, self._t0), max(0.0, self._total - self._span))
        self.scroll.blockSignals(True)
        self.scroll.setValue(int(round(self._t0 * 1000)))
        self.scroll.blockSignals(False)
        self._show_range()

    def _show_range(self) -> None:
        if self._freqs.size == 0:
            return
        x1 = float(self._freqs[-1])
        self.csa.setXRange(0.0, max(x1, self._df), padding=0)
        self.csa.setYRange(-(self._t0 + self._span), -self._t0, padding=0)
        self._draw_csa()

    def _draw_csa(self) -> None:
        hidden = self.style_combo.currentData() == "hidden"
        if self._times.size == 0 or self._freqs.size == 0:
            for curve in self._curves:
                curve.hide()
            return
        reach = 0.0
        if hidden and self._gain > 0 and self._power.size:
            reach = min(60.0, float(self._gain * np.max(self._power)))
        t_hi = self._t0 + self._span + reach
        chosen = np.nonzero((self._times >= self._t0 - 1e-9) & (self._times < t_hi))[0]
        while len(self._curves) < chosen.size:
            curve = pg.PlotDataItem(antialias=True, pen=self._pen)
            self.csa.addItem(curve)
            self._curves.append(curve)
        for extra in self._curves[chosen.size :]:
            extra.hide()
        for slot, index in enumerate(chosen):
            baseline = -float(self._times[index])
            y = baseline + self._gain * self._power[index]
            curve = self._curves[slot]
            if hidden:
                curve.setData(self._freqs, y, pen=self._pen, fillLevel=baseline, brush=self._fill)
            else:
                curve.setData(self._freqs, y, pen=self._pen, fillLevel=None, brush=None)
            curve.setZValue(int(index))
            curve.show()

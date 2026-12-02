"""Amplitude-integrated EEG and the matching envelope.

The contract for a later C++ library is the 1-second series, not the
pixels. Given one trace x[n] in microvolts:

    band-pass: Butterworth, low-pass prototype order 4, bilinear transform,
               −3 dB at the requested cutoffs, forward-only, zero state
               (the same sections as scipy.signal.butter(..., output="sos")
               applied with scipy.signal.sosfilt)
    block      = round(fs) samples, which is 1 s at 500 Hz
    peak[i]    = max(x) − min(x) over block i
    mean[i]    = mean(|x|) over that block

A partial block at the end of the recording is dropped. The display then
compresses these 1-second values: each screen column shows the lowest and
highest peak in that stretch of time. That column's peak envelope is the
highest peak, and its mean envelope is the average of the block means.

The aEEG axis is linear from 0 to 10 µV and logarithmic above 10 µV:

    s(v) = v                         when v ≤ 10
    s(v) = 10 + 10 * log10(v / 10)   when v > 10

Values above the chosen top are drawn at the top.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt

_KNEE_UV = 10.0
_PROTOTYPE_ORDER = 4


@dataclass(frozen=True)
class AmplitudeTrend:
    """One-second amplitude of a single band-passed trace."""

    peak_to_peak: np.ndarray
    mean_abs: np.ndarray
    step_seconds: float
    sample_rate_hz: float


def semilog(microvolts: np.ndarray | float, top_uv: float) -> np.ndarray:
    """Map microvolts onto the aEEG axis. ``top_uv`` is the top of the scale."""
    values = np.clip(np.asarray(microvolts, dtype=np.float64), 0.0, float(top_uv))
    mapped = np.array(values, dtype=np.float64, copy=True).reshape(-1)
    above = mapped > _KNEE_UV
    mapped[above] = _KNEE_UV + _KNEE_UV * np.log10(mapped[above] / _KNEE_UV)
    return mapped.reshape(values.shape)


def amplitude_trend(
    samples: np.ndarray,
    sample_rate_hz: float,
    low_hz: float,
    high_hz: float,
) -> AmplitudeTrend:
    """Band-pass one trace and reduce it to 1-second peak and mean amplitude."""
    if samples.ndim != 1:
        raise ValueError("amplitude_trend expects one trace")
    if sample_rate_hz <= 0:
        raise ValueError("sample rate must be positive")
    if not (0.0 < low_hz < high_hz < sample_rate_hz / 2.0):
        raise ValueError("band edges must sit inside (0, Nyquist)")

    values = np.ascontiguousarray(samples, dtype=np.float64)
    block = max(1, int(round(sample_rate_hz)))
    step_seconds = block / float(sample_rate_hz)
    rate = float(sample_rate_hz)
    if values.size < block:
        empty = np.zeros(0, dtype=np.float64)
        return AmplitudeTrend(empty, empty, step_seconds, rate)

    sections = butter(_PROTOTYPE_ORDER, (float(low_hz), float(high_hz)), btype="bandpass", fs=rate, output="sos")
    filtered = sosfilt(sections, values)
    usable = (filtered.size // block) * block
    shaped = filtered[:usable].reshape(-1, block)
    peak = shaped.max(axis=1) - shaped.min(axis=1)
    mean = np.mean(np.abs(shaped), axis=1)
    return AmplitudeTrend(peak, mean, step_seconds, rate)

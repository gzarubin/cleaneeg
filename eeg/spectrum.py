"""One-sided power spectra of successive epochs.

This is the reference the display uses, and the contract for a later C++
library: same window, same unpadded length, same scaling. Inputs and outputs
are plain arrays so the GUI never has to own the math.

Given one channel x[n] in microvolts, sampled at fs:

    epoch length N = round(epoch_seconds * fs), N >= 2
    hop            = max(1, round(N * (1 - overlap))), 0 <= overlap < 1
    w[n]           = 0.5 - 0.5 * cos(2 * pi * n / (N - 1))     n = 0 .. N-1

w is the symmetric Hann window (NumPy's hanning), not the periodic one.
Epochs are taken from the start of the recording, full length only:

    epoch i starts at sample i * hop, i = 0 .. floor((len(x) - N) / hop)

No zero-padding, so the bin width is exactly fs / N. The transform is the
unnormalized real FFT (NumPy rfft). With S = fs * sum(w**2):

    P[0] = |X[0]|**2 / S
    P[k] = 2 * |X[k]|**2 / S          for 0 < k < Nyquist
    P[Nyquist] = |X[Nyquist]|**2 / S  when N is even

P is a one-sided density in µV²/Hz. The time of an epoch is its start, in
seconds, on the same clock as the EEG viewer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EpochSpectrum:
    """PSD of every full epoch in one channel."""

    power: np.ndarray
    freqs: np.ndarray
    times: np.ndarray
    step_seconds: float
    sample_rate_hz: float


def epoch_psd(
    samples: np.ndarray,
    sample_rate_hz: float,
    epoch_seconds: float,
    overlap: float,
) -> EpochSpectrum:
    """Power spectral density of successive Hann-windowed epochs.

    samples is one channel, in microvolts. overlap is the fraction of each
    epoch shared with the next (0, 0.5, and 0.75 are the values the window
    offers). Returns an empty spectrum when the recording is shorter than
    one epoch.
    """
    if samples.ndim != 1:
        raise ValueError("epoch_psd expects one channel")
    if sample_rate_hz <= 0:
        raise ValueError("sample rate must be positive")
    if epoch_seconds <= 0:
        raise ValueError("epoch length must be positive")
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must be in [0, 1)")

    values = np.ascontiguousarray(samples, dtype=np.float64)
    epoch_n = int(round(epoch_seconds * sample_rate_hz))
    if epoch_n < 2:
        raise ValueError("epoch must contain at least 2 samples")
    step_n = max(1, int(round(epoch_n * (1.0 - overlap))))
    step_seconds = step_n / float(sample_rate_hz)
    rate = float(sample_rate_hz)

    if values.size < epoch_n:
        return EpochSpectrum(
            power=np.zeros((0, 0), dtype=np.float64),
            freqs=np.zeros(0, dtype=np.float64),
            times=np.zeros(0, dtype=np.float64),
            step_seconds=step_seconds,
            sample_rate_hz=rate,
        )

    n_epochs = 1 + (values.size - epoch_n) // step_n
    shape = (n_epochs, epoch_n)
    strides = (step_n * values.strides[0], values.strides[0])
    epochs = np.lib.stride_tricks.as_strided(values, shape=shape, strides=strides)

    ramp = np.arange(epoch_n, dtype=np.float64)
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * ramp / (epoch_n - 1))
    spec = np.fft.rfft(epochs * window, axis=1)
    scale = rate * float(np.dot(window, window))
    power = (spec.real * spec.real + spec.imag * spec.imag) / scale
    if epoch_n % 2 == 0:
        power[:, 1:-1] *= 2.0
    else:
        power[:, 1:] *= 2.0

    times = np.arange(n_epochs, dtype=np.float64) * step_seconds
    freqs = np.fft.rfftfreq(epoch_n, d=1.0 / rate)
    return EpochSpectrum(
        power=power,
        freqs=freqs,
        times=times,
        step_seconds=step_seconds,
        sample_rate_hz=rate,
    )

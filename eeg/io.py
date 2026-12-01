"""Read the per-channel binary EEG files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from eeg.config import CHANNEL_ORDER, DATA_DIR, SAMPLE_RATE_HZ
from eeg.filtering import filter_to_microvolts


def channel_file(folder: Path, name: str) -> Path:
    return folder / f"EEGSignal_{name}.bin"


@dataclass
class Recording:
    """Filtered display signal. ``microvolts`` is shaped (channels, samples)."""

    folder: Path
    names: tuple[str, ...]
    sample_rate_hz: float
    microvolts: np.ndarray
    filter_labels: tuple[str, ...]

    @property
    def n_channels(self) -> int:
        return int(self.microvolts.shape[0])

    @property
    def n_samples(self) -> int:
        return int(self.microvolts.shape[1])

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.sample_rate_hz


def save_corrected_volts(folder: Path, names: tuple[str, ...], microvolts: np.ndarray) -> None:
    """Write rASR output as little-endian float64 volts, one file per channel.

    ``microvolts`` is shaped (channels, samples), same length as the source files.
    Values are stored in volts, matching ``EEGSignal_<name>.bin``.
    """
    if microvolts.ndim != 2 or microvolts.shape[0] != len(names):
        raise ValueError(f"Expected ({len(names)}, samples), got {microvolts.shape}")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    scale = np.float64(1e-6)
    for index, name in enumerate(names):
        volts = np.multiply(microvolts[index], scale, dtype=np.float64).astype("<f8", copy=False)
        volts.tofile(channel_file(folder, name))


def load_raw_volts(folder: Path | None = None, on_channel=None) -> tuple[tuple[str, ...], np.ndarray]:
    """Load every channel as float64 volts, shape (channels, samples).

    ``on_channel(index, count, name)`` is called after each file is read.
    """
    folder = Path(folder) if folder is not None else DATA_DIR
    if not folder.is_dir():
        raise FileNotFoundError(f"EEG folder not found:\n{folder}")

    channels: list[np.ndarray] = []
    n_samples: int | None = None
    sample_bytes = np.dtype("<f8").itemsize
    count = len(CHANNEL_ORDER)
    for index, name in enumerate(CHANNEL_ORDER):
        path = channel_file(folder, name)
        if not path.is_file():
            raise FileNotFoundError(f"Missing channel file:\n{path}")
        size = path.stat().st_size
        if size % sample_bytes != 0:
            raise ValueError(f"{path.name} is {size} bytes, not a whole number of float64 samples")
        samples = np.fromfile(path, dtype="<f8")
        if n_samples is None:
            n_samples = int(samples.size)
            if n_samples == 0:
                raise ValueError(f"{path.name} is empty")
        elif samples.size != n_samples:
            raise ValueError(f"{path.name} has {samples.size} samples, expected {n_samples}")
        channels.append(samples)
        if on_channel is not None:
            on_channel(index, count, name)

    return CHANNEL_ORDER, np.vstack(channels)


def load_recording(folder: Path | None = None, on_progress=None) -> Recording:
    """Load the recording and apply the display filters.

    ``on_progress(step, total, message)`` uses a 1-based ``step`` that equals
    ``total`` after the last channel has been filtered.
    """
    folder = Path(folder) if folder is not None else DATA_DIR
    count = len(CHANNEL_ORDER)
    total = count * 2

    def on_load(index: int, n: int, name: str) -> None:
        if on_progress is not None:
            on_progress(index + 1, total, f"Loaded {name} ({index + 1}/{n})")

    if on_progress is not None:
        on_progress(0, total, "Loading channels...")
    names, volts = load_raw_volts(folder, on_channel=on_load)

    def on_filter(index: int, n: int) -> None:
        if on_progress is not None:
            on_progress(n + index + 1, total, f"Filtering {names[index]} ({index + 1}/{n})")

    microvolts, labels = filter_to_microvolts(volts, on_channel=on_filter)
    return Recording(
        folder=folder,
        names=names,
        sample_rate_hz=SAMPLE_RATE_HZ,
        microvolts=microvolts,
        filter_labels=labels,
    )

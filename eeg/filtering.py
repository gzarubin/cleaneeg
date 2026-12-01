"""Display filtering through the Filters SDK DLL.

Each filter keeps internal state, so a channel is filtered from the first sample
to the last, and the state is cleared before the next channel.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import numpy as np

from eeg.config import DISPLAY_FILTERS, FILTER_DLL


def _dll_path() -> Path:
    if sys.maxsize > 2**32:
        return FILTER_DLL
    return FILTER_DLL.parent.parent / "windows-x86" / "filters.dll"


def _load_library(path: Path) -> ctypes.CDLL:
    if not path.is_file():
        raise FileNotFoundError(f"filters.dll not found:\n{path}")
    lib = ctypes.CDLL(str(path))
    lib.create_custom_TFilter_FromFile.restype = ctypes.c_void_p
    lib.create_custom_TFilter_FromFile.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint8)]
    lib.TFilter_Filter_array.restype = None
    lib.TFilter_Filter_array.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.TFilter_Reset.restype = None
    lib.TFilter_Reset.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)]
    lib.delete_TFilter.restype = None
    lib.delete_TFilter.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)]
    return lib


class _IirFilter:
    def __init__(self, lib: ctypes.CDLL, coeff_path: Path):
        self._lib = lib
        self._ptr: int | None = None
        if not coeff_path.is_file():
            raise FileNotFoundError(f"Filter coefficients not found:\n{coeff_path}")
        status = ctypes.c_uint8(0)
        pointer = lib.create_custom_TFilter_FromFile(os.fsencode(coeff_path), ctypes.byref(status))
        if status.value or not pointer:
            raise RuntimeError(f"Filters DLL rejected coefficient file:\n{coeff_path}")
        self._ptr = pointer

    def reset(self) -> None:
        status = ctypes.c_uint8(0)
        self._lib.TFilter_Reset(self._ptr, ctypes.byref(status))
        if status.value:
            raise RuntimeError("TFilter_Reset failed")

    def apply(self, samples: np.ndarray) -> None:
        count = ctypes.c_int(samples.size)
        status = ctypes.c_uint8(0)
        self._lib.TFilter_Filter_array(
            self._ptr,
            samples.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(count),
            ctypes.byref(status),
        )
        if status.value:
            raise RuntimeError("TFilter_Filter_array failed")

    def close(self) -> None:
        if self._ptr is None:
            return
        status = ctypes.c_uint8(0)
        self._lib.delete_TFilter(self._ptr, ctypes.byref(status))
        self._ptr = None


class FilterChain:
    """High-pass, low-pass, then the three mains notches, in that order."""

    def __init__(self, coeff_files: tuple[tuple[str, Path], ...] = DISPLAY_FILTERS):
        self.labels = tuple(label for label, _ in coeff_files)
        self._lib = _load_library(_dll_path())
        self._filters = [_IirFilter(self._lib, path) for _, path in coeff_files]

    def apply(self, samples: np.ndarray) -> None:
        """Filter one channel in place. ``samples`` is contiguous float64 volts."""
        if samples.dtype != np.float64 or not samples.flags["C_CONTIGUOUS"] or samples.ndim != 1:
            raise ValueError("Filter input must be a contiguous 1-D float64 array")
        for filt in self._filters:
            filt.reset()
        for filt in self._filters:
            filt.apply(samples)

    def close(self) -> None:
        for filt in self._filters:
            filt.close()
        self._filters.clear()


def filter_to_microvolts(volts: np.ndarray, on_channel=None) -> tuple[np.ndarray, tuple[str, ...]]:
    """Return float32 microvolts, shape (channels, samples), and the filter labels.

    ``volts`` is not modified. ``on_channel(index, count)`` is called before each channel.
    """
    if volts.ndim != 2:
        raise ValueError(f"Expected a (channels, samples) array, got shape {volts.shape}")
    microvolts = np.empty(volts.shape, dtype=np.float32)
    chain = FilterChain()
    try:
        for index in range(volts.shape[0]):
            if on_channel is not None:
                on_channel(index, volts.shape[0])
            row = np.array(volts[index], dtype=np.float64, copy=True)
            chain.apply(row)
            microvolts[index] = row * 1e6
        labels = chain.labels
    finally:
        chain.close()
    if not np.isfinite(microvolts).all():
        raise RuntimeError("Filtering produced non-finite samples")
    return microvolts, labels

"""Offline rASR over the whole recording.

The library calibrates on one stretch of the stream, passes that stretch through
unchanged, and reconstructs later windows whose amplitude exceeds the cutoff.
"""

from __future__ import annotations

import ctypes
import os
import sys
from ctypes import POINTER, byref, c_char, c_double, c_int32, c_size_t, c_uint8, c_uint32, c_void_p
from pathlib import Path

import numpy as np

from eeg.config import (
    RASR_CALIBRATION_DURATION_S,
    RASR_CALIBRATION_MIN_S,
    RASR_CALIBRATION_START_S,
    RASR_DLL,
    SAMPLE_RATE_HZ,
)


class _Setting(ctypes.Structure):
    _fields_ = (
        ("step_size", c_int32),
        ("window_size", c_int32),
        ("sampling_rate", c_int32),
        ("channels_numb", c_int32),
        ("start_calibration_seconds", c_int32),
        ("duration_calibration", c_int32),
        ("reject_cutoff", c_double),
    )


class _Status(ctypes.Structure):
    _fields_ = (
        ("Success", c_uint8),
        ("Error", c_uint32),
        ("ErrorMsg", c_char * 512),
    )


_lib = None
_dll_dirs: list[object] = []


def _dll_path() -> Path:
    if sys.maxsize > 2**32:
        return RASR_DLL
    return RASR_DLL.with_name("rasrlib-x86.dll")


def _library() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    path = _dll_path()
    if not path.is_file():
        raise FileNotFoundError(f"rASR library not found:\n{path}")
    if hasattr(os, "add_dll_directory"):
        _dll_dirs.append(os.add_dll_directory(str(path.parent)))
    lib = ctypes.CDLL(str(path))

    lib.createrASRMath.restype = c_void_p
    lib.createrASRMath.argtypes = (_Setting, POINTER(_Status))

    # This DLL returns the status struct by value. The later source drop uses an
    # out-pointer instead; the shipped binary matches the Python wrapper.
    lib.rASRAddChannelData.restype = _Status
    lib.rASRAddChannelData.argtypes = (c_void_p, c_int32, POINTER(c_double), c_size_t)

    lib.rASRProcessChannels.restype = _Status
    lib.rASRProcessChannels.argtypes = (c_void_p,)

    lib.rASRGetChannelData.restype = _Status
    lib.rASRGetChannelData.argtypes = (c_void_p, c_int32, POINTER(c_double), c_size_t)

    lib.freerASRMath.restype = _Status
    lib.freerASRMath.argtypes = (c_void_p,)

    _lib = lib
    return lib


def _raise_if(status: _Status, action: str) -> None:
    if status.Success:
        return
    message = ctypes.string_at(ctypes.addressof(status.ErrorMsg), 511).split(b"\0", 1)[0]
    detail = message.decode("utf-8", "replace").strip()
    detail = detail or f"success {status.Success}, error {status.Error}"
    raise RuntimeError(f"rASR {action} failed: {detail}")


class RasrStream:
    """One rASR run that advances a single step at a time.

    ``corrected`` starts as a copy of the input. Each ``step`` call feeds the next
    ``step_samples`` and, once calibration has finished, writes the library output
    into that slice. Earlier slices stay equal to the input.
    """

    def __init__(
        self,
        microvolts: np.ndarray,
        reject_cutoff: float,
        sample_rate_hz: float = SAMPLE_RATE_HZ,
        calibration_start_s: int = RASR_CALIBRATION_START_S,
        calibration_duration_s: int = RASR_CALIBRATION_DURATION_S,
    ):
        if microvolts.ndim != 2:
            raise ValueError(f"Expected (channels, samples), got {microvolts.shape}")
        n_channels, n_samples = microvolts.shape
        if n_channels < 2 or n_samples < 2:
            raise ValueError("rASR needs at least two channels and two samples")

        sample_rate = int(round(sample_rate_hz))
        if sample_rate % 10 != 0:
            raise ValueError(f"Sample rate {sample_rate} Hz is not divisible by 10")
        calibration_start_s = int(calibration_start_s)
        calibration_duration_s = int(calibration_duration_s)
        if calibration_start_s < 0:
            raise ValueError("rASR calibration cannot start before 0 s")
        if calibration_duration_s < RASR_CALIBRATION_MIN_S:
            raise ValueError(f"rASR calibration must last at least {RASR_CALIBRATION_MIN_S} s")
        if (calibration_start_s + calibration_duration_s) * sample_rate > n_samples:
            raise ValueError("The recording is shorter than the rASR calibration interval")

        self.step_samples = sample_rate // 10
        self.window_samples = sample_rate // 2
        self.calibration_end = (calibration_start_s + calibration_duration_s) * sample_rate
        self.n_steps = n_samples // self.step_samples
        self.cursor = 0
        self.index = 0
        self.corrected = np.array(microvolts, dtype=np.float32, copy=True)
        self._source = microvolts
        self._incoming = np.empty(self.step_samples, dtype=np.float64)
        self._outgoing = np.empty((n_channels, self.step_samples), dtype=np.float64)
        self._in_ptr = self._incoming.ctypes.data_as(POINTER(c_double))
        self._closed = False

        lib = _library()
        status = _Status()
        settings = _Setting(
            self.step_samples,
            self.window_samples,
            sample_rate,
            n_channels,
            calibration_start_s,
            calibration_duration_s,
            float(reject_cutoff),
        )
        handle = lib.createrASRMath(settings, byref(status))
        if not handle:
            _raise_if(status, "create")
            raise RuntimeError("rASR create returned a null handle")
        self._lib = lib
        self._handle = handle

    def step(self) -> bool:
        """Process the next step. Return False when the recording is exhausted."""
        if self._closed or self.index >= self.n_steps:
            return False
        start = self.index * self.step_samples
        stop = start + self.step_samples
        n_channels = self._outgoing.shape[0]
        for channel in range(n_channels):
            self._incoming[:] = self._source[channel, start:stop]
            _raise_if(
                self._lib.rASRAddChannelData(self._handle, channel, self._in_ptr, self.step_samples),
                "add channel",
            )
        _raise_if(self._lib.rASRProcessChannels(self._handle), "process")
        for channel in range(n_channels):
            out_ptr = self._outgoing[channel].ctypes.data_as(POINTER(c_double))
            _raise_if(
                self._lib.rASRGetChannelData(self._handle, channel, out_ptr, self.step_samples),
                "read channel",
            )
        # Until calibration finishes the DLL writes zeros. Leave the original samples.
        if start >= self.calibration_end and np.any(self._outgoing):
            self.corrected[:, start:stop] = self._outgoing
        self.index += 1
        self.cursor = stop
        return True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._handle:
            self._lib.freerASRMath(self._handle)
            self._handle = None


def apply_rasr(
    microvolts: np.ndarray,
    reject_cutoff: float,
    sample_rate_hz: float = SAMPLE_RATE_HZ,
    on_progress=None,
    calibration_start_s: int = RASR_CALIBRATION_START_S,
    calibration_duration_s: int = RASR_CALIBRATION_DURATION_S,
) -> np.ndarray:
    """Return a float32 copy with rASR applied. ``microvolts`` is (channels, samples).

    Calibration covers ``calibration_duration_s`` whole seconds beginning at
    ``calibration_start_s``. ``on_progress(done, total)`` may return False to stop.
    A stopped run raises ``InterruptedError`` and leaves ``microvolts`` unchanged.
    """
    stream = RasrStream(
        microvolts,
        reject_cutoff,
        sample_rate_hz,
        calibration_start_s,
        calibration_duration_s,
    )
    try:
        while stream.step():
            if on_progress is not None and stream.index % 20 == 0:
                if on_progress(stream.index, stream.n_steps) is False:
                    raise InterruptedError("rASR cancelled")
        if on_progress is not None:
            on_progress(stream.n_steps, stream.n_steps)
        if not np.isfinite(stream.corrected).all():
            raise RuntimeError("rASR produced non-finite samples")
        return stream.corrected
    finally:
        stream.close()

"""Paths and display settings for the 21-channel recording."""

from pathlib import Path

DATA_DIR = Path(r"E:\Neurotech\EEG_21CH_LONG")
CORRECTED_DIR = DATA_DIR / "CorrectedEEG"
SAMPLE_RATE_HZ = 500.0

# Unfiltered binary files, one channel each: little-endian float64, volts.
CHANNEL_ORDER = (
    "Fp1", "FpZ", "Fp2",
    "F7", "F3", "FZ", "F4", "F8",
    "T3", "C3", "CZ", "C4", "T4",
    "T5", "P3", "PZ", "P4", "T6",
    "O1", "OZ", "O2",
)

_WRAPPER = Path(r"D:\Androxim\WORK\NEUROTECH\DLL_Filters_Git\filters-sdk\wrappers\python")
FILTER_DLL = _WRAPPER / "filters_lib" / "libs" / "windows-x64" / "filters.dll"

# Coefficient text files for the Filters SDK (create_custom_TFilter_FromFile).
# HP 0.5 Hz and the notches live in the 500 Hz set.
# There is no 60 Hz low-pass in that folder; LP_60_500.dat is the same
# coefficient family (500 Hz sampling) and sits next to it.
COEFF_DIR = Path(r"D:\Androxim\WORK\NEUROTECH\FILTERS\500Hz")
DISPLAY_FILTERS = (
    ("High-pass 0.5 Hz", COEFF_DIR / "HP05_500.dat"),
    ("Low-pass 60 Hz", Path(r"D:\Androxim\WORK\NEUROTECH\FILTERS\FiltersVEC\LP_60_500.dat")),
    ("Band-stop 50 Hz", COEFF_DIR / "BS4555_500.dat"),
    ("Band-stop 100 Hz", COEFF_DIR / "BS95105_500.dat"),
    ("Band-stop 150 Hz", COEFF_DIR / "BS145155_500.dat"),
)

# Distance between channel baselines, in microvolts.
SENSITIVITY_UV = (10, 20, 30, 50, 70, 100, 150, 200, 500, 1000, 2000, 5000, 10000, 20000)
DEFAULT_SENSITIVITY_UV = 50

# Visible page length, in seconds.
WINDOW_SECONDS = (5, 10, 20, 30, 60)
DEFAULT_WINDOW_S = 10

# The records carry about -50 mV of DC. The 0.5 Hz high-pass settles in a few seconds.
INITIAL_VIEW_S = 8.0

# Above this many samples in the page, draw a min/max envelope so spikes stay visible.
DISPLAY_POINTS = 8000

# rASR. Calibration is [start, start + duration) seconds of the display-filtered signal.
RASR_DLL = Path(
    r"D:\Androxim\WORK\NEUROTECH\DLL_rASR\rasr_lib\src\wrappers\python\rASRLib\rasr\libs\win\rasrlib-x64.dll"
)
RASR_CALIBRATION_START_S = 5
RASR_CALIBRATION_DURATION_S = 20
RASR_CALIBRATION_MIN_S = 10
RASR_DEFAULT_CUTOFF = 5.0
RASR_CUTOFF_MIN = 1.0
RASR_CUTOFF_MAX = 15.0

"""Scroll through the 21-channel EEG recording.

Open this folder in PyCharm and run main.py (configuration "View EEG").
Interpreter: E:\\Programs\\Python312\\python.exe
The packages in requirements.txt are already installed for that interpreter.
A project virtual environment with access to those packages is in .venv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from eeg.config import DATA_DIR


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Display and scroll the 21-channel EEG recording."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_DIR,
        help="Folder with EEGSignal_<channel>.bin files (float64 volts, 500 Hz).",
    )
    args = parser.parse_args(argv)
    from eeg.viewer import run_viewer

    return run_viewer(args.data)


if __name__ == "__main__":
    sys.exit(main())

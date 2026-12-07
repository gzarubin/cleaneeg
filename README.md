# CleanEEG

Utility for long sessions multi-channel EEG recordings analysis.
Provides with functionality:

- Artifacts correction (Riemannian Artifact Subspace Reconstruction, rASR) in two modes: full session or iterative 
- Compressed Spectral Array
- Spectral Density Array
- amplitude EEG (aEEG) + envelope

The repository includes a default 15-minute, 21-channel EEG session recorded at 500 Hz.

The interface is PyQt6. Display filtering and rASR run through C++ libraries.
The spectrum, aEEG, and envelope are NumPy and SciPy based.

### Review page and iterative rASR

The 21 channels, with the calibration window and the corrected signal growing to the left of the cursor.

![Review page during iterative rASR](docs/screenshots/iterative-rasr.PNG)

### Compressed and density spectral arrays

The newest epoch is at the bottom of both plots.

![Compressed spectral array and density spectral array](docs/screenshots/spectra.PNG)

### aEEG and envelope

Semilog aEEG band on top, peak and mean envelope underneath. Time runs left to right.

![aEEG band and amplitude envelope](docs/screenshots/envelope.PNG)

## Review page

Channels are drawn anterior to posterior, Fp1 at the top and O2 at the bottom. A page can be 5, 10, 20, 30, or 60 seconds, at a scale from 10 µV to 20 mV per channel spacing. Drag, the wheel, or the scrollbar moves through the recording. Pages longer than the screen are drawn as a min/max envelope, so spikes stay visible without plotting every sample.

The stored files are unfiltered volts. What is shown passed through:

- high-pass 0.5 Hz
- low-pass 60 Hz
- band-stop at 50, 100, and 150 Hz

## rASR

rASR calibrates on the band-passed display signal, then reconstructs later windows whose amplitude exceeds the cutoff.

- Calibration defaults to 5–25 s. The start can move. The interval must last at least 10 s.
- Cutoff runs from 1 to 15, default 5.
- **Apply rASR** processes the whole recording.
- **Apply rASR (show iterations)** does not precompute the file. Each frame is one 0.1 s library step. The corrected trace (green) grows from the calibration start through the cursor, and the page follows that cursor. Stop keeps only the prefix that has been processed.
- **Export corrected** turns on only after the whole session has been corrected. It writes the same channel names and the same length, as little-endian float64 volts.

## Spectra

**Spectra** opens a second window for one channel (CZ by default).

- **CSA** starts as a hidden-line plot of linear power. A control switches it to stacked traces. Newer epochs sit lower and cover older ridges.
- **DSA** is the same epochs in dB (re 1 µV²/Hz) on a color scale, either automatic percentiles or a fixed range.
- Epoch length is 2, 4, 8, 16, or 30 s, or 1 min. Overlap is 0, 50, or 75%. The frequency axis stops at 15, 30, 40, or 60 Hz.
- The spectrum is a one-sided Hann-windowed FFT with no zero-padding, so the bin width is exactly the sample rate divided by the epoch length. Changing the frequency limit does not recompute the transform.

The rASR trace is offered here only after a full-session correction.

## aEEG and envelope

**aEEG** opens a third window. Both plots share one time axis, with the newest samples on the right.

The trace is one channel, or a bipolar pair (F3–F4, C3–C4, P3–P4, O1–O2). An extra band-pass (2–15 Hz by default, also 1–20 and 2–20) is applied on top of the display filters: Butterworth, order-4 low-pass prototype, forward only.

Each second becomes two numbers: peak-to-peak, and the mean absolute amplitude. On a long view, each screen column compresses the seconds inside it.

- The **aEEG** band is the lowest and highest peak in the column, on a semilog axis that is linear from 0 to 10 µV and logarithmic above that.
- The **envelope** draws the peak (the column’s highest peak) and the mean (the average of the one-second means). Either line can be hidden.
- The scale can follow the maximum in the signal, or a fixed 1–2–5 range that extends until it covers that maximum.
- The view is 1, 2, 5, 10, or 30 minutes, 1, 3, or 6 hours, or the whole recording.

As with the spectra, the rASR source is available only after the full session is corrected.

## Data

One file per channel, named `EEGSignal_<name>.bin`:

| | |
| --- | --- |
| Rate | 500 Hz |
| Format | little-endian float64, volts, unfiltered |
| Order | Fp1, FpZ, Fp2, F7, F3, FZ, F4, F8, T3, C3, CZ, C4, T4, T5, P3, PZ, P4, T6, O1, OZ, O2 |

The default session is included at `eeg_data/default_session`: 15 minutes, 21 channels, recorded at 500 Hz. `DATA_DIR` in `eeg/config.py` points there, so `python main.py` opens it. Pass `--data` to open another folder of the same files. Corrected exports go to `CorrectedEEG` inside the session folder.

## Run

Python 3.12. From the project directory:

```bash
pip install -r requirements.txt
python main.py
python main.py --data path\to\another_session
```

`requirements.txt` asks for NumPy, SciPy, PyQt6, and pyqtgraph. Display filtering and rASR use the Windows libraries shipped in `native/`:

| Path | Contents |
| --- | --- |
| `native/filters/windows-x64/filters.dll` | 64-bit display filters |
| `native/filters/windows-x86/filters.dll` | 32-bit display filters |
| `native/filters/coeffs/` | High-pass, low-pass, and mains-notch coefficients |
| `native/rasr/rasrlib-x64.dll` | 64-bit rASR |
| `native/rasr/rasrlib-x86.dll` | 32-bit rASR |

`eeg/config.py` points at these files. The libraries need the [Visual C++ 2015–2022 redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist), which is already present on most Windows machines.

## Layout

| Module | Role |
| --- | --- |
| `main.py` | Command line and startup |
| `eeg/viewer.py` | Review page, rASR controls, export |
| `eeg/filtering.py` | Display filter chain |
| `eeg/rasr.py` | rASR library binding and streaming steps |
| `eeg/io.py` | Read source files, write corrected volts |
| `eeg/spectrum.py` | Epoch power spectra |
| `eeg/spectra_window.py` | CSA and DSA |
| `eeg/aeeg.py` | One-second peak and mean, semilog map |
| `eeg/aeeg_window.py` | aEEG and envelope |
| `eeg/config.py` | Paths, channel order, defaults |

## License

[MIT](LICENSE).

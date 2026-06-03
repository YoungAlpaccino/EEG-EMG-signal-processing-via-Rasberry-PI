"""
Signal cleaning - turn raw, noisy electrode readings into a usable signal.

Two steps that almost every biosignal pipeline uses:
  1. Band-pass: keep only the frequencies that matter for this signal type,
     removing slow drift (sweat, movement) and high-frequency hash.
  2. Notch:     surgically remove the 50/60 Hz hum from mains power lines.
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt


def bandpass(signal: np.ndarray, fs: float, low: float, high: float, order: int = 4) -> np.ndarray:
    """Keep frequencies between `low` and `high` Hz. Zero-phase (no time shift)."""
    # Guard the upper edge against the Nyquist limit (fs / 2).
    high = min(high, fs / 2.0 - 1.0)
    sos = butter(order, [low, high], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, signal)


def notch(signal: np.ndarray, fs: float, freq: float = 50.0, q: float = 30.0) -> np.ndarray:
    """Remove a narrow band around `freq` Hz (mains hum)."""
    if freq >= fs / 2.0:
        return signal  # can't notch above Nyquist
    b, a = iirnotch(freq, q, fs)
    return filtfilt(b, a, signal)


def clean(signal: np.ndarray, fs: float, bandpass_range, mains_hz: float) -> np.ndarray:
    """Full cleaning pass: band-pass then notch."""
    out = bandpass(signal, fs, bandpass_range[0], bandpass_range[1])
    out = notch(out, fs, mains_hz)
    return out

"""
Feature extraction - boil a chunk of signal down to a few meaningful numbers.

Two families:
  - Frequency-domain: how much energy sits in each band (the classic EEG view).
  - Time-domain:      amplitude (RMS) and how "busy" the signal is (zero-crossings,
                      key for EMG muscle activity).
"""

import numpy as np
from scipy.signal import welch

# np.trapz was renamed to np.trapezoid in NumPy 2.0. Support both.
_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def band_powers(signal: np.ndarray, fs: float, bands: dict) -> dict:
    """Energy in each named frequency band, via Welch's power spectral density."""
    nperseg = int(min(len(signal), fs * 2))
    freqs, psd = welch(signal, fs=fs, nperseg=nperseg)

    powers = {}
    for name, (lo, hi) in bands.items():
        mask = (freqs >= lo) & (freqs < hi)
        powers[name] = float(_trapz(psd[mask], freqs[mask])) if mask.any() else 0.0

    total = sum(powers.values()) or 1.0
    # Relative power (fraction of total) is often more useful than absolute.
    relative = {name: p / total for name, p in powers.items()}
    return {"absolute": powers, "relative": relative, "dominant": max(relative, key=relative.get)}


def rms(signal: np.ndarray) -> float:
    """Root-mean-square amplitude - overall signal strength."""
    return float(np.sqrt(np.mean(signal ** 2)))


def zero_crossing_rate(signal: np.ndarray) -> float:
    """How often the signal crosses zero per sample - a cheap 'busyness' measure."""
    return float(np.mean(np.diff(np.sign(signal)) != 0))


def time_features(signal: np.ndarray) -> dict:
    return {
        "rms": rms(signal),
        "variance": float(np.var(signal)),
        "peak_to_peak": float(np.ptp(signal)),
        "zero_crossing_rate": zero_crossing_rate(signal),
    }

"""
Anomaly detection - find windows of signal that don't look like the rest.

Method: slide a window across the signal, compute each window's RMS amplitude,
then flag windows whose amplitude is a statistical outlier (robust z-score using
the median + MAD, which isn't thrown off by the very spikes we're hunting for).

This catches the common cases: EEG seizure-like bursts, EMG spasms, and dropouts.
"""

import numpy as np

from .features import rms


def _robust_z(values: np.ndarray) -> np.ndarray:
    """Z-score using median + MAD instead of mean + std (outlier-resistant)."""
    median = np.median(values)
    mad = np.median(np.abs(values - median)) or 1e-9
    # 1.4826 scales MAD to be comparable to standard deviation for normal data.
    return (values - median) / (1.4826 * mad)


def detect(signal: np.ndarray, fs: float, window_s: float = 1.0, z_thresh: float = 3.5) -> dict:
    """
    Returns per-window scores and a list of anomalous segments.
    Each anomaly is {start_s, end_s, z, kind} where kind is 'high' or 'low'.
    """
    w = max(1, int(window_s * fs))
    n_windows = len(signal) // w

    rms_vals = np.array([rms(signal[i * w:(i + 1) * w]) for i in range(n_windows)])
    z = _robust_z(rms_vals)

    anomalies = []
    for i in range(n_windows):
        if abs(z[i]) > z_thresh:
            anomalies.append({
                "start_s": round(i * w / fs, 3),
                "end_s": round((i + 1) * w / fs, 3),
                "z": round(float(z[i]), 2),
                "kind": "high" if z[i] > 0 else "low",  # high = burst, low = dropout
            })

    return {
        "window_s": window_s,
        "z_thresh": z_thresh,
        "rms_per_window": rms_vals,
        "z_per_window": z,
        "anomalies": anomalies,
    }

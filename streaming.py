"""
Live streaming - process the signal window-by-window as it arrives, instead of
analyzing one fixed 10-second batch.

The hard part vs. batch mode: in batch we z-score every window against the whole
recording. Live, we don't have the future yet - so we keep a ROLLING BASELINE of
recent normal windows and score each new window against that. Anomalous windows
are deliberately NOT added to the baseline, so a long event can't "hide" by
slowly becoming the new normal.

This is the exact processor you'd feed real ADC samples on the Pi.
"""

import time
from collections import deque

import numpy as np

from .config import get_profile, MAINS_HZ
from .acquisition import get_source
from .filters import clean
from .features import rms
from .reporting import make_reporter


class StreamProcessor:
    """Stateful online detector. Feed it one window of raw samples at a time."""

    def __init__(self, signal_type, fs, window_s=1.0, buffer_s=4.0,
                 z_thresh=3.5, min_baseline=6, baseline_windows=30):
        self.profile = get_profile(signal_type)
        self.fs = fs
        self.window_s = window_s
        self.w = int(window_s * fs)
        # Rolling raw buffer so we filter with context (avoids per-window edge artifacts).
        self.buffer = deque(maxlen=int(buffer_s * fs))
        # Recent NORMAL window RMS values -> the baseline we compare against.
        self.rms_hist = deque(maxlen=baseline_windows)
        self.z_thresh = z_thresh
        self.min_baseline = min_baseline
        self.elapsed_s = 0.0

    def push(self, raw_window: np.ndarray) -> dict:
        self.buffer.extend(np.asarray(raw_window, dtype=float))
        buf = np.asarray(self.buffer)

        filtered = clean(buf, self.fs, self.profile["bandpass"], MAINS_HZ)
        window = filtered[-len(raw_window):]   # the newest window, cleanly filtered
        r = rms(window)

        z, is_anom = 0.0, False
        if len(self.rms_hist) >= self.min_baseline:
            hist = np.array(self.rms_hist)
            med = np.median(hist)
            mad = np.median(np.abs(hist - med))
            # Floor the spread: an ultra-stationary baseline drives MAD -> 0, which
            # would explode z-scores for trivial deviations (false positives).
            mad = max(mad, 1e-9, 0.05 * abs(med))
            z = (r - med) / (1.4826 * mad)
            is_anom = abs(z) > self.z_thresh

        start = self.elapsed_s
        self.elapsed_s += self.window_s

        # Only clean windows update the baseline.
        if not is_anom:
            self.rms_hist.append(r)

        return {
            "start_s": round(start, 3),
            "end_s": round(self.elapsed_s, 3),
            "rms": round(r, 3),
            "z": round(float(z), 2),
            "is_anomaly": bool(is_anom),
            "kind": "high" if z > 0 else "low",
            "warming_up": len(self.rms_hist) < self.min_baseline and not is_anom,
        }


def run_stream(signal_type="eeg", duration_s=20.0, source="synthetic",
               realtime=False, broker=None, device_id="pi-01", seed=42):
    """
    Drive the StreamProcessor over a signal, printing each window live and
    reporting anomalies (console or MQTT). `realtime=True` paces it at wall-clock
    speed (sleeps between windows) to simulate a true live feed.
    """
    profile = get_profile(signal_type)
    fs = profile["fs"]

    src = get_source(source, signal_type, fs, seed)
    raw, fs, _truth = src.read(duration_s)   # synthetic gives the whole array; we chunk it

    proc = StreamProcessor(signal_type, fs)
    reporter = make_reporter(device_id, broker)

    w = proc.w
    n_windows = len(raw) // w
    anomalies = []

    print(f"\nStreaming {signal_type.upper()} @ {fs} Hz - {n_windows} windows "
          f"({proc.window_s}s each){' [realtime]' if realtime else ''}\n")
    try:
        for i in range(n_windows):
            res = proc.push(raw[i * w:(i + 1) * w])
            tag = "  <== ANOMALY" if res["is_anomaly"] else ("  (warming up)" if res["warming_up"] else "")
            print(f"  {res['start_s']:5.1f}-{res['end_s']:5.1f}s   "
                  f"rms={res['rms']:8.2f}   z={res['z']:6.2f}{tag}")
            if res["is_anomaly"]:
                anomalies.append(res)
                reporter.report({"device": device_id, "signal": signal_type, **res})
            if realtime:
                time.sleep(proc.window_s)
    finally:
        reporter.close()

    print(f"\nStream finished. {len(anomalies)} anomaly window(s) detected & reported.")
    return anomalies

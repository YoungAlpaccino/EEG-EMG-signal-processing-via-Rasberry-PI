"""
Acquisition - where the signal comes from.

Two sources behind one interface:
  - SyntheticSource: generates realistic EEG/EMG with KNOWN anomalies injected,
    so you can develop and test the whole pipeline on any PC with no hardware.
  - HardwareSource:  reads from a real biosignal front-end on the Raspberry Pi
    (stubbed - fill in for your specific ADC/board; notes below).

Both return: (signal: np.ndarray, fs: float, truth: list-of-anomaly-segments).
'truth' is the ground truth for synthetic data (empty for real hardware).
"""

import time

import numpy as np


# --------------------------------------------------------------------------- #
# Synthetic generator                                                         #
# --------------------------------------------------------------------------- #
def _synth_eeg(t: np.ndarray, fs: float, rng) -> tuple[np.ndarray, list]:
    """Resting EEG: alpha-dominant rhythm + noise, with a seizure-like burst."""
    sig = (
        20 * np.sin(2 * np.pi * 10 * t)   # alpha (10 Hz), dominant
        + 10 * np.sin(2 * np.pi * 6 * t)  # theta
        + 5 * np.sin(2 * np.pi * 20 * t)  # beta
    )
    sig += rng.normal(0, 5, t.size)       # background noise
    sig += 3 * np.sin(2 * np.pi * 50 * t) # 50 Hz mains hum (filters will remove it)

    # Inject a "seizure" burst: high-amplitude spiky high-frequency activity.
    truth = []
    start, end = int(0.55 * t.size), int(0.70 * t.size)
    burst = 80 * np.sin(2 * np.pi * 25 * t[start:end])
    burst += rng.normal(0, 20, end - start)
    sig[start:end] += burst
    truth.append({"start_s": round(start / fs, 2), "end_s": round(end / fs, 2), "kind": "high"})
    return sig, truth


def _synth_emg(t: np.ndarray, fs: float, rng) -> tuple[np.ndarray, list]:
    """EMG: quiet baseline with muscle-contraction bursts, plus one abnormal spasm."""
    sig = rng.normal(0, 2, t.size)        # baseline noise (relaxed muscle)

    # A couple of normal contractions (moderate band-limited bursts).
    for c0, c1, amp in [(0.15, 0.25, 25), (0.40, 0.48, 30)]:
        a, b = int(c0 * t.size), int(c1 * t.size)
        sig[a:b] += rng.normal(0, amp, b - a)

    # Inject an abnormal sustained high-amplitude spasm.
    truth = []
    start, end = int(0.72 * t.size), int(0.90 * t.size)
    sig[start:end] += rng.normal(0, 70, end - start)
    truth.append({"start_s": round(start / fs, 2), "end_s": round(end / fs, 2), "kind": "high"})
    return sig, truth


class SyntheticSource:
    """Generates a fixed-length signal with injected, known anomalies."""

    def __init__(self, signal_type: str, fs: float, seed: int = 42):
        self.signal_type = signal_type.lower()
        self.fs = fs
        self.rng = np.random.default_rng(seed)

    def read(self, duration_s: float):
        t = np.arange(int(duration_s * self.fs)) / self.fs
        if self.signal_type == "eeg":
            sig, truth = _synth_eeg(t, self.fs, self.rng)
        elif self.signal_type == "emg":
            sig, truth = _synth_emg(t, self.fs, self.rng)
        else:
            raise ValueError(f"No synthetic generator for '{self.signal_type}'")
        return sig.astype(np.float64), self.fs, truth


# --------------------------------------------------------------------------- #
# Hardware source (stub) - fill in for your board on the Raspberry Pi         #
# --------------------------------------------------------------------------- #
class HardwareSource:
    """
    Read real EEG/EMG from an analog front-end on the Pi.

    The Pi has NO analog inputs, so you need a biosignal ADC between the
    electrodes and the Pi. Common choices:
      - ADS1115 (I2C, 16-bit, ~860 SPS)  -> good cheap start for EMG / learning
                 via: adafruit-circuitpython-ads1x15
      - ADS1299 (SPI, EEG-grade, 8 ch)   -> proper EEG, used by OpenBCI
      - BioAmp EXG Pill (Upside Down Labs) -> analog board feeding an ADC
      - OpenBCI / Muse                    -> easiest via the BrainFlow library

    For a unified, board-agnostic API (incl. a built-in synthetic board), use
    BrainFlow:  pip install brainflow

    Below is the shape to implement for an ADS1115 example.
    """

    def __init__(self, signal_type: str, fs: float, channel: int = 0):
        self.signal_type = signal_type
        self.fs = fs
        self.channel = channel

        # Libraries are imported HERE (not at module top) so this whole project
        # still imports fine on a PC without the Pi hardware libraries installed.
        try:
            import board
            import busio
            import adafruit_ads1x15.ads1115 as ADS
            from adafruit_ads1x15.analog_in import AnalogIn
        except ImportError as e:
            raise RuntimeError(
                "Hardware libraries not found. On the Pi run:\n"
                "  pip install adafruit-blinka adafruit-circuitpython-ads1x15\n"
                "and enable I2C via: sudo raspi-config -> Interface Options -> I2C.\n"
                "For OpenBCI/Muse boards use BrainFlow instead."
            ) from e

        i2c = busio.I2C(board.SCL, board.SDA)
        self.adc = ADS.ADS1115(i2c)
        # Faster data rate so we can actually hit higher sample rates (EMG).
        self.adc.data_rate = 860
        # Read one channel single-ended (electrode -> A{channel}, reference -> GND).
        self.chan = AnalogIn(self.adc, getattr(ADS, f"P{channel}"))

    def read(self, duration_s: float):
        """Block for duration_s, sampling at ~self.fs, return (signal, fs, []).

        Note: the ADS1115 tops out near 860 samples/s, which is fine for EMG up
        to ~400 Hz but marginal for full EEG - for serious EEG use an ADS1299.
        This uses simple software pacing; for jitter-free timing read the ADC's
        data-ready (ALERT/RDY) pin instead.
        """
        n = int(duration_s * self.fs)
        period = 1.0 / self.fs
        samples = np.empty(n, dtype=np.float64)

        next_t = time.perf_counter()
        for i in range(n):
            samples[i] = self.chan.voltage * 1e6  # volts -> microvolts
            next_t += period
            sleep_for = next_t - time.perf_counter()
            if sleep_for > 0:
                time.sleep(sleep_for)

        return samples, self.fs, []   # no ground-truth anomalies for real data


def get_source(source: str, signal_type: str, fs: float, seed: int = 42):
    if source == "synthetic":
        return SyntheticSource(signal_type, fs, seed)
    if source == "hardware":
        return HardwareSource(signal_type, fs)
    raise ValueError(f"Unknown source '{source}'. Use 'synthetic' or 'hardware'.")

"""
The pipeline - wires every stage together and produces a result.

    ACQUIRE -> FILTER -> FEATURES -> DETECT ANOMALIES -> REPORT (+ optional PLOT)
"""

from .config import get_profile, MAINS_HZ
from .acquisition import get_source
from .filters import clean
from .features import band_powers, time_features
from .anomaly import detect


def analyze(signal_type="eeg", duration_s=10.0, source="synthetic",
            seed=42, plot=True, out_path=None, show=False) -> dict:
    profile = get_profile(signal_type)
    fs = profile["fs"]

    # 1) ACQUIRE
    src = get_source(source, signal_type, fs, seed)
    raw, fs, truth = src.read(duration_s)

    # 2) FILTER
    filtered = clean(raw, fs, profile["bandpass"], MAINS_HZ)

    # 3) FEATURES
    bands = band_powers(filtered, fs, profile["bands"])
    tfeat = time_features(filtered)

    # 4) DETECT ANOMALIES
    det = detect(filtered, fs)

    # 5) REPORT
    result = {
        "signal_type": signal_type,
        "fs": fs,
        "duration_s": duration_s,
        "source": source,
        "dominant_band": bands["dominant"],
        "band_power_relative": {k: round(v, 3) for k, v in bands["relative"].items()},
        "time_features": {k: round(v, 3) for k, v in tfeat.items()},
        "anomalies": det["anomalies"],
        "anomaly_count": len(det["anomalies"]),
        "ground_truth": truth,  # known injected anomalies (synthetic only)
        "verdict": _verdict(det["anomalies"], signal_type),
    }

    # 6) PLOT
    if plot:
        from .visualize import plot_results
        plot_results(raw, filtered, fs, bands, det["anomalies"], signal_type,
                     out_path=out_path or "outputs/result.png", show=show)

    return result


def _verdict(anomalies, signal_type) -> str:
    if not anomalies:
        return "No anomalies detected - signal looks normal."
    highs = sum(a["kind"] == "high" for a in anomalies)
    lows = sum(a["kind"] == "low" for a in anomalies)
    parts = []
    if highs:
        burst = "seizure-like burst(s)" if signal_type == "eeg" else "abnormal contraction(s)/spasm(s)"
        parts.append(f"{highs} high-amplitude {burst}")
    if lows:
        parts.append(f"{lows} signal dropout(s)/flatline(s)")
    return "ANOMALY: " + ", ".join(parts) + ". Review the highlighted windows."

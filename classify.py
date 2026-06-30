"""
ML classification - learn to label a window of signal from its features.

Instead of a hand-tuned z-score threshold, we train a model on FEATURES
(band powers + time-domain stats) to classify each 1-second window as
normal (0) or anomalous (1).

Training data comes from the synthetic generator: it knows exactly where it
injected anomalies (the 'truth'), so we get free, perfectly-labeled examples.
Swap in real labeled recordings later and the rest is identical.

    python -m biosignal.classify --signal eeg        # train + evaluate + save
"""

import os

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

from .config import get_profile, MAINS_HZ
from .acquisition import SyntheticSource
from .filters import clean
from .features import band_powers, time_features


def feature_vector(segment, fs, bands) -> list:
    """Turn one window into a flat list of numbers the model can learn from."""
    bp = band_powers(segment, fs, bands)["relative"]
    tf = time_features(segment)
    return list(bp.values()) + [tf["rms"], tf["variance"],
                                tf["zero_crossing_rate"], tf["peak_to_peak"]]


def feature_names(bands) -> list:
    return list(bands.keys()) + ["rms", "variance", "zero_crossing_rate", "peak_to_peak"]


def build_dataset(signal_type, n_recordings=16, duration_s=10.0, window_s=1.0):
    """Generate many labeled recordings -> (X features, y labels)."""
    profile = get_profile(signal_type)
    fs = profile["fs"]
    w = int(window_s * fs)

    X, y = [], []
    for k in range(n_recordings):
        # Different seed per recording = variety; anomalies land in different spots.
        src = SyntheticSource(signal_type, fs, seed=100 + k)
        raw, fs, truth = src.read(duration_s)
        filtered = clean(raw, fs, profile["bandpass"], MAINS_HZ)

        for i in range(len(filtered) // w):
            t0, t1 = i * w / fs, (i + 1) * w / fs
            # Label = 1 if this window overlaps any injected anomaly.
            overlaps = any(not (t1 <= a["start_s"] or t0 >= a["end_s"]) for a in truth)
            X.append(feature_vector(filtered[i * w:(i + 1) * w], fs, profile["bands"]))
            y.append(1 if overlaps else 0)

    return np.array(X), np.array(y), feature_names(profile["bands"])


def train(signal_type="eeg", out_path=None):
    X, y, names = build_dataset(signal_type)
    print(f"Dataset: {len(X)} windows, {int(y.sum())} anomalous / {int((1 - y).sum())} normal, "
          f"{X.shape[1]} features")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=0, stratify=y)

    clf = RandomForestClassifier(n_estimators=200, random_state=0, class_weight="balanced")
    clf.fit(X_tr, y_tr)

    print("\nTest-set performance:")
    print(classification_report(y_te, clf.predict(X_te),
                                target_names=["normal", "anomaly"], zero_division=0))

    # Which features mattered most?
    print("Top features by importance:")
    for name, imp in sorted(zip(names, clf.feature_importances_),
                            key=lambda p: -p[1])[:5]:
        print(f"  {name:20s} {imp:.3f}")

    out_path = out_path or f"models/{signal_type}_clf.joblib"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    joblib.dump({"model": clf, "feature_names": names, "signal_type": signal_type}, out_path)
    print(f"\nSaved model -> {out_path}")
    return clf


def predict_signal(signal_type, signal, fs, model_path=None):
    """Classify each window of a (already-filtered) signal with a saved model."""
    model_path = model_path or f"models/{signal_type}_clf.joblib"
    bundle = joblib.load(model_path)
    clf = bundle["model"]
    profile = get_profile(signal_type)
    w = fs  # 1-second windows
    preds = []
    for i in range(len(signal) // w):
        feats = feature_vector(signal[i * w:(i + 1) * w], fs, profile["bands"])
        preds.append(int(clf.predict([feats])[0]))
    return preds


def main():
    import argparse
    p = argparse.ArgumentParser(description="Train an EEG/EMG window classifier")
    p.add_argument("--signal", choices=["eeg", "emg"], default="eeg")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    train(args.signal, args.out)


if __name__ == "__main__":
    main()

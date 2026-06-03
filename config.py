"""
Configuration for the biosignal pipeline.

EEG (brain) and EMG (muscle) signals live in different frequency ranges and
need different sample rates, so each gets its own "profile".
"""

# Mains electrical hum to notch out: 50 Hz in EU/Asia/Africa, 60 Hz in the Americas.
MAINS_HZ = 50.0

# Standard EEG frequency bands (Hz) and what they relate to.
EEG_BANDS = {
    "delta": (0.5, 4.0),   # deep sleep
    "theta": (4.0, 8.0),   # drowsiness, meditation
    "alpha": (8.0, 13.0),  # relaxed, eyes closed
    "beta":  (13.0, 30.0), # active thinking, focus
    "gamma": (30.0, 45.0), # high-level cognition
}

# Coarse EMG bands (Hz) - muscle activity energy by region.
EMG_BANDS = {
    "low":  (20.0, 80.0),
    "mid":  (80.0, 200.0),
    "high": (200.0, 450.0),
}

PROFILES = {
    "eeg": {
        "fs": 250,                 # 250 Hz is a common EEG sample rate
        "bandpass": (0.5, 45.0),   # keep brain rhythms, drop drift + high noise
        "bands": EEG_BANDS,
        "unit": "uV",
    },
    "emg": {
        "fs": 1000,                # EMG needs faster sampling (energy up to 450 Hz)
        "bandpass": (20.0, 450.0), # standard surface-EMG band
        "bands": EMG_BANDS,
        "unit": "uV",
    },
}


def get_profile(signal_type: str) -> dict:
    key = signal_type.lower()
    if key not in PROFILES:
        raise ValueError(f"Unknown signal type '{signal_type}'. Use one of {list(PROFILES)}.")
    return PROFILES[key]

"""
biosignal - an EEG/EMG capture, filtering, anomaly-detection and reporting pipeline.

Quick use:
    from biosignal.pipeline import analyze
    result = analyze(signal_type="eeg", duration_s=10)

Or from the command line:
    python -m biosignal --signal eeg
"""

from .pipeline import analyze

__all__ = ["analyze"]
__version__ = "0.1.0"

"""
Visualization - draw the raw signal, the cleaned signal with anomalies marked,
and the band-power breakdown. Saves a PNG (works headless over SSH on the Pi)
and optionally opens a window.
"""

import os
import numpy as np
import matplotlib
# Use a non-interactive backend by default so it works without a display (SSH).
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_results(raw, filtered, fs, band_result, anomalies, signal_type,
                 out_path="outputs/result.png", show=False):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    t = np.arange(len(raw)) / fs

    fig, axes = plt.subplots(3, 1, figsize=(11, 8))
    fig.suptitle(f"{signal_type.upper()} signal analysis", fontsize=14, weight="bold")

    # 1) Raw signal.
    axes[0].plot(t, raw, lw=0.6, color="#888")
    axes[0].set_title("Raw signal")
    axes[0].set_ylabel("amplitude")

    # 2) Cleaned signal with anomaly bands highlighted.
    axes[1].plot(t, filtered, lw=0.6, color="#1f77b4")
    for a in anomalies:
        axes[1].axvspan(a["start_s"], a["end_s"], color="red", alpha=0.25)
    axes[1].set_title(f"Filtered signal  -  {len(anomalies)} anomaly window(s) in red")
    axes[1].set_ylabel("amplitude")
    axes[1].set_xlabel("time (s)")

    # 3) Band powers (relative).
    rel = band_result["relative"]
    axes[2].bar(list(rel.keys()), list(rel.values()), color="#2ca02c")
    axes[2].set_title(f"Relative band power  (dominant: {band_result['dominant']})")
    axes[2].set_ylabel("fraction of total")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=110)
    print(f"Saved plot -> {out_path}")
    if show:
        matplotlib.use("TkAgg")
        plt.show()
    plt.close(fig)

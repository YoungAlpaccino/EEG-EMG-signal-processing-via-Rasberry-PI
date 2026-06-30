"""
Command-line entry point.

    python -m biosignal --signal eeg                       # batch analysis + plot
    python -m biosignal --signal emg --duration 8 --show
    python -m biosignal --signal eeg --source hardware     # on the Pi with an ADC
    python -m biosignal --mode stream --signal eeg         # live window-by-window
    python -m biosignal --mode stream --mqtt-broker 192.168.1.10   # report via MQTT
"""

import argparse
import json

from .pipeline import analyze
from .streaming import run_stream


def main():
    p = argparse.ArgumentParser(description="EEG/EMG signal analysis pipeline")
    p.add_argument("--mode", choices=["batch", "stream"], default="batch",
                   help="batch = one recording + plot; stream = live windows")
    p.add_argument("--signal", choices=["eeg", "emg"], default="eeg",
                   help="signal type to analyze")
    p.add_argument("--duration", type=float, default=10.0,
                   help="seconds of signal to capture/generate")
    p.add_argument("--source", choices=["synthetic", "hardware"], default="synthetic",
                   help="synthetic (no hardware) or hardware (real ADC on the Pi)")
    p.add_argument("--seed", type=int, default=42, help="synthetic random seed")
    p.add_argument("--no-plot", action="store_true", help="skip generating the plot")
    p.add_argument("--show", action="store_true", help="open the plot window (needs a display)")
    p.add_argument("--out", default="outputs/result.png", help="where to save the plot")
    # Streaming-only options:
    p.add_argument("--realtime", action="store_true",
                   help="(stream) pace at wall-clock speed instead of as fast as possible")
    p.add_argument("--mqtt-broker", default=None,
                   help="(stream) MQTT broker host to publish anomalies to")
    p.add_argument("--device-id", default="pi-01", help="(stream) this device's id")
    args = p.parse_args()

    if args.mode == "stream":
        run_stream(
            signal_type=args.signal,
            duration_s=args.duration,
            source=args.source,
            realtime=args.realtime,
            broker=args.mqtt_broker,
            device_id=args.device_id,
            seed=args.seed,
        )
        return

    result = analyze(
        signal_type=args.signal,
        duration_s=args.duration,
        source=args.source,
        seed=args.seed,
        plot=not args.no_plot,
        out_path=args.out,
        show=args.show,
    )

    # Print a human summary + the structured result.
    print("\n" + "=" * 60)
    print(f"  {result['signal_type'].upper()} analysis  ({result['duration_s']}s @ {result['fs']} Hz, {result['source']})")
    print("=" * 60)
    print(f"  Dominant band : {result['dominant_band']}")
    print(f"  Anomalies     : {result['anomaly_count']}")
    for a in result["anomalies"]:
        print(f"    - {a['start_s']:.2f}s -> {a['end_s']:.2f}s  ({a['kind']}, z={a['z']})")
    print(f"\n  VERDICT: {result['verdict']}")
    print("=" * 60)
    print("\nFull result (JSON):")
    # rms_per_window arrays are omitted from the report; this is already clean.
    print(json.dumps({k: v for k, v in result.items() if k != "ground_truth"}, indent=2))


if __name__ == "__main__":
    main()

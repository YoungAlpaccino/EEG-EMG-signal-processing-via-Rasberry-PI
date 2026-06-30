# biosignal — EEG/EMG capture, analysis & anomaly detection

Capture biosignals from the human body/brain, clean them, find anomalies, and
report a result. Built to run **on your PC today** (synthetic signals) and on a
**Raspberry Pi with a real biosignal front-end** later — same code, swap the source.

```
ACQUIRE ──► FILTER ──► FEATURES ──► DETECT ANOMALIES ──► REPORT + PLOT
 EEG/EMG     band-pass   band power     robust z-score      verdict + PNG
 (sensor /   + notch     RMS, ZCR       on windowed RMS
  synthetic) (mains hum)
```

## What EEG and EMG are

- **EEG** (electroencephalography) — tiny electrical voltages from **brain** activity,
  measured on the scalp. Lives at **0.5–45 Hz**, split into bands (delta, theta,
  alpha, beta, gamma). Microvolt-scale → needs a sensitive amplifier.
- **EMG** (electromyography) — electrical activity of **muscles**, measured on the
  skin over a muscle. Faster (**20–450 Hz**), larger amplitude than EEG.

Both are weak analog voltages, so they need an amplifier + ADC before the Pi can
read them (the Pi has no analog inputs).

## The pipeline stages (one file each)

| File | Stage | What it does |
|------|-------|--------------|
| [acquisition.py](acquisition.py) | Acquire | Synthetic generator (with known anomalies) **or** real hardware |
| [filters.py](filters.py) | Filter | Band-pass + 50/60 Hz notch (zero-phase) |
| [features.py](features.py) | Features | Band powers (Welch PSD), RMS, zero-crossing rate |
| [anomaly.py](anomaly.py) | Detect | Windowed robust z-score (median + MAD) flags outlier windows |
| [visualize.py](visualize.py) | Plot | Raw + cleaned (anomalies marked) + band-power chart → PNG |
| [pipeline.py](pipeline.py) | Orchestrate | Runs all stages, builds the report + verdict |
| [config.py](config.py) | Config | Per-signal sample rate, bands, filter ranges |

## Run it now (no hardware needed)

```bash
pip install -r requirements.txt      # numpy, scipy, matplotlib

python -m biosignal --signal eeg                 # analyze synthetic EEG
python -m biosignal --signal emg --duration 8    # synthetic EMG
python -m biosignal --signal eeg --show          # also open the plot window
```

You get a printed verdict + JSON, and `outputs/result.png`. The synthetic data
has a **known anomaly injected** (a seizure-like EEG burst / an EMG spasm), so
you can confirm the detector actually finds it (compare `anomalies` vs
`ground_truth`).

## Going to real hardware (on the Pi)

The Pi can't read analog voltages directly. Put a biosignal ADC in between:

| Front-end | Bus | Good for | Library |
|-----------|-----|----------|---------|
| **ADS1115** | I2C | EMG / learning (cheap) | `adafruit-circuitpython-ads1x15` |
| **ADS1299** | SPI | EEG-grade, 8 channels | custom / OpenBCI |
| **BioAmp EXG Pill** | analog→ADC | EEG/EMG/ECG hobby | feeds an ADC |
| **OpenBCI / Muse** | — | turnkey EEG | `brainflow` |

Then implement `HardwareSource.read()` in [acquisition.py](acquisition.py) (an
ADS1115 skeleton is in the comments), and run:

```bash
python -m biosignal --signal emg --source hardware
```

> ⚠️ **Safety:** never connect a person directly to mains-powered equipment.
> Use a **battery-powered Pi** or a properly **isolated** biosignal front-end.
> This project is for learning/experimentation, **not** medical diagnosis.

## Tuning knobs

- Anomaly sensitivity: `z_thresh` in [anomaly.py](anomaly.py) (lower = more sensitive).
- Window size: `window_s` (shorter = finer time resolution, noisier).
- Bands / sample rate / filter range: per signal in [config.py](config.py).

## Modes & extras (all implemented)

### Live streaming — process windows as they arrive
Instead of one fixed batch, [streaming.py](streaming.py) runs an **online**
detector: it keeps a rolling baseline of recent normal windows and z-scores each
new window against it (with a MAD floor so an ultra-quiet baseline doesn't trigger
false positives). This is the exact processor you'd feed real ADC samples.

```bash
python -m biosignal --mode stream --signal eeg --duration 12
python -m biosignal --mode stream --signal emg --realtime   # pace at wall-clock speed
```

### Fleet reporting over MQTT
[reporting.py](reporting.py) publishes each anomaly to `biosignal/<device>/anomaly`
so a central dashboard / sibling Pis can subscribe. No broker? It **falls back to
console** automatically (so it never crashes for lack of MQTT).

```bash
python -m biosignal --mode stream --signal eeg --mqtt-broker 192.168.1.10 --device-id pi-07
```

### ML classification
[classify.py](classify.py) trains a RandomForest on the features (band powers +
time stats) to label each window normal/anomaly. Training data is auto-generated
from the synthetic source's known ground truth; swap in real labeled recordings
later and the rest is identical. Saves to `models/<signal>_clf.joblib`.

```bash
python -m biosignal.classify --signal eeg
python -m biosignal.classify --signal emg
```

## Further ideas

- Multi-channel (real EEG montages have 8–64 electrodes).
- A live web dashboard (Flask + the MQTT stream).
- Better physiology in the synthetic generator (eyes-open alpha suppression, etc.).

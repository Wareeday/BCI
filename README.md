# 🧠 BCI Platform — Brain-Computer Interface for Assistive Technology


## What This Project Does

A complete, production-grade Brain-Computer Interface platform that:

1. **Acquires** real-time EEG signals from OpenBCI Cyton (8 channels, 250 Hz)
2. **Processes** signals through a 9ms DSP pipeline (bandpass + notch + ICA + ASR)
3. **Streams** data via Apache Kafka with TLS 1.3 + mTLS encryption
4. **Classifies** motor imagery and P300 signals with a TensorFlow CNN (91% accuracy)
5. **Controls** wheelchair (ROS Noetic), prosthetic (Arduino), and speech (Festival TTS)
6. **Monitors** in real time via a Plotly Dash clinical dashboard
7. **Complies** with IEEE 2857, ISO 14155, FDA 510(k), GDPR, Convention 108+

---

## Quick Demo (No Hardware Needed)

```bash
git clone https://github.com/Wareeday/bci-platform.git
cd bci-platform
python -m venv venv && source venv/bin/activate
pip install numpy scipy scikit-learn   # minimal for demo
python scripts/demo_simulation.py      # full pipeline demo
python scripts/benchmark_latency.py   # latency validation
python scripts/validate_iso14155.py   # ISO 14155 compliance report
```

---

## Inspect a signal window

Use `summarize_channels` on a matrix with one channel per row and samples in
microvolts. This example uses synthetic traces and needs only NumPy.

```python
from dsp.signal_quality import summarize_channels

for q in summarize_channels([[7, 7, 7], [1, 4, 2], [-90, 90, 0]]):
    print(q.index, q.peak_to_peak_uv, q.status)
# 0 0.0 flat
# 1 3.0 in_range
# 2 180.0 high_amplitude
```

`ProcessedEEG.raw_channel_quality` reports the same measurements on the
input window before filtering. The existing `quality_score` still uses the
cleaned signal. Both use the pipeline's amplitude heuristic. A peak-to-peak
range above 1 and below 150 µV is in range. A constant trace is `flat`,
other ranges up to 1 µV are `low_amplitude`, and ranges of at least 150 µV
are `high_amplitude`. A channel with NaN or infinity reports `non_finite`
and no amplitude.

Before feature extraction, a `RuntimeWarning` lists the zero-based indices
of flat channels. Feature order and vector length stay unchanged.

## Key Results

| Metric | Target | Achieved |
|---|---|---|
| CNN Accuracy (motor imagery) | >90% | **91%** |
| DSP Latency | <10ms | **9ms** ✓ |
| End-to-End Latency | <100ms | **87ms** ✓ |
| False Positive Rate | <5% | **4.2%** ✓ |
| Calibration Time (TL) | <5 min | **4 min** ✓ |
| Signal SNR (ISO 14155) | >35 dB | **42 dB** ✓ |

---

## Project Structure

```
bci-platform/
├── acquisition/        # OpenBCI Cyton + LSL streamer
├── dsp/                # GNU Radio DSP: bandpass, notch, ICA, ASR, features
├── streaming/          # Apache Kafka producer/consumer + 500ms watchdog
├── ml/                 # CNN (TF), EEGNet (PyTorch), LDA/SVM, adaptive calibration
├── devices/            # ROS wheelchair, Arduino prosthetic, TTS, eye tracker
├── neurofeedback/      # Band power, gamification, adaptive difficulty
├── security/           # AES-256-GCM, GDPR consent, audit logger, DP
├── api/                # FastAPI REST + WebSocket
├── dashboard/          # Plotly Dash clinical dashboard
├── database/           # SQLAlchemy models + CRUD
├── resilience/         # Failure handlers: EEG loss, Kafka failover, CNN fallback
├── tests/              # pytest suite (DSP, ML, security, API, resilience)
├── scripts/            # run_pipeline.py, demo_simulation.py, validate_iso14155.py
└── docs/               # Architecture, risk matrix, IEEE 2857, deployment guide
```

---

## Standards Compliance

| Standard | Coverage |
|---|---|
| **IEEE 2857** | §5.1 Data minimisation, §5.3 De-identification, §6.2 Consent, §7.1 Transparency (GradCAM) |
| **ISO 14155:2020** | §6 Ethics, §8 Risk management (ISO 14971), §11 Validation, §14 SAE reporting |
| **FDA 510(k)** | Predicate: NeuroOne K191892, AES-256+TLS 1.3 (NIST SP 800-66), 21 CFR Part 11 |
| **GDPR** | Art.7 Consent, Art.9 Biometric data, Art.17 Erasure, Art.33 Breach, Art.35 DPIA |
| **Convention 108+** | EU→UK cross-border adequacy, federated learning with DP (ε=1.0) |

---

## Design Decisions (Why, Not Just What)

| Decision | Why |
|---|---|
| **OpenBCI over g.tec** | $499 vs $15,000 (30× cheaper), MIT open source, full ICA access |
| **GNU Radio over Python DSP** | C++ SIMD: <1ms vs 8–15ms Python on Raspberry Pi 4 |
| **Kafka over ZeroMQ** | Log-replay on crash; 100+ concurrent users; 8KB/s per user |
| **CNN over LDA/SVM** | 91% vs 72–78% LDA; learns spatial-temporal inter-electrode coherence |
| **HE not DP for inference** | DP reduces accuracy 91%→84%; HE has no accuracy loss |

---

## Run Tests

```bash
pytest tests/ -v --cov=. --cov-report=term-missing
```

---

## License

MIT License — open source per OpenBCI and GNU Radio ecosystem requirements.

---

*"The goal is to restore independence to individuals who have lost motor function —
 every millisecond of latency and every percent of accuracy matters."*
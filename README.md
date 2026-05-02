# 🚦 SADAK — सड़क
### Smart Analysis of Driver Behaviour at Key Intersections

> **AI-powered intersection safety system for Indian Smart Cities**  
> Built on the DLR Urban Traffic Dataset · RNN · LSTM · Transformer  
> Proof of Concept for MoRTH Vision Zero & Smart Cities Mission

---

[![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red?style=flat-square&logo=pytorch)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-orange?style=flat-square&logo=streamlit)](https://streamlit.io)
[![License](https://img.shields.io/badge/Code-MIT-green?style=flat-square)](LICENSE)
[![Dataset](https://img.shields.io/badge/Dataset-CC%20BY--NC--SA%204.0-lightgrey?style=flat-square)](https://doi.org/10.5281/zenodo.11396372)

---

## 📌 What is SADAK?

SADAK classifies driver behaviour at urban intersections as **safe**, **moderate**, or **aggressive** in real time — using trajectory, weather, air quality, and traffic signal data simultaneously.

India recorded **4,61,312 road accidents and 1,68,491 deaths in 2022** (MoRTH Annual Report 2022). Over-speeding caused 70.2% of fatal accidents. SADAK is a proof of concept for AI-powered intersection monitoring deployable across India's 100 Smart Cities using existing CCTV infrastructure.

---

## 🏆 Results

| Model | Accuracy | F1 Score | Safe→Aggressive Errors |
|---|---|---|---|
| **LSTM** ← Best | **99.47%** | **99.47%** | **0** |
| RNN | 99.35% | 99.35% | 0 |
| Transformer | 99.00% | 99.00% | 6 |

*Evaluated on 138,315 held-out test sequences. 80:20 chronological split.*

---

## 📁 Project Structure

```
sadak/
├── loader.py               # Load & merge all 4 DLR-UT datasets
├── feature_engineering.py  # Behaviour labelling & vehicle-level sampling
├── trainer.py              # RNN, LSTM, Transformer training pipeline
├── dashboard.py            # Streamlit dashboard (optional)
├── sadak_india.html        # Standalone web dashboard (no server needed)
├── requirements.txt        # Python dependencies
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/sadak.git
cd sadak
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
```bash
# Download DLR-UT v1.0.0 from Zenodo
# https://doi.org/10.5281/zenodo.11396372
# Extract and set the path in loader.py
```

### 4. Update the dataset path
Open `loader.py` and set `BASE_PATH` on line 36:
```python
BASE_PATH = "/your/path/to/DLR-UT_v1-0-0"
```

### 5. Test the data loader
```bash
python loader.py
```
Expected output: `16,324,056 rows · 39 columns · 0 NaNs`

### 6. Train all three models (~1 hour on GPU)
```bash
python trainer.py
```

### 7. Open the web dashboard
```bash
# Option A — Standalone HTML (no server needed)
open sadak_india.html   # macOS
xdg-open sadak_india.html  # Linux

# Option B — Streamlit (requires trained models)
python3 -m streamlit run dashboard.py
```

---

## 📊 Dataset

**DLR Urban Traffic Dataset (DLR-UT v1.0.0)**  
Location: AIM Research Intersection, Braunschweig, Germany  
Coverage: 24 September 2023 — Full 24-hour period  
License: CC BY-NC-SA 4.0  
Download: https://doi.org/10.5281/zenodo.11396372

| Dataset | Sampling Rate | Rows Loaded |
|---|---|---|
| trajectories | 20 Hz | 16,324,056 |
| weather | 10–60s | 8,640 |
| air_quality | 60s | 1,440 |
| traffic_lights | 1 Hz | 2,585,610 |

All four datasets are merged using `pd.merge_asof()` with nearest-timestamp tolerances. No data is removed. Final result: **39 columns · 0 missing values**.

---

## ⚙️ Features (13 total)

| Feature | Source | Description |
|---|---|---|
| velocity_magnitude | Trajectories | Vehicle speed (m/s) |
| acceleration_magnitude | Trajectories | Acceleration magnitude (m/s²) |
| yaw_change | Trajectories (derived) | Absolute heading change per step (°) |
| sin_hour, cos_hour | Trajectories (derived) | Cyclic time-of-day encoding |
| air_temperature | Weather | Ambient temperature (°C) |
| wind_speed | Weather | Wind speed (m/s) |
| rain_intensity | Weather | Rainfall (mm/h) |
| relative_humidity | Weather | Humidity (%) |
| visibility | Weather | Horizontal visibility (m) |
| no2_gas_concentration | Air Quality | NO₂ level (µg/m³) |
| co_gas_concentration | Air Quality | CO level (µg/m³) |
| signal_phase_code | Traffic Lights | Encoded signal state (0–3) |

---

## 🔬 Methodology

1. **Load & Merge** — All 96 files per modality loaded; four datasets merged via `merge_asof`
2. **Behaviour Labelling** — Rule-based thresholds (Bellem et al. 2016 + MV Act §112)
3. **Vehicle-Level Stratified Sampling** — 500 vehicles per class, all rows retained
4. **Scaling** — StandardScaler fitted on training rows only (no data leakage)
5. **Sequence Building** — 30-timestep sliding windows per vehicle, no cross-vehicle bleed
6. **80:20 Split** — Chronological split preserving temporal order

### Behaviour Thresholds

| Class | Condition | Source |
|---|---|---|
| 🔴 Aggressive | accel > 2.0 m/s² OR speed > 14 m/s (50 km/h) OR yaw > 15°/step | Bellem et al. (2016); MV Act §112 |
| 🟢 Safe | accel < 0.5 m/s² AND speed < 8 m/s AND yaw < 5°/step | Conservative urban threshold |
| 🟡 Moderate | Everything else | Default class |

---

## 🧠 Model Architectures

### RNN — Short-Term Classifier
- 2-layer Vanilla RNN · Hidden: 64 · Dropout: 0.2
- FC head: 64 → 32 → 3 (CrossEntropyLoss)
- Best for: Real-time edge deployment at Indian intersections

### LSTM — Medium-Term Classifier (Best)
- 2-layer LSTM · Hidden: 64 · Dropout: 0.2
- FC head: 64 → 32 → 3 (CrossEntropyLoss)
- Best for: Sustained aggressive behaviour detection; ICCC integration

### Transformer — Global Attention Classifier
- 2 encoder layers · 4 attention heads · d_model: 64
- Learnable positional encoding · FC head: 64 → 32 → 3
- Best for: Multi-intersection city-wide fusion (SADAK 2.0 vision)

### Training Configuration
```
Loss:       CrossEntropyLoss
Optimiser:  Adam (lr=1e-3, weight_decay=1e-5)
Scheduler:  ReduceLROnPlateau (patience=5, factor=0.5)
Clipping:   Max norm = 1.0
Early stop: Patience = 7
Batch:      256
Max epochs: 50
Device:     CUDA (GPU)
```

---

## 🇮🇳 India Use Cases

| Use Case | Integration | Impact |
|---|---|---|
| Traffic Police & Challans | VAHAN · e-Challan · MV Act §183 | Automated over-speeding detection |
| Two-Wheeler Safety | VAHAN · SMS alerts | Targets 44.5% of road deaths |
| Air Quality (GRAP) | CPCB · GRAP framework | NO₂/PM2.5 spike correlation |
| Emergency Corridors | NERS 112 · Ambulance services | Signal pre-clearing for response time |
| Smart Cities ICCC | Smart Cities Mission · 70+ ICCCs | Real-time city dashboard integration |
| Insurance & FASTag | IRDAI · FASTag · OBD-II | Telematics-based premium adjustment |

---

## 📚 References

1. Ministry of Road Transport & Highways (MoRTH), GoI. (2022). *Road Accidents in India 2022*. Transport Research Wing. [morth.nic.in](https://morth.nic.in)
2. MoHUA, GoI. (2023). *Smart Cities Mission Annual Report 2022–23*. [smartcities.gov.in](https://smartcities.gov.in)
3. Government of India. (2019). *Motor Vehicles (Amendment) Act, 2019*. §112 Speed limits; §183 Excessive speed.
4. CPCB, GoI. (2023). *National Ambient Air Quality Standards (NAAQS)*. [cpcb.nic.in](https://cpcb.nic.in)
5. Bellem, H. et al. (2016). Objective metrics of comfort in automotive vehicles. *Transportation Research Part F*, 41, 182–196. DOI: [10.1016/j.trf.2016.07.002](https://doi.org/10.1016/j.trf.2016.07.002)
6. DLR Institute of Transportation Systems. (2024). *DLR Urban Traffic Dataset v1.0.0*. Zenodo. DOI: [10.5281/zenodo.11396372](https://doi.org/10.5281/zenodo.11396372)
7. ITF. (2023). *Road Safety Annual Report 2023*. OECD Publishing. [itf-oecd.org](https://www.itf-oecd.org)
8. Hochreiter, S. & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
9. Vaswani, A. et al. (2017). Attention Is All You Need. *NeurIPS*, 30.
10. World Bank. (2019). *The High Toll of Traffic Injuries: Unacceptable and Preventable*.

---

## ⚠️ Limitations

- Dataset covers one German intersection (15-min batches, 24 hours). Behaviour thresholds adapted for India but not validated on Indian road data.
- Labels are rule-based — no ground truth annotation. Future work: validate against expert-annotated Indian dashcam datasets.
- Sliding window overlap inflates absolute accuracy metrics. Relative model differences are meaningful.
- Scaling to city-wide deployment requires integration with existing ICCC infrastructure and additional sensor calibration.

---

## 📄 License

- **Code**: MIT License — see [LICENSE](LICENSE)
- **Dataset**: CC BY-NC-SA 4.0 — see [DLR Zenodo page](https://doi.org/10.5281/zenodo.11396372)
- **For academic and research use only**

---

## 🙏 Acknowledgements

Dataset provided by the DLR Institute of Transportation Systems, Braunschweig, Germany.  
Developed as part of coursework on time-series deep learning with the DLR Urban Traffic Dataset.

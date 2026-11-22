# Day-Ahead Load Forecasting for Ecuador's National Interconnected System

**Lightweight Models Against Statistical and Deep Learning Baselines, with Validation on Real Telemetry**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.6-2E8B57)](https://lightgbm.readthedocs.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.4-1F6FB2)](https://xgboost.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Author:** Jefferson Gramal · Yachay Tech University

---

## Project Overview

Ecuador's National Interconnected System (SNI) depends on hydropower. When reservoirs run low, as in the 2024 supply deficit, the national operator **CENACE** must schedule load shedding and commit thermal units one day in advance. Every decision starts from one input: the hourly demand forecast for the next day.

This project benchmarks **five day-ahead forecasters** under one chronological protocol. **Every day at 23:00**, each model forecasts the **24 hourly demands of the next day** (lead times 1 to 24 h) using only the demand observed up to that moment.

| Role | Model | Day-ahead strategy |
|---|---|---|
| Baseline 0 (statistical) | SARIMAX | 24-step Kalman projection from the 23:00 origin |
| Baseline 1 (tree ensemble) | XGBoost | 24 models, one per hour of the next day |
| Baseline 2 (deep learning) | LSTM | One network with 24 outputs |
| **Proposed 1** | **LightGBM** | 24 models, one per hour of the next day |
| **Proposed 2** | **GRU** | One network with 24 outputs |

All five models receive the same context: apparent temperature of three cities, cyclical time encodings and calendar variables. The learning models also receive the 72 hours of demand known at the forecast origin. SARIMAX models that demand history through its autoregressive and seasonal terms, and takes the context variables as exogenous regressors.

The models are evaluated with **MAE, RMSE, MAPE and model size on disk**, plus the **MAE in the evening peak band (18:00 to 21:00)**, the hours that drive load-shedding planning. The GRU is explained with **Expected Gradients** (the Shapley-value method behind SHAP's `GradientExplainer`), implemented directly with `tf.GradientTape` for 3-D recurrent inputs (72 time steps × 11 features, 24 outputs).

> [!IMPORTANT]
> **Data scope.** Public hourly SNI telemetry for 2020 to 2025 was not available. The training and benchmark target is a **semi-synthetic series**: official CENACE monthly energy disaggregated with representative daily load profiles, calendar factors and AR(1) variability. The monthly energy matches CENACE exactly, but the intra-day shape is modelled. To check how the trained models transfer to real conditions, the GRU and LightGBM are also evaluated **out of sample on real hourly CENACE telemetry (November 2026)**, with no retraining.

---

## Methodology

**1. Data preparation and feature engineering**

- Hourly reconstruction of SNI demand from CENACE monthly energy (Dec 2020 to Dec 2025). Every month matches the official total.
- Hourly **apparent temperature** for the three main load centres: **Guayaquil** (coast), **Quito** and **Cuenca** (highlands), from the Open-Meteo archive.
- Demand lags `lag_1h` to `lag_95h`, sine/cosine encodings of hour and day of week, and a day-type variable (working day, weekend, national holiday) built from the Ecuadorian holiday calendar, honouring the holiday-transfer law.
- A separate real-data dataset from CENACE telemetry (4 to 21 November 2026). The daily files are corrected for a one-day date offset, and only the exact on-the-hour records are kept, with no averaging. The real dataset uses the same weather source, features and column structure as the training dataset. Rows without a complete lag history are dropped.

**2. Training, benchmark and climate ablation**

- Chronological split: first 80 % for training (the last 10 % of it held out for early-stopping validation), last 20 % for testing. Min-Max scaling is fitted on training data only.
- For lead time *h*, the tree models use the **82 inputs** known at the 23:00 origin: 72 demand lags (`lag_h` to `lag_(h+71)`), 3 temperatures, 4 cyclical encodings and 3 calendar variables. The recurrent networks read a 72-hour window with 11 features per step and return the 24 hours of the next day.
- Each trained model is serialized (`.pkl` for SARIMAX and LightGBM, `.json` for XGBoost, `.keras` for LSTM and GRU). Its total size on disk is reported as a storage-efficiency metric.
- **Climate ablation (Coast vs. Highlands)** on the GRU, with three weather configurations: Guayaquil only, Quito and Cuenca only, and all three cities. Architecture, seed, split and training schedule are identical across configurations.

**3. Explainability and out-of-sample validation**

- Expected Gradients on the GRU (1,000 test hours, 500 background windows, 200 samples per hour). The attributions are mapped to the 82 named inputs and aggregated into four groups: past demand, calendar, cyclical time and regional temperature.
- Direct inference with the saved GRU and LightGBM weights on the real-data dataset, using the same scalers and day-ahead protocol as the benchmark. Both models are scored on the same forecast days: the complete days whose 72-hour GRU input window lies inside the real data.

---

## Results

**Test set:** 8,895 hours (26 Dec 2024 to 31 Dec 2025, 371 days), single seed (42).

| Model | Role | MAE (MW) | RMSE (MW) | MAPE (%) | Peak 18:00–21:00 MAE (MW) | Size on disk |
|---|---|---:|---:|---:|---:|---:|
| SARIMAX | Baseline 0 | 184.30 | 242.02 | 5.10 | 190.38 | 21.73 MB |
| XGBoost | Baseline 1 | 104.45 | 135.87 | 2.74 | 134.39 | 62.15 MB |
| LSTM | Baseline 2 | **80.40** | **106.12** | **2.11** | 134.49 | 418.6 KB |
| LightGBM | Proposed 1 | 95.11 | 122.01 | 2.51 | **118.24** | 7.02 MB |
| GRU | Proposed 2 | 82.19 | 107.78 | 2.15 | 131.22 | **328.6 KB** |

> Source: `data/comparacion_modelos.csv` and the evening-peak table of `02_model_training_and_evaluation.ipynb`. Sizes are the total size of the serialized files of each model (1 MB = 1024 KB); the scalers are not counted.

**Key findings**

- **Whole day:** LSTM and GRU reach the lowest error (MAPE 2.11 % and 2.15 %). The GRU is only 1.8 MW behind in MAE, has 24 % fewer parameters and the smallest file of the benchmark (328.6 KB, 21 % smaller than the LSTM).
- **Against SARIMAX:** with the same weather and calendar regressors, the four learning models cut the SARIMAX MAE by 43 % to 56 % (GRU: 184.3 → 82.2 MW).
- **Evening peak:** LightGBM has the lowest MAE in the 18:00 to 21:00 band (118.2 MW). Its per-hour models keep the sharp ramp to 19:00, where the LSTM and GRU error jumps to about 210 MW.
- **LightGBM vs. XGBoost:** same per-hour strategy, 9 % lower MAE and 8.9× smaller on disk (7.02 MB vs. 62.15 MB).
- **GRU drivers (Expected Gradients):** past demand 52.1 %, calendar 31.5 %, cyclical time 14.4 %, regional temperature 1.9 %. The top inputs are `day_type` (160.1 MW), `is_weekend` (88.3 MW), `cos_dow` (85.0 MW) and the last six hours of demand before the 23:00 origin.

**Climate ablation (GRU)** — `data/ablation_climate_gru.csv`

| Configuration | Weather inputs | MAE (MW) | RMSE (MW) | MAPE (%) |
|---|---|---:|---:|---:|
| Coast | Guayaquil | 83.10 | 109.39 | 2.18 |
| Highlands | Quito, Cuenca | **78.09** | **103.14** | **2.06** |
| All 3 cities | Guayaquil, Quito, Cuenca | 82.19 | 107.78 | 2.15 |

**Out-of-sample validation on real data (CENACE, November 2026)** — `data/oos_predictions.csv`

| Model | MAE (MW) | MAPE (%) |
|---|---:|---:|
| GRU | **262.42** | **6.24** |
| LightGBM | 562.03 | 12.75 |

The telemetry covers 18 days (4 to 21 November 2026, 432 h). After the 95 h lag warm-up and the 72 h GRU window, both models are scored on the same **12 forecast days (10 to 21 November, 288 h)**, without retraining.

- The **Highlands-only** GRU is the best configuration of the ablation (MAE 78.1 MW). Temperature was not used to build the semi-synthetic target, so this gap (about 5 MW, one seed) should not be read as a physical effect.
- On real data the **GRU transfers much better** than LightGBM. LightGBM follows the daily shape but stays below the real curve (mean bias about −552 MW): real demand reaches 5,468 MW, above the 5,202 MW maximum of the reconstructed series, and regression trees cannot predict beyond the values learned in their leaves. The largest GRU daily error is on the decreed holiday of 20 November.

<p align="center">
  <img src="reports/figures/oos_validation_real_data.png" width="90%" alt="Out-of-sample validation on real CENACE telemetry">
</p>

**Takeaway.** The **GRU** is the recommended model for daily planning and reserve sizing: near-LSTM accuracy, the smallest file and the best transfer to real data. **LightGBM** is the best option for the 18:00 to 21:00 peak band, but only after retraining on recent real telemetry.

<p align="center">
  <img src="reports/figures/error_by_lead_time.png" width="90%" alt="MAE by lead time with the evening peak band">
</p>

<p align="center">
  <img src="reports/figures/shap_summary_bar.png" width="70%" alt="GRU top-20 global feature importance (Expected Gradients)">
</p>

---

## Repository Structure

```text
├── 01_data_ingestion_and_preprocessing.ipynb    # Data preparation and feature engineering
├── 02_model_training_and_evaluation.ipynb       # Training, size on disk, benchmark, climate ablation (GRU)
├── 03_evaluation_and_explainability_shap.ipynb  # Expected Gradients (GRU), out-of-sample validation (GRU, LightGBM)
├── datos_demanda/     # CENACE monthly energy and reconstructed hourly series
├── data/              # Weather cache, dataset, forecasts, metrics, ablation, out-of-sample data
├── models/            # Trained models and scalers
├── reports/figures/   # Figures
└── requirements.txt
```

---

## Quickstart & Installation

**1. Clone the repository**

```bash
git clone https://github.com/JeffersonG21/Day-Ahead-Load-Forecasting-for-Ecuador-s-.git
cd Day-Ahead-Load-Forecasting-for-Ecuador-s-
```

**2. Create and activate a virtual environment** (Python 3.10 to 3.12 recommended)

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

**3. Install dependencies**

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> [!TIP]
> A GPU speeds up LSTM, GRU and Expected Gradients but is not required. The notebooks also run on **Google Colab**: upload the project folder to `MyDrive/Project_IA/` and the notebooks mount Drive automatically. Outside Colab, they use the current folder as project root.

---

## How to Reproduce the Experiments

Run the notebooks **in order**. Each one reads the outputs of the previous one.

```bash
jupyter lab
```

### Step 1 · `01_data_ingestion_and_preprocessing.ipynb` — Data preparation and feature engineering

- Disaggregates CENACE monthly energy into an hourly series (Dec 2020 to Dec 2025, 44,568 h) and checks every month against the official total.
- Downloads hourly apparent temperature for Guayaquil, Quito and Cuenca from Open-Meteo (cached in `data/`).
- Builds the demand lags, cyclical encodings and calendar variables.
- Processes the real CENACE telemetry into a separate dataset with the same structure as the training dataset. The daily CSVs need the columns `fecha`, `hora` and `demanda_mw` and go in `data/` or `datos_demanda/`.
- **Outputs:** `data/dataset_stlf_ecuador.csv`, `data/real_telemetry_18days_processed.csv`

### Step 2 · `02_model_training_and_evaluation.ipynb` — Training, benchmark and climate ablation

- Trains SARIMAX, XGBoost, LSTM, LightGBM and GRU under the same split, scaling and validation set.
- Saves every model and measures its size on disk.
- Computes MAE, RMSE, MAPE and size on disk, the MAE by lead time and the MAE in the evening peak band.
- Runs the climate ablation on the GRU (Coast, Highlands, all three cities).
- **Outputs:** `data/comparacion_modelos.csv`, `data/predicciones_test.csv`, `data/ablation_climate_gru.csv`, `reports/figures/error_by_lead_time.png`, `models/`

### Step 3 · `03_evaluation_and_explainability_shap.ipynb` — Explainability and out-of-sample validation

- Explains the GRU with Expected Gradients and plots the top 20 inputs by mean |SHAP| (MW).
- Loads `data/real_telemetry_18days_processed.csv`, runs inference with the saved GRU and LightGBM, and reports MAE and MAPE on the out-of-sample forecast days.
- **Outputs:** `reports/figures/shap_summary_bar.png`, `reports/figures/oos_validation_real_data.png`, `data/oos_predictions.csv`

Every run uses seed `42` and enables TensorFlow op determinism. Small numerical differences may still appear across hardware.

---

## Data Availability & Sources

| Source | Content | Access |
|---|---|---|
| **CENACE**, *Informe Anual* 2021 (Table 1.6), 2023, 2024 and 2025 (Table 1.8) | Monthly SNI energy demand, Jan 2020 to Dec 2025 (GWh) | [cenace.gob.ec](https://www.cenace.gob.ec) · transcribed in `datos_demanda/` |
| **CENACE** hourly demand records | Real hourly SNI telemetry, 4 to 21 November 2026 (out-of-sample validation) | [cenace.gob.ec](https://www.cenace.gob.ec) · daily CSVs processed by notebook 01 |
| **Open-Meteo** Historical Weather API | Hourly apparent temperature for Guayaquil, Quito, Cuenca | [open-meteo.com](https://open-meteo.com/) · free, no key required |
| **python-holidays** | Ecuadorian national holidays | [pypi.org/project/holidays](https://pypi.org/project/holidays/) |

**Related work:** the XGBoost and LSTM configurations follow Brito, W., Sánchez, W. (2026). *Comparación de modelos LSTM y XGBoost para la predicción de demanda eléctrica en el sistema ecuatoriano.* Revista Técnica "energía", 22(2), 24 to 31.

To train on **real hourly telemetry**, place a CSV with columns `fecha_hora` and `demanda_mw` in `datos_demanda/` and remove the reconstruction step. The rest of the pipeline runs unchanged.

---

## Citation & License

If you use this code or results, please cite:

```bibtex
@misc{gramal2026dayahead,
  author       = {Gramal, Jefferson},
  title        = {Day-Ahead Load Forecasting for Ecuador's National Interconnected System:
                  Lightweight Models Against Statistical and Deep Learning Baselines,
                  with Validation on Real Telemetry},
  year         = {2026},
  institution  = {Yachay Tech University},
  howpublished = {\url{https://github.com/JeffersonG21/Day-Ahead-Load-Forecasting-for-Ecuador-s-.git}},
  note         = {Final project report}
}
```

This project is released under the **[MIT License](LICENSE)**. Data from CENACE and Open-Meteo remain subject to the terms of their providers.

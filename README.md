# Day-Ahead Load Forecasting for Ecuador's National Interconnected System

**Lightweight Models Against Statistical and Deep Learning Baselines, with Validation on Real Telemetry**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.6-2E8B57)](https://lightgbm.readthedocs.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.4-1F6FB2)](https://xgboost.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Author:** Jefferson Gramal · Yachay Tech University

---

## Overview

Ecuador's National Interconnected System (SNI) depends on hydropower, and when reservoirs run low the operator **CENACE** schedules load shedding and thermal units one day in advance from the hourly demand forecast of the next day.

This project benchmarks **five day-ahead forecasters**. Every day at **23:00**, each model forecasts the **24 hours of the next day** using only the demand known at that moment.

| Family | Model | Strategy |
|---|---|---|
| Statistical | SARIMAX | 24-step Kalman projection from the 23:00 origin |
| Tree-based | XGBoost (baseline), **LightGBM (proposed)** | 24 models, one per hour of the next day |
| Deep learning | LSTM (baseline), **GRU (proposed)** | One network with 24 outputs |

Metrics: **MAE, RMSE, MAPE, MAE in the 18:00 to 21:00 evening peak and model size on disk**. The GRU is explained with **Expected Gradients** (the method behind SHAP's `GradientExplainer`), implemented with `tf.GradientTape`.

> [!IMPORTANT]
> **Data scope.** Public hourly SNI telemetry for 2020 to 2025 was not available, so the training target is a **semi-synthetic series**: official CENACE monthly energy disaggregated with daily load profiles, calendar factors and AR(1) noise. Monthly energy matches CENACE exactly, while the intra-day shape is modelled. The GRU and LightGBM are also tested **without retraining on real CENACE telemetry (November 2026)**.

---

## Methodology

- **Data.** Hourly SNI demand reconstructed from CENACE monthly energy (Dec 2020 to Dec 2025). Hourly apparent temperature for **Guayaquil** (Coast), **Quito** and **Cuenca** (Sierra) from Open-Meteo. Ecuadorian holiday calendar with the holiday-transfer law.
- **Inputs (80 per lead time *h*).** 72 demand lags known at the origin (`lag_h` to `lag_(h+71)`), 3 temperatures, 4 cyclical encodings (hour and day of week) and `day_type` (0 working day, 1 weekend, 2 national holiday). SARIMAX receives `is_holiday` + `is_weekend` instead, so its linear model estimates a separate effect for each. The recurrent networks read a 72 × 9 window.
- **Normalisation by the origin level.** Demand lags and targets are divided by the mean demand of the 72 hours known at the 23:00 origin, and forecasts are multiplied back. The models learn the shape of the next day, and demand levels above the training range stay inside the input range. Weather uses Min-Max scaling fitted on training data, and SARIMAX models Min-Max-scaled demand.
- **Protocol.** Chronological split: 72 % train, 8 % validation (early stopping), 20 % test. Seed 42. Each model is serialized and its size on disk is reported.
- **Climate ablation.** The GRU is retrained with Coast-only and Sierra-only weather.
- **Real telemetry.** 18 days of CENACE telemetry (4 to 21 Nov 2026), corrected for a one-day date offset, using only on-the-hour records and processed into the same columns as the training dataset.

---

## Results

**Test set:** 8,895 hours (26 Dec 2024 to 31 Dec 2025).

| Family | Model | MAE (MW) | RMSE (MW) | MAPE (%) | Peak MAE (MW) | Size |
|---|---|---:|---:|---:|---:|---:|
| Statistical | SARIMAX | 194.71 | 260.87 | 5.41 | 200.98 | 21.72 MB |
| Tree-based | XGBoost | 79.50 | 105.67 | 2.13 | 99.82 | 62.53 MB |
| | **LightGBM (ours)** | 74.84 | 100.08 | 2.02 | **93.57** | 7.02 MB |
| Deep learning | LSTM | **74.08** | **97.62** | **1.96** | 109.20 | 412.6 KB |
| | **GRU (ours)** | 75.29 | 98.42 | 2.01 | 107.75 | **324.1 KB** |

Peak MAE covers 18:00 to 21:00. Sizes are the serialized model files (1 MB = 1024 KB).

**Key findings**

- **Overall accuracy:** the LSTM is best, and LightGBM and the GRU are within 1.6 % of its MAE. The four learning models cut the SARIMAX MAE by 59 % to 62 %.
- **Evening peak:** LightGBM has the lowest peak error (93.6 MW). The recurrent networks smooth the evening ramp: they over-forecast 17:00 and under-forecast 19:00 (MAE 160 to 168 MW at that hour).
- **Storage:** the GRU has the smallest file (324.1 KB, 21 % below the LSTM). LightGBM is 8.9 times smaller than XGBoost with a 6 % lower MAE.
- **GRU drivers (Expected Gradients):** cyclical time 35.0 %, calendar 33.3 %, past demand 29.0 %, temperature 2.7 %. Top inputs: `day_type` (164.5 MW), `cos_dow` (101.1 MW), `sin_dow` (71.7 MW) and the last hours of demand before the origin.

<p align="center">
  <img src="reports/figures/error_by_lead_time.png" width="90%" alt="MAE by lead time with the evening peak band">
</p>

**Climate ablation (GRU)**

| Weather inputs | MAE (MW) | RMSE (MW) | MAPE (%) |
|---|---:|---:|---:|
| Coast (Guayaquil) | 80.11 | 102.27 | 2.17 |
| Sierra (Quito, Cuenca) | 75.60 | 98.83 | **2.01** |
| All three cities | **75.29** | **98.42** | **2.01** |

Temperature was not used to build the semi-synthetic target, so these gaps (one seed) are not a physical effect.

**Real telemetry (12 forecast days, 10 to 21 Nov 2026, no retraining)**

| Model | MAE (MW) | MAPE (%) | Mean bias (MW) |
|---|---:|---:|---:|
| GRU | 305.17 | 7.29 | +67 |
| LightGBM | 306.41 | 7.27 | +156 |

Real demand reaches 5,468 MW, above the 5,202 MW maximum of the training series, and both models follow that level thanks to the origin-level normalisation. Most of the remaining error is in the evening peak: the reconstructed profile peaks at about 1.24 times the daily mean, the real one at about 1.17, so both models over-forecast the peak. The largest GRU daily errors are on Monday 16 November and on the decreed holiday of 20 November.

<p align="center">
  <img src="reports/figures/oos_validation_real_data.png" width="90%" alt="Out-of-sample validation on real CENACE telemetry">
</p>

<p align="center">
  <img src="reports/figures/shap_summary_bar.png" width="70%" alt="GRU top-20 global feature importance (Expected Gradients)">
</p>

**Takeaway.** The **GRU** offers near-LSTM accuracy with the smallest file, and **LightGBM** the best peak-hour precision. Both should be retrained on measured telemetry before operational use.

---

## Repository Structure

```text
├── 01_data_ingestion_and_preprocessing.ipynb    # Hourly reconstruction, weather, features, real telemetry dataset
├── 02_model_training_and_evaluation.ipynb       # Training, size on disk, benchmark, climate ablation
├── 03_evaluation_and_explainability_shap.ipynb  # Expected Gradients (GRU), validation on real data
├── datos_demanda/     # CENACE monthly energy and reconstructed hourly series
├── data/              # Datasets, forecasts and metrics (generated)
├── models/            # Trained models and scalers (generated)
├── reports/figures/   # Figures
└── requirements.txt
```

---

## Quickstart

```bash
git clone https://github.com/JeffersonG21/Day-Ahead-Load-Forecasting-for-Ecuador-s-.git
cd Day-Ahead-Load-Forecasting-for-Ecuador-s-
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter lab
```

Run the notebooks **in order**, since each one reads the outputs of the previous one. They also run on **Google Colab** if the project folder is placed in `MyDrive/Project_IA/`. A GPU speeds up the networks and Expected Gradients but is not required.

| Notebook | Main outputs |
|---|---|
| `01` Data preparation | `data/dataset_stlf_ecuador.csv`, `data/real_telemetry_18days_processed.csv` |
| `02` Training and benchmark | `data/comparacion_modelos.csv`, `data/predicciones_test.csv`, `data/ablation_climate_gru.csv`, `models/`, `error_by_lead_time.png` |
| `03` Explainability and real data | `data/oos_predictions.csv`, `shap_summary_bar.png`, `oos_validation_real_data.png` |

Real telemetry files need the columns `fecha`, `hora` and `demanda_mw`, placed in `data/` or `datos_demanda/`. Seed `42` and TensorFlow op determinism are used throughout, although small differences may appear across hardware.

---

## Data Sources

| Source | Content |
|---|---|
| [CENACE](https://www.cenace.gob.ec), *Informe Anual* 2021, 2023, 2024 and 2025 | Monthly SNI energy, Jan 2020 to Dec 2025 (in `datos_demanda/`) |
| [CENACE](https://www.cenace.gob.ec) operational records | Real hourly telemetry, 4 to 21 Nov 2026 |
| [Open-Meteo](https://open-meteo.com/) Historical Weather API | Hourly apparent temperature (free, no key) |
| [python-holidays](https://pypi.org/project/holidays/) | Ecuadorian national holidays |

The XGBoost and LSTM configurations follow Brito, W., Sánchez, W. (2026), *Revista Técnica "energía"*, 22(2), 24 to 31.

---

## Citation & License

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

Released under the **[MIT License](LICENSE)**. Data from CENACE and Open-Meteo remain subject to their providers' terms.

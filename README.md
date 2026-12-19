# VisionOps & Streaming ML Control Plane

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-14b8a6?style=for-the-badge&logo=vercel&logoColor=white)](https://vision-streaming-mlops-app.vercel.app)
[![FastAPI](https://img.shields.io/badge/FastAPI-Pure%20Python%20ML-009688?style=for-the-badge&logo=fastapi&logoColor=white)](#architecture)
[![React + TypeScript](https://img.shields.io/badge/React%2018-TypeScript%20%2B%20Vite-38bdf8?style=for-the-badge&logo=react&logoColor=white)](#local-development)

An interactive Applied ML, Computer Vision, and Streaming MLOps control plane combining **SAHI Tiled Object Detection (NMS/WBF Fusion)**, **Kafka Partitioned Streaming Feature Drift Detection (10-Bin PSI & Two-Sample KS)**, and an **ERP 3-Model Demand Forecasting Ensemble (Holt-Winters + L2 Ridge + Boosted Residual Stumps + RTO Risk)** — implemented in pure Python + FastAPI with zero heavy native dependencies for sub-20s serverless deploys.

---

## Core Modules

### 1. VisionQA Tiled Detection (`SAHI + NMS / WBF`)
- **4 Retail & Factory Inspection Scenes** (`Supermarket Beverage Aisle`, `Apparel Defect QA Line`, `Electronics Warehouse Rack`, `Pharmacy Blister Pack Audit`) rendered as interactive `640×400` SVG canvases.
- **SAHI Overlapping Slice Grids** (`1x1`, `2x2`, `3x2`) with toggleable tile overlays, raw per-tile candidate proposals, and fused detections.
- **Pure-Python IoU, Greedy NMS, and Weighted Boxes Fusion (WBF)** with real-time `IoU` and `Confidence` sliders, exact **mAP@0.5**, Precision, Recall, F1, latency breakdown, and automated **SKU / Defect Invoice Reconciliation**.

### 2. Streaming Feature Store & PSI / KS Drift Monitor
- Simulates **4 Kafka-style partitions** (`rt.orders.fraud_features.v2`) with sliding `5m` / `15m` aggregation windows and selectable traffic regimes (`Healthy Baseline`, `Flash Sale Covariate Shift`, `Bot / Fraud Attack Spike`, `Upstream Schema Null Outage`).
- Computes exact **10-quantile-bin Population Stability Index (PSI)** (`<0.10` stable, `0.10–0.25` moderate, `>=0.25` critical) and exact **two-sample Kolmogorov-Smirnov (KS) D statistic + p-value** across 5 live scoring features (`order_value_usd`, `cart_velocity_5m`, `cod_ratio`, `geo_distance_km`, `device_trust_score`).
- Interactive dual-histogram SVG comparing Reference vs Live quantile distributions with automated operational alert playbooks (`KEEP_PRODUCTION`, `ENABLE_SHADOW_RECAL`, `TRIGGER_CANARY_ROLLBACK`, `QUARANTINE_UPSTREAM_TOPIC`).

### 3. ERP Ensemble Demand Forecaster & Anomaly Detector
- **3-Model Pure-Python Ensemble**:
  - Additive **Holt-Winters Trend-Seasonal** (period 7)
  - **L2 Ridge Lag Regressor** (exact Gaussian elimination with Fourier weekly features)
  - **Boosted Residual Stumps (GBDT-style)**
- **Inverse-MAPE Dynamic Weighting** guaranteed to sum to `100%`, 28-day historical fit + 7–21 day multi-horizon forecast with **90% prediction intervals**, campaign promo uplift simulation, z-score/IQR anomaly markers, and SKU-level **Return-to-Origin (RTO) Risk Scoring**.

---

## Architecture

```text
vision-streaming-mlops-app/
├── api/index.py               # Vercel serverless FastAPI + built React SPA mount
├── backend/
│   ├── app/
│   │   ├── main.py            # FastAPI routes (/api/health, /api/scenes, /api/vision/detect, /api/drift/analyze, /api/forecast/run)
│   │   ├── models.py          # Pydantic schemas
│   │   ├── vision_engine.py   # SAHI tiling, IoU, NMS, WBF fusion, mAP@0.5
│   │   ├── drift_engine.py    # 10-bin PSI, 2-sample KS, Kafka telemetry & alert playbooks
│   │   └── forecast_engine.py # Holt-Winters, L2 Ridge, Boosted Stumps, inverse-MAPE ensemble, RTO risk
│   └── tests/test_app.py      # 21 unit + API + Vercel entrypoint tests
├── frontend/                  # React 18 + TypeScript + Vite SPA
├── requirements.txt
└── vercel.json
```

---

## Local Development

### Backend
```bash
pip install -r requirements.txt pytest
pytest -v backend/tests/test_app.py
uvicorn app.main:app --app-dir backend --reload --port 8000
```

### Frontend
```bash
cd frontend
npm ci
npm run dev
```

---

## API Reference

| Endpoint | Method | Description |
| --- | --- | --- |
| `/api/health` | `GET` | Service health & version check |
| `/api/scenes` | `GET` | Catalog of Vision scenes, Drift regimes, and Forecast SKUs |
| `/api/vision/detect` | `POST` | Runs SAHI tiling + WBF/NMS fusion, mAP@0.5, and SKU audit |
| `/api/drift/analyze` | `POST` | Computes 10-bin PSI, 2-sample KS, partition lag, and alert playbook |
| `/api/forecast/run` | `POST` | Runs inverse-MAPE 3-model ensemble forecast, anomalies, and RTO risk |

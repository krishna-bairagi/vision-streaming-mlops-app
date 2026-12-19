"""FastAPI application for VisionOps & Streaming ML Control Plane."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.drift_engine import analyze_streaming_drift, list_regime_meta
from app.forecast_engine import list_sku_meta, run_demand_forecast
from app.models import (
    CatalogResponse,
    DriftAnalyzeRequest,
    DriftAnalyzeResponse,
    ForecastRunRequest,
    ForecastRunResponse,
    VisionDetectRequest,
    VisionDetectResponse,
)
from app.vision_engine import list_scene_meta, run_vision_detection

app = FastAPI(
    title="VisionOps & Streaming ML Control Plane",
    description="Interactive SAHI Tiled Vision QA (NMS/WBF), Streaming PSI/KS Drift Monitor, and ERP 3-Model Demand Forecasting Ensemble.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "service": "vision-streaming-mlops-app",
        "version": "1.0.0",
    }


@app.get("/api/scenes", response_model=CatalogResponse)
def get_catalog() -> CatalogResponse:
    return CatalogResponse(
        scenes=list_scene_meta(),
        regimes=list_regime_meta(),
        skus=list_sku_meta(),
    )


@app.post("/api/vision/detect", response_model=VisionDetectResponse)
def detect_vision(req: VisionDetectRequest) -> VisionDetectResponse:
    try:
        return run_vision_detection(req)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/drift/analyze", response_model=DriftAnalyzeResponse)
def analyze_drift(req: DriftAnalyzeRequest) -> DriftAnalyzeResponse:
    try:
        return analyze_streaming_drift(req)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/forecast/run", response_model=ForecastRunResponse)
def run_forecast(req: ForecastRunRequest) -> ForecastRunResponse:
    try:
        return run_demand_forecast(req)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

"""Pydantic request and response schemas for VisionOps & Streaming ML Control Plane."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


# --- Vision QA & SAHI Tiling ---

class GroundTruthObject(BaseModel):
    id: str
    label: str
    sku_code: str
    category: str
    unit_price: float
    is_defect: bool
    color: str
    bbox: list[float] = Field(..., min_length=4, max_length=4)


class TileSlice(BaseModel):
    tile_id: str
    row: int
    col: int
    bbox: list[float] = Field(..., min_length=4, max_length=4)


class DetectionBox(BaseModel):
    id: str
    label: str
    sku_code: str
    confidence: float
    bbox: list[float] = Field(..., min_length=4, max_length=4)
    color: str
    is_defect: bool
    tile_id: str | None = None
    cluster_size: int = 1
    matched_gt_id: str | None = None
    iou_with_gt: float = 0.0
    is_tp: bool = False


class SkuAuditRow(BaseModel):
    label: str
    sku_code: str
    is_defect: bool
    unit_price: float
    gt_count: int
    detected_count: int
    delta: int
    line_total_usd: float
    avg_confidence: float
    color: str


class VisionDetectRequest(BaseModel):
    scene_id: str = Field(default="supermarket_beverage_aisle")
    fusion_method: Literal["wbf", "nms"] = Field(default="wbf")
    tile_grid: Literal["1x1", "2x2", "3x2"] = Field(default="3x2")
    iou_threshold: float = Field(default=0.50, ge=0.20, le=0.85)
    conf_threshold: float = Field(default=0.42, ge=0.10, le=0.90)


class VisionDetectResponse(BaseModel):
    scene_id: str
    scene_name: str
    category: str
    description: str
    background_theme: str
    canvas_width: int
    canvas_height: int
    fusion_method: Literal["wbf", "nms"]
    tile_grid: Literal["1x1", "2x2", "3x2"]
    iou_threshold: float
    conf_threshold: float
    tiles: list[TileSlice]
    ground_truth: list[GroundTruthObject]
    raw_tile_boxes: list[DetectionBox]
    fused_boxes: list[DetectionBox]
    metrics: dict[str, float | int]
    latency_ms: dict[str, float]
    sku_audit: list[SkuAuditRow]


# --- Streaming Feature Pipeline & PSI / KS Drift ---

class DriftAnalyzeRequest(BaseModel):
    regime_id: str = Field(default="flash_sale_shift")
    window_minutes: Literal[5, 15] = Field(default=5)
    traffic_multiplier: float = Field(default=1.0, ge=0.5, le=3.0)


class HistogramBin(BaseModel):
    bin_index: int
    range_label: str
    low: float
    high: float
    reference_pct: float
    live_pct: float
    psi_contribution: float


class FeatureDriftReport(BaseModel):
    feature: str
    display_name: str
    unit: str
    psi: float
    ks_statistic: float
    ks_p_value: float
    severity: Literal["stable", "moderate", "critical"]
    ref_mean: float
    live_mean: float
    ref_p95: float
    live_p95: float
    null_rate_pct: float
    bins: list[HistogramBin]


class PartitionTelemetry(BaseModel):
    partition_id: str
    topic: str
    events_per_sec: int
    consumer_lag: int
    p99_window_ms: float
    null_rate_pct: float
    watermark_delay_ms: int
    status: Literal["healthy", "degraded", "lagging"]


class DriftAlertPlaybook(BaseModel):
    overall_severity: Literal["stable", "moderate", "critical"]
    action_code: str
    headline: str
    summary: str
    steps: list[str]


class DriftAnalyzeResponse(BaseModel):
    regime_id: str
    regime_name: str
    regime_description: str
    window_minutes: int
    traffic_multiplier: float
    total_events_in_window: int
    avg_psi: float
    max_psi: float
    max_ks: float
    drifted_feature_count: int
    partitions: list[PartitionTelemetry]
    features: list[FeatureDriftReport]
    playbook: DriftAlertPlaybook


# --- ERP Ensemble Demand Forecaster & Anomaly Detector ---

class ForecastRunRequest(BaseModel):
    sku_id: str = Field(default="velvet_sofa")
    horizon_days: int = Field(default=14, ge=7, le=21)
    promo_uplift_pct: float = Field(default=10.0, ge=0.0, le=40.0)


class ForecastPoint(BaseModel):
    day_index: int
    date_label: str
    is_forecast: bool
    actual: float | None = None
    ensemble: float
    lower_90: float | None = None
    upper_90: float | None = None
    holt_winters: float
    ridge_lag: float
    gbdt_stumps: float
    is_anomaly: bool = False
    anomaly_zscore: float | None = None
    anomaly_reason: str | None = None


class ModelWeightSummary(BaseModel):
    model_id: str
    display_name: str
    weight: float
    val_mape: float
    val_rmse: float
    val_mae: float
    color: str


class RtoRiskFactor(BaseModel):
    name: str
    score: float
    detail: str


class RtoRiskReport(BaseModel):
    score: float
    tier: Literal["Low", "Moderate", "Elevated"]
    recommended_safety_stock: int
    expected_rto_rate_pct: float
    action_note: str
    factors: list[RtoRiskFactor]


class ForecastRunResponse(BaseModel):
    sku_id: str
    sku_name: str
    sku_code: str
    category: str
    unit_price: float
    horizon_days: int
    promo_uplift_pct: float
    metrics: dict[str, float | int]
    models: list[ModelWeightSummary]
    series: list[ForecastPoint]
    anomalies: list[dict[str, float | int | str]]
    rto_risk: RtoRiskReport


# --- Catalog Metadata ---

class SceneMeta(BaseModel):
    id: str
    name: str
    category: str
    description: str
    object_count: int
    background_theme: str


class RegimeMeta(BaseModel):
    id: str
    name: str
    description: str
    expected_severity: Literal["stable", "moderate", "critical"]


class SkuMeta(BaseModel):
    id: str
    name: str
    sku_code: str
    category: str
    unit_price: float
    description: str


class CatalogResponse(BaseModel):
    scenes: list[SceneMeta]
    regimes: list[RegimeMeta]
    skus: list[SkuMeta]

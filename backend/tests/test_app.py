"""Comprehensive unit and API test suite for VisionOps & Streaming ML Control Plane."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.drift_engine import analyze_streaming_drift, compute_ks_two_sample, compute_psi
from app.forecast_engine import run_demand_forecast
from app.main import app
from app.models import (
    DetectionBox,
    DriftAnalyzeRequest,
    ForecastRunRequest,
    VisionDetectRequest,
)
from app.vision_engine import compute_iou, generate_sahi_tiles, run_nms, run_vision_detection, run_wbf

client = TestClient(app)


# --- 1. Vision IoU / NMS / WBF / SAHI Tests ---

def test_compute_iou_exact_cases() -> None:
    assert compute_iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert compute_iou([0, 0, 10, 10], [20, 20, 30, 30]) == pytest.approx(0.0)
    # Overlap is 5x10=50; union is 100+100-50=150 -> 1/3
    assert compute_iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1.0 / 3.0, rel=1e-4)


def test_run_nms_suppresses_duplicates_keeps_disjoint() -> None:
    boxes = [
        DetectionBox(id="b1", label="Can", sku_code="S1", confidence=0.92, bbox=[10, 10, 50, 50], color="#fff", is_defect=False),
        DetectionBox(id="b2", label="Can", sku_code="S1", confidence=0.78, bbox=[12, 11, 52, 51], color="#fff", is_defect=False),
        DetectionBox(id="b3", label="Can", sku_code="S1", confidence=0.81, bbox=[120, 120, 160, 160], color="#fff", is_defect=False),
    ]
    kept = run_nms(boxes, iou_threshold=0.5)
    assert len(kept) == 2
    assert kept[0].confidence == 0.92
    assert kept[0].cluster_size == 2
    assert kept[1].bbox == [120, 120, 160, 160]


def test_run_wbf_weighted_average_coordinates() -> None:
    boxes = [
        DetectionBox(id="b1", label="Can", sku_code="S1", confidence=0.80, bbox=[10, 10, 50, 50], color="#fff", is_defect=False, tile_id="T0"),
        DetectionBox(id="b2", label="Can", sku_code="S1", confidence=0.20, bbox=[20, 10, 60, 50], color="#fff", is_defect=False, tile_id="T1"),
    ]
    fused = run_wbf(boxes, iou_threshold=0.45)
    assert len(fused) == 1
    # Weighted x1 = (10*0.8 + 20*0.2) / 1.0 = 12.0
    assert fused[0].bbox[0] == pytest.approx(12.0, abs=0.15)
    assert fused[0].bbox[2] == pytest.approx(52.0, abs=0.15)
    assert fused[0].cluster_size == 2


def test_sahi_tiles_cover_full_canvas() -> None:
    for grid, expected in [("1x1", 1), ("2x2", 4), ("3x2", 6)]:
        tiles = generate_sahi_tiles(grid)
        assert len(tiles) == expected
        assert min(t.bbox[0] for t in tiles) == 0.0
        assert max(t.bbox[2] for t in tiles) == pytest.approx(640.0, abs=0.5)
        assert max(t.bbox[3] for t in tiles) == pytest.approx(400.0, abs=0.5)


@pytest.mark.parametrize(
    "scene_id",
    [
        "supermarket_beverage_aisle",
        "apparel_defect_qa",
        "electronics_warehouse_rack",
        "pharmacy_blister_audit",
    ],
)
def test_vision_detection_high_map_with_wbf_3x2(scene_id: str) -> None:
    res = run_vision_detection(
        VisionDetectRequest(
            scene_id=scene_id,
            fusion_method="wbf",
            tile_grid="3x2",
            iou_threshold=0.50,
            conf_threshold=0.45,
        )
    )
    assert res.metrics["map_50"] >= 0.75
    assert 0.0 <= res.metrics["precision"] <= 1.0
    assert 0.0 <= res.metrics["recall"] <= 1.0
    assert res.metrics["fused_box_count"] <= res.metrics["raw_box_count"]
    assert len(res.sku_audit) >= 3


def test_vision_nms_and_wbf_both_valid() -> None:
    wbf = run_vision_detection(VisionDetectRequest(scene_id="pharmacy_blister_audit", fusion_method="wbf", tile_grid="3x2"))
    nms = run_vision_detection(VisionDetectRequest(scene_id="pharmacy_blister_audit", fusion_method="nms", tile_grid="3x2"))
    assert wbf.metrics["map_50"] >= 0.70
    assert nms.metrics["map_50"] >= 0.70
    assert wbf.latency_ms["total_ms"] > 0


# --- 2. Streaming PSI & KS Drift Tests ---

def test_compute_psi_identical_vs_shifted() -> None:
    ref = [float(i) for i in range(1, 201)]
    psi_same, bins_same = compute_psi(ref, list(ref))
    assert len(bins_same) == 10
    assert psi_same < 0.01

    shifted = [float(i + 120) for i in range(1, 201)]
    psi_shifted, _ = compute_psi(ref, shifted)
    assert psi_shifted > 0.25


def test_compute_ks_exact_bounds() -> None:
    xs = [1.0, 2.0, 3.0, 4.0, 5.0]
    d_same, p_same = compute_ks_two_sample(xs, list(xs))
    assert d_same == pytest.approx(0.0)
    assert p_same == pytest.approx(1.0)

    ys = [100.0, 101.0, 102.0, 103.0, 104.0]
    d_diff, p_diff = compute_ks_two_sample(xs, ys)
    assert d_diff == pytest.approx(1.0)
    assert p_diff < 0.05


def test_drift_monotonicity_healthy_lt_shift_lt_spike() -> None:
    healthy = analyze_streaming_drift(DriftAnalyzeRequest(regime_id="healthy_baseline"))
    shift = analyze_streaming_drift(DriftAnalyzeRequest(regime_id="flash_sale_shift"))
    spike = analyze_streaming_drift(DriftAnalyzeRequest(regime_id="bot_fraud_spike"))

    assert healthy.avg_psi < shift.avg_psi < spike.avg_psi
    assert healthy.max_ks < shift.max_ks < spike.max_ks
    assert healthy.playbook.overall_severity == "stable"
    assert shift.playbook.overall_severity == "moderate"
    assert spike.playbook.overall_severity == "critical"
    assert len(healthy.partitions) == 4
    assert len(spike.features) == 5


def test_schema_null_outage_playbook_and_null_rates() -> None:
    outage = analyze_streaming_drift(DriftAnalyzeRequest(regime_id="schema_null_outage"))
    assert outage.playbook.action_code == "QUARANTINE_UPSTREAM_TOPIC"
    assert outage.playbook.overall_severity == "critical"
    assert max(f.null_rate_pct for f in outage.features) >= 15.0


# --- 3. ERP Ensemble Demand Forecaster Tests ---

@pytest.mark.parametrize(
    "sku_id",
    ["velvet_sofa", "anc_headphones", "organic_matcha_kit", "smart_air_purifier"],
)
def test_ensemble_weights_sum_to_one_and_intervals_valid(sku_id: str) -> None:
    res = run_demand_forecast(ForecastRunRequest(sku_id=sku_id, horizon_days=14, promo_uplift_pct=12.0))
    weight_sum = sum(m.weight for m in res.models)
    assert weight_sum == pytest.approx(1.0, abs=1e-3)
    assert all(0.0 < m.weight < 1.0 for m in res.models)

    hist_pts = [p for p in res.series if not p.is_forecast]
    fc_pts = [p for p in res.series if p.is_forecast]
    assert len(hist_pts) == 28
    assert len(fc_pts) == 14

    for pt in fc_pts:
        assert pt.lower_90 is not None and pt.upper_90 is not None
        assert 0.0 <= pt.lower_90 <= pt.ensemble <= pt.upper_90

    assert res.metrics["ensemble_mape"] > 0.0
    assert res.metrics["ensemble_rmse"] >= res.metrics["ensemble_mae"]
    assert 0.0 <= res.rto_risk.score <= 100.0
    assert len(res.anomalies) >= 1


def test_promo_uplift_increases_forecast_units() -> None:
    base = run_demand_forecast(ForecastRunRequest(sku_id="anc_headphones", horizon_days=14, promo_uplift_pct=0.0))
    promo = run_demand_forecast(ForecastRunRequest(sku_id="anc_headphones", horizon_days=14, promo_uplift_pct=25.0))
    assert promo.metrics["forecast_total_units"] > base.metrics["forecast_total_units"]


# --- 4. FastAPI Endpoint & Vercel Entrypoint Tests ---

def test_api_health_and_scenes_catalog() -> None:
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_scenes = client.get("/api/scenes")
    assert r_scenes.status_code == 200
    body = r_scenes.json()
    assert len(body["scenes"]) == 4
    assert len(body["regimes"]) == 4
    assert len(body["skus"]) == 4


def test_api_endpoints_happy_paths_and_404s() -> None:
    r_vis = client.post("/api/vision/detect", json={"scene_id": "supermarket_beverage_aisle", "fusion_method": "wbf", "tile_grid": "3x2"})
    assert r_vis.status_code == 200
    assert "fused_boxes" in r_vis.json()

    r_drift = client.post("/api/drift/analyze", json={"regime_id": "bot_fraud_spike", "window_minutes": 5})
    assert r_drift.status_code == 200
    assert r_drift.json()["playbook"]["overall_severity"] == "critical"

    r_fc = client.post("/api/forecast/run", json={"sku_id": "velvet_sofa", "horizon_days": 14, "promo_uplift_pct": 10})
    assert r_fc.status_code == 200
    assert len(r_fc.json()["models"]) == 3

    assert client.post("/api/vision/detect", json={"scene_id": "nonexistent"}).status_code == 404
    assert client.post("/api/drift/analyze", json={"regime_id": "nonexistent"}).status_code == 404
    assert client.post("/api/forecast/run", json={"sku_id": "nonexistent"}).status_code == 404


def test_vercel_api_index_entrypoint() -> None:
    spec = importlib.util.spec_from_file_location("vercel_api_index", ROOT / "api" / "index.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    v_client = TestClient(mod.app)
    r_health = v_client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    # When frontend/dist is built, "/" must also return HTTP 200 HTML
    if (ROOT / "frontend" / "dist" / "index.html").is_file():
        r_root = v_client.get("/")
        assert r_root.status_code == 200
        assert "<!doctype html>" in r_root.text.lower()

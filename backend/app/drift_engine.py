"""Streaming Feature Pipeline telemetry and exact PSI / two-sample KS drift detector."""

from __future__ import annotations

import math
import random
from typing import Literal

from app.models import (
    DriftAlertPlaybook,
    DriftAnalyzeRequest,
    DriftAnalyzeResponse,
    FeatureDriftReport,
    HistogramBin,
    PartitionTelemetry,
    RegimeMeta,
)

REGIMES: dict[str, dict] = {
    "healthy_baseline": {
        "id": "healthy_baseline",
        "name": "Healthy Baseline",
        "description": "Steady-state online checkout & RTO scoring stream aligned with training feature distributions.",
        "expected_severity": "stable",
        "base_eps": 2400,
    },
    "flash_sale_shift": {
        "id": "flash_sale_shift",
        "name": "Flash Sale Covariate Shift",
        "description": "High-volume promotional burst increasing cart velocity and shifting basket sizes moderately.",
        "expected_severity": "moderate",
        "base_eps": 4850,
    },
    "bot_fraud_spike": {
        "id": "bot_fraud_spike",
        "name": "Bot / Fraud Attack Spike",
        "description": "Automated credential-stuffing & COD abuse surge causing severe velocity, geo, and trust drift.",
        "expected_severity": "critical",
        "base_eps": 7100,
    },
    "schema_null_outage": {
        "id": "schema_null_outage",
        "name": "Upstream Schema Null Outage",
        "description": "Upstream Kafka producer schema regression emitting zero-clamped / null telemetry and rising lag.",
        "expected_severity": "critical",
        "base_eps": 3200,
    },
}

FEATURE_SPECS = [
    ("order_value_usd", "Order Value", "USD"),
    ("cart_velocity_5m", "Cart Velocity (5m)", "events/5m"),
    ("cod_ratio", "COD Payment Ratio", "ratio"),
    ("geo_distance_km", "Billing-Ship Distance", "km"),
    ("device_trust_score", "Device Trust Score", "pts"),
]


def list_regime_meta() -> list[RegimeMeta]:
    return [
        RegimeMeta(
            id=r["id"],
            name=r["name"],
            description=r["description"],
            expected_severity=r["expected_severity"],
        )
        for r in REGIMES.values()
    ]


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _sample_feature(
    feature: str,
    regime_id: str,
    n: int,
    seed: int,
) -> tuple[list[float], float]:
    """Generate deterministic realistic feature samples and null-imputation rate (%)."""
    rng = random.Random(seed)
    vals: list[float] = []
    null_count = 0

    for _ in range(n):
        if feature == "order_value_usd":
            if regime_id == "reference":
                v = math.exp(rng.gauss(4.25, 0.55))
            elif regime_id == "healthy_baseline":
                v = math.exp(rng.gauss(4.27, 0.56))
            elif regime_id == "flash_sale_shift":
                v = math.exp(rng.gauss(4.06, 0.59))
            elif regime_id == "bot_fraud_spike":
                v = math.exp(rng.gauss(5.15, 0.72)) if rng.random() < 0.68 else math.exp(rng.gauss(4.20, 0.50))
            else:  # schema_null_outage
                if rng.random() < 0.24:
                    null_count += 1
                    v = 0.0
                else:
                    v = math.exp(rng.gauss(4.22, 0.57))
            vals.append(_clamp(v, 0.0, 1200.0))

        elif feature == "cart_velocity_5m":
            if regime_id == "reference":
                v = max(1.0, rng.gammavariate(2.6, 1.4))
            elif regime_id == "healthy_baseline":
                v = max(1.0, rng.gammavariate(2.65, 1.42))
            elif regime_id == "flash_sale_shift":
                v = max(1.0, rng.gammavariate(3.1, 1.48))
            elif regime_id == "bot_fraud_spike":
                v = max(1.0, rng.gammavariate(7.5, 2.2) if rng.random() < 0.62 else rng.gammavariate(2.7, 1.4))
            else:
                if rng.random() < 0.18:
                    null_count += 1
                    v = 0.0
                else:
                    v = max(1.0, rng.gammavariate(2.8, 1.45))
            vals.append(_clamp(v, 0.0, 60.0))

        elif feature == "cod_ratio":
            if regime_id == "reference":
                v = rng.betavariate(2.2, 5.8)
            elif regime_id == "healthy_baseline":
                v = rng.betavariate(2.25, 5.75)
            elif regime_id == "flash_sale_shift":
                v = rng.betavariate(2.55, 5.25)
            elif regime_id == "bot_fraud_spike":
                v = rng.betavariate(6.2, 2.3) if rng.random() < 0.58 else rng.betavariate(2.3, 5.6)
            else:
                if rng.random() < 0.31:
                    null_count += 1
                    v = 0.0
                else:
                    v = rng.betavariate(2.2, 5.8)
            vals.append(_clamp(v, 0.0, 1.0))

        elif feature == "geo_distance_km":
            if regime_id == "reference":
                v = math.exp(rng.gauss(2.7, 0.9))
            elif regime_id == "healthy_baseline":
                v = math.exp(rng.gauss(2.74, 0.91))
            elif regime_id == "flash_sale_shift":
                v = math.exp(rng.gauss(2.94, 0.94))
            elif regime_id == "bot_fraud_spike":
                v = math.exp(rng.gauss(4.45, 1.05))
            else:
                if rng.random() < 0.28:
                    null_count += 1
                    v = 0.0
                else:
                    v = math.exp(rng.gauss(2.75, 0.92))
            vals.append(_clamp(v, 0.0, 2500.0))

        else:  # device_trust_score
            if regime_id == "reference":
                v = rng.gauss(82.0, 9.5)
            elif regime_id == "healthy_baseline":
                v = rng.gauss(81.5, 9.8)
            elif regime_id == "flash_sale_shift":
                v = rng.gauss(78.2, 10.6)
            elif regime_id == "bot_fraud_spike":
                v = rng.gauss(38.0, 14.0) if rng.random() < 0.55 else rng.gauss(80.0, 10.0)
            else:
                if rng.random() < 0.35:
                    null_count += 1
                    v = 0.0
                else:
                    v = rng.gauss(81.0, 9.8)
            vals.append(_clamp(v, 0.0, 100.0))

    if regime_id in ("healthy_baseline", "flash_sale_shift", "bot_fraud_spike"):
        base_null = {"healthy_baseline": 0.12, "flash_sale_shift": 0.35, "bot_fraud_spike": 0.85}[regime_id]
        null_pct = round(base_null + (seed % 7) * 0.04, 2)
    elif regime_id == "reference":
        null_pct = 0.08
    else:
        null_pct = round((null_count / max(1, n)) * 100.0, 2)

    return vals, null_pct


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * p
    lo = int(math.floor(idx))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def compute_psi(
    reference: list[float],
    live: list[float],
    num_bins: int = 10,
) -> tuple[float, list[HistogramBin]]:
    """Compute exact 10-quantile-bin Population Stability Index (PSI)."""
    ref_sorted = sorted(reference)
    # Build 10 quantile cut points from reference distribution
    edges = [_percentile(ref_sorted, i / num_bins) for i in range(num_bins + 1)]
    # Ensure strictly non-decreasing edges; handle edge ties cleanly
    for i in range(1, len(edges)):
        if edges[i] <= edges[i - 1]:
            edges[i] = edges[i - 1] + 1e-4

    ref_counts = [0] * num_bins
    live_counts = [0] * num_bins

    def _bin_index(val: float) -> int:
        if val <= edges[0]:
            return 0
        if val >= edges[-1]:
            return num_bins - 1
        for i in range(num_bins):
            if val < edges[i + 1]:
                return i
        return num_bins - 1

    for v in reference:
        ref_counts[_bin_index(v)] += 1
    for v in live:
        live_counts[_bin_index(v)] += 1

    n_ref = max(1, len(reference))
    n_live = max(1, len(live))
    eps = 1e-4

    psi_total = 0.0
    bins: list[HistogramBin] = []
    for i in range(num_bins):
        e_i = max(eps, ref_counts[i] / n_ref)
        a_i = max(eps, live_counts[i] / n_live)
        contrib = (a_i - e_i) * math.log(a_i / e_i)
        psi_total += contrib

        lo_val = edges[i]
        hi_val = edges[i + 1]
        if hi_val <= 1.2:
            label = f"{lo_val:.2f}-{hi_val:.2f}"
        elif hi_val < 30:
            label = f"{lo_val:.1f}-{hi_val:.1f}"
        else:
            label = f"{lo_val:.0f}-{hi_val:.0f}"

        bins.append(
            HistogramBin(
                bin_index=i,
                range_label=label,
                low=round(lo_val, 3),
                high=round(hi_val, 3),
                reference_pct=round((ref_counts[i] / n_ref) * 100.0, 2),
                live_pct=round((live_counts[i] / n_live) * 100.0, 2),
                psi_contribution=round(contrib, 4),
            )
        )

    return round(psi_total, 4), bins


def compute_ks_two_sample(reference: list[float], live: list[float]) -> tuple[float, float]:
    """Compute exact two-sample Kolmogorov-Smirnov D statistic and asymptotic p-value."""
    xs = sorted(reference)
    ys = sorted(live)
    n1 = len(xs)
    n2 = len(ys)
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0

    i = 0
    j = 0
    max_diff = 0.0
    while i < n1 and j < n2:
        if xs[i] < ys[j]:
            v = xs[i]
            while i < n1 and xs[i] == v:
                i += 1
        elif ys[j] < xs[i]:
            v = ys[j]
            while j < n2 and ys[j] == v:
                j += 1
        else:
            v = xs[i]
            while i < n1 and xs[i] == v:
                i += 1
            while j < n2 and ys[j] == v:
                j += 1
        diff = abs((i / n1) - (j / n2))
        if diff > max_diff:
            max_diff = diff

    # Asymptotic Kolmogorov distribution survival function
    en = math.sqrt((n1 * n2) / (n1 + n2))
    lam = (en + 0.12 + 0.11 / en) * max_diff
    if lam <= 0.0:
        p_val = 1.0
    else:
        acc = 0.0
        for k in range(1, 30):
            term = math.exp(-2.0 * (k * k) * (lam * lam))
            acc += (2.0 if k % 2 == 1 else -2.0) * term
            if term < 1e-10:
                break
        p_val = _clamp(acc, 0.0, 1.0)

    return round(max_diff, 4), round(p_val, 5)


def _psi_severity(psi: float) -> Literal["stable", "moderate", "critical"]:
    if psi >= 0.25:
        return "critical"
    if psi >= 0.10:
        return "moderate"
    return "stable"


def _build_partitions(
    regime_id: str,
    window_minutes: int,
    traffic_multiplier: float,
) -> list[PartitionTelemetry]:
    base_eps = REGIMES[regime_id]["base_eps"] * traffic_multiplier
    per_part = base_eps / 4.0
    partitions: list[PartitionTelemetry] = []
    skew_factors = {
        "healthy_baseline": [0.98, 1.02, 0.99, 1.01],
        "flash_sale_shift": [1.12, 0.94, 1.08, 0.86],
        "bot_fraud_spike": [1.45, 0.82, 1.18, 0.55],
        "schema_null_outage": [0.95, 1.04, 1.01, 1.00],
    }[regime_id]

    for idx in range(4):
        eps = int(round(per_part * skew_factors[idx]))
        if regime_id == "healthy_baseline":
            lag = int(round(12 + idx * 4 * traffic_multiplier))
            p99 = round(14.5 + idx * 1.1 + (2.0 if window_minutes == 15 else 0.0), 1)
            null_rate = round(0.11 + idx * 0.02, 2)
            wm = 180 + idx * 15
            status: Literal["healthy", "degraded", "lagging"] = "healthy"
        elif regime_id == "flash_sale_shift":
            lag = int(round((140 + idx * 42) * traffic_multiplier))
            p99 = round(29.4 + idx * 3.8 + (3.5 if window_minutes == 15 else 0.0), 1)
            null_rate = round(0.32 + idx * 0.06, 2)
            wm = 490 + idx * 45
            status = "degraded" if idx in (0, 2) else "healthy"
        elif regime_id == "bot_fraud_spike":
            lag = int(round((620 + idx * 190) * traffic_multiplier))
            p99 = round(58.0 + idx * 9.5 + (6.0 if window_minutes == 15 else 0.0), 1)
            null_rate = round(0.84 + idx * 0.14, 2)
            wm = 1120 + idx * 180
            status = "lagging" if idx in (0, 2) else "degraded"
        else:  # schema_null_outage
            lag = int(round((480 + idx * 165) * traffic_multiplier))
            p99 = round(44.2 + idx * 6.2, 1)
            null_rate = round(22.5 + idx * 3.4, 2)
            wm = 960 + idx * 110
            status = "lagging" if idx >= 1 else "degraded"

        partitions.append(
            PartitionTelemetry(
                partition_id=f"partition-{idx}",
                topic="rt.orders.fraud_features.v2",
                events_per_sec=eps,
                consumer_lag=lag,
                p99_window_ms=p99,
                null_rate_pct=null_rate,
                watermark_delay_ms=wm,
                status=status,
            )
        )
    return partitions


def _build_playbook(
    regime_id: str,
    max_psi: float,
    drifted_count: int,
) -> DriftAlertPlaybook:
    if regime_id == "schema_null_outage":
        return DriftAlertPlaybook(
            overall_severity="critical",
            action_code="QUARANTINE_UPSTREAM_TOPIC",
            headline="Quarantine Producer v2.14 & Failover to Last-Known-Good Feature Cache",
            summary="Null-imputation rates exceeded 20% across Kafka partitions with critical PSI spike, indicating upstream Avro/Protobuf schema regression rather than organic shift.",
            steps=[
                "Route online scorer to Redis last-known-good entity feature snapshot (TTL 15m).",
                "Pause Feature Store sink consumer group for topic rt.orders.fraud_features.v2.",
                "Page checkout-ingestion owner with Schema Registry diff on fields cod_ratio & device_trust_score.",
            ],
        )
    if max_psi >= 0.25:
        return DriftAlertPlaybook(
            overall_severity="critical",
            action_code="TRIGGER_CANARY_ROLLBACK",
            headline="Critical Covariate Shift — Activate Conservative Fraud Thresholds & Shadow Model",
            summary=f"{drifted_count}/5 streaming features breached PSI >= 0.25 (max PSI {max_psi:.3f}). Live traffic distribution diverges sharply from training baseline.",
            steps=[
                "Tighten automated COD approval threshold by +12% and route high-velocity sessions to step-up OTP.",
                "Promote shadow GBDT calibrated on recent 24h attack window for 15% canary comparison.",
                "Export anomalous partition-0 & partition-2 micro-batches to labeling queue for active retraining.",
            ],
        )
    if max_psi >= 0.10:
        return DriftAlertPlaybook(
            overall_severity="moderate",
            action_code="ENABLE_SHADOW_RECAL",
            headline="Moderate Shift Detected — Enable Shadow Recalibration & Scale Consumers",
            summary=f"Promotional traffic shifted {drifted_count}/5 features into moderate PSI band (0.10-0.25). Core model ranking remains intact.",
            steps=[
                "Keep primary fraud/RTO ensemble live; launch Platt scaling shadow calibration.",
                "Autoscale Flink/Kafka window workers from 4 to 6 replicas to clear consumer lag.",
                "Re-evaluate PSI after 15-minute sliding window stabilizes.",
            ],
        )
    return DriftAlertPlaybook(
        overall_severity="stable",
        action_code="KEEP_PRODUCTION",
        headline="All Streaming Features Within Stable PSI (< 0.10) & KS Bounds",
        summary="Online feature store distributions match reference training quantiles with sub-20ms p99 sliding window latency.",
        steps=[
            "Maintain active production scoring model and scheduled weekly retrain cadence.",
            "Continue automated 5-minute PSI/KS checks across all 4 Kafka partitions.",
            "No rollback or threshold intervention required.",
        ],
    )


def analyze_streaming_drift(req: DriftAnalyzeRequest) -> DriftAnalyzeResponse:
    """Compute exact PSI, KS statistic, 10-bin histograms, and Kafka telemetry for the selected regime."""
    regime = REGIMES.get(req.regime_id)
    if regime is None:
        raise ValueError(f"Unknown regime_id: {req.regime_id}")

    sample_n = 1200 if req.window_minutes == 5 else 1800
    features: list[FeatureDriftReport] = []

    for idx, (feat_key, display_name, unit) in enumerate(FEATURE_SPECS):
        ref_vals, _ = _sample_feature(feat_key, "reference", sample_n, seed=101 + idx * 31)
        live_vals, null_pct = _sample_feature(
            feat_key,
            req.regime_id,
            sample_n,
            seed=503 + idx * 37 + req.window_minutes,
        )
        psi, bins = compute_psi(ref_vals, live_vals, num_bins=10)
        ks_stat, ks_p = compute_ks_two_sample(ref_vals, live_vals)

        ref_sorted = sorted(ref_vals)
        live_sorted = sorted(live_vals)
        features.append(
            FeatureDriftReport(
                feature=feat_key,
                display_name=display_name,
                unit=unit,
                psi=psi,
                ks_statistic=ks_stat,
                ks_p_value=ks_p,
                severity=_psi_severity(psi),
                ref_mean=round(sum(ref_vals) / len(ref_vals), 2),
                live_mean=round(sum(live_vals) / len(live_vals), 2),
                ref_p95=round(_percentile(ref_sorted, 0.95), 2),
                live_p95=round(_percentile(live_sorted, 0.95), 2),
                null_rate_pct=null_pct,
                bins=bins,
            )
        )

    avg_psi = round(sum(f.psi for f in features) / len(features), 4)
    max_psi = round(max(f.psi for f in features), 4)
    max_ks = round(max(f.ks_statistic for f in features), 4)
    drifted_count = sum(1 for f in features if f.severity != "stable")

    partitions = _build_partitions(req.regime_id, req.window_minutes, req.traffic_multiplier)
    total_events = int(sum(p.events_per_sec for p in partitions) * req.window_minutes * 60)
    playbook = _build_playbook(req.regime_id, max_psi, drifted_count)

    return DriftAnalyzeResponse(
        regime_id=regime["id"],
        regime_name=regime["name"],
        regime_description=regime["description"],
        window_minutes=req.window_minutes,
        traffic_multiplier=req.traffic_multiplier,
        total_events_in_window=total_events,
        avg_psi=avg_psi,
        max_psi=max_psi,
        max_ks=max_ks,
        drifted_feature_count=drifted_count,
        partitions=partitions,
        features=features,
        playbook=playbook,
    )

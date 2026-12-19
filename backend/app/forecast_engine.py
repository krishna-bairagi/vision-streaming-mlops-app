"""Pure-Python 3-model ERP demand forecasting ensemble (Holt-Winters + L2 Ridge + Boosted Stumps), anomaly detector, and RTO risk scorer."""

from __future__ import annotations

import math
import random
from datetime import date, timedelta
from typing import Literal

from app.models import (
    ForecastPoint,
    ForecastRunRequest,
    ForecastRunResponse,
    ModelWeightSummary,
    RtoRiskFactor,
    RtoRiskReport,
    SkuMeta,
)

SKUS: dict[str, dict] = {
    "velvet_sofa": {
        "id": "velvet_sofa",
        "name": "Mid-Century Velvet Sofa",
        "sku_code": "FURN-SOFA-402",
        "category": "Furniture · Bulky Freight",
        "unit_price": 849.0,
        "description": "High-ticket bulky furniture SKU with strong weekend conversion spikes and elevated freight COD return sensitivity.",
        "base_level": 44.0,
        "trend": 0.34,
        "seasonality": [-6.5, -4.0, -2.5, 0.5, 4.2, 8.5, 6.8],
        "noise_std": 2.4,
        "anomalies": {22: (24.0, "Weekend Flash Promo Spike"), 34: (-16.0, "Carrier Dock Stockout Dip")},
        "cod_share": 0.42,
        "lead_time_days": 8,
        "base_return_pct": 14.2,
    },
    "anc_headphones": {
        "id": "anc_headphones",
        "name": "Wireless ANC Headphones",
        "sku_code": "ELEC-ANC-908",
        "category": "Consumer Electronics",
        "unit_price": 199.0,
        "description": "Fast-moving electronics hero SKU with accelerating trend, creator-drop bursts, and moderate buyer-remorse RTO risk.",
        "base_level": 135.0,
        "trend": 1.15,
        "seasonality": [-14.0, -9.0, -4.0, 2.0, 11.0, 16.0, 9.0],
        "noise_std": 5.5,
        "anomalies": {26: (52.0, "Creator Drop Demand Surge"), 37: (44.0, "Payday Promo Uplift")},
        "cod_share": 0.28,
        "lead_time_days": 4,
        "base_return_pct": 8.6,
    },
    "organic_matcha_kit": {
        "id": "organic_matcha_kit",
        "name": "Organic Matcha Kit",
        "sku_code": "CPG-MTC-115",
        "category": "Consumables · Subscription",
        "unit_price": 42.0,
        "description": "Tight-cycle replenishment CPG kit with highly predictable Monday/Sunday subscription renewals and low RTO risk.",
        "base_level": 210.0,
        "trend": 0.72,
        "seasonality": [14.0, -8.0, -11.0, -7.0, -2.0, 6.0, 12.0],
        "noise_std": 6.0,
        "anomalies": {29: (48.0, "Bundle Newsletter Spike")},
        "cod_share": 0.12,
        "lead_time_days": 2,
        "base_return_pct": 3.4,
    },
    "smart_air_purifier": {
        "id": "smart_air_purifier",
        "name": "Smart Air Purifier",
        "sku_code": "HOME-AIR-612",
        "category": "Smart Appliances",
        "unit_price": 279.0,
        "description": "Seasonal home appliance SKU sensitive to regional AQI spikes and multi-day fulfillment lead times.",
        "base_level": 78.0,
        "trend": 0.62,
        "seasonality": [-7.0, -5.0, -2.0, 1.0, 5.0, 9.0, 6.0],
        "noise_std": 3.8,
        "anomalies": {20: (39.0, "Regional AQI Advisory Surge"), 31: (-21.0, "Filter Backorder Dip")},
        "cod_share": 0.34,
        "lead_time_days": 6,
        "base_return_pct": 11.5,
    },
}


def list_sku_meta() -> list[SkuMeta]:
    return [
        SkuMeta(
            id=s["id"],
            name=s["name"],
            sku_code=s["sku_code"],
            category=s["category"],
            unit_price=s["unit_price"],
            description=s["description"],
        )
        for s in SKUS.values()
    ]


def _generate_history(sku: dict, total_days: int = 42) -> list[float]:
    seed = sum(ord(ch) for ch in sku["id"]) * 97 + 13
    rng = random.Random(seed)
    series: list[float] = []
    season = sku["seasonality"]
    anomalies = sku["anomalies"]
    for t in range(total_days):
        val = sku["base_level"] + sku["trend"] * t + season[t % 7] + rng.gauss(0.0, sku["noise_std"])
        if t in anomalies:
            val += anomalies[t][0]
        series.append(round(max(8.0, val), 2))
    return series


def _fit_holt_winters(
    history: list[float],
    horizon: int,
    period: int = 7,
    alpha: float = 0.32,
    beta: float = 0.12,
    gamma: float = 0.28,
) -> tuple[list[float], list[float]]:
    """Additive Holt-Winters Trend-Seasonal forecaster."""
    n = len(history)
    level = sum(history[:period]) / period
    trend = (sum(history[period : 2 * period]) - sum(history[:period])) / (period * period)
    seasonals = [history[i] - level for i in range(period)]

    fitted: list[float] = []
    for t in range(n):
        s_prev = seasonals[t % period]
        pred = max(1.0, level + trend + s_prev)
        fitted.append(pred)
        y = history[t]
        prev_level = level
        level = alpha * (y - s_prev) + (1.0 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * trend
        seasonals[t % period] = gamma * (y - level) + (1.0 - gamma) * s_prev

    forecasts: list[float] = []
    for h in range(1, horizon + 1):
        s_val = seasonals[(n + h - 1) % period]
        forecasts.append(max(1.0, level + h * trend + s_val))
    return fitted, forecasts


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve Ax = b via Gaussian elimination with partial pivoting."""
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
        mat[col], mat[pivot] = mat[pivot], mat[col]
        denom = mat[col][col]
        if abs(denom) < 1e-10:
            continue
        for c in range(col, n + 1):
            mat[col][c] /= denom
        for r in range(n):
            if r == col:
                continue
            factor = mat[r][col]
            if factor != 0.0:
                for c in range(col, n + 1):
                    mat[r][c] -= factor * mat[col][c]
    return [mat[i][n] for i in range(n)]


def _lag_feature_row(vals: list[float], t: int) -> list[float]:
    lag1 = vals[t - 1]
    lag2 = vals[t - 2]
    lag7 = vals[t - 7]
    lag14 = vals[t - 14]
    dow = t % 7
    sin_w = math.sin(2.0 * math.pi * dow / 7.0)
    cos_w = math.cos(2.0 * math.pi * dow / 7.0)
    return [lag1, lag2, lag7, lag14, sin_w * 20.0, cos_w * 20.0, float(t), 1.0]


def _fit_ridge_lag(
    history: list[float],
    horizon: int,
    lam: float = 12.0,
) -> tuple[list[float], list[float]]:
    """L2-regularized Ridge regression on autoregressive lag + weekly Fourier features."""
    n = len(history)
    start = 14
    xs = [_lag_feature_row(history, t) for t in range(start, n)]
    ys = [history[t] for t in range(start, n)]
    d = len(xs[0])

    xtx = [[0.0] * d for _ in range(d)]
    xty = [0.0] * d
    for row, y in zip(xs, ys):
        for i in range(d):
            xty[i] += row[i] * y
            for j in range(d):
                xtx[i][j] += row[i] * row[j]

    # Do not penalize intercept (last feature)
    for i in range(d - 1):
        xtx[i][i] += lam

    weights = _solve_linear_system(xtx, xty)

    fitted: list[float] = list(history[:start])
    for t in range(start, n):
        feat = _lag_feature_row(history, t)
        pred = sum(w * f for w, f in zip(weights, feat))
        fitted.append(max(1.0, pred))

    buf = list(history)
    forecasts: list[float] = []
    for step in range(horizon):
        t = n + step
        feat = _lag_feature_row(buf, t)
        pred = max(1.0, sum(w * f for w, f in zip(weights, feat)))
        forecasts.append(pred)
        buf.append(pred)

    return fitted, forecasts


def _gbdt_feature_row(vals: list[float], t: int) -> list[float]:
    lag1 = vals[t - 1]
    lag7 = vals[t - 7]
    roll7 = sum(vals[t - 7 : t]) / 7.0
    dow = float(t % 7)
    return [lag1, lag7, roll7, dow, float(t)]


def _fit_boosted_stumps(
    history: list[float],
    horizon: int,
    n_estimators: int = 18,
    learning_rate: float = 0.22,
) -> tuple[list[float], list[float]]:
    """Gradient Boosted Decision Stumps (pure-Python GBDT-style residual learner)."""
    n = len(history)
    start = 14
    xs = [_gbdt_feature_row(history, t) for t in range(start, n)]
    ys = [history[t] for t in range(start, n)]
    m = len(ys)
    d = len(xs[0])

    base_pred = sum(ys) / m
    preds = [base_pred] * m
    stumps: list[tuple[int, float, float, float]] = []

    for _ in range(n_estimators):
        residuals = [y - p for y, p in zip(ys, preds)]
        best_sse = float("inf")
        best_stump = (0, 0.0, 0.0, 0.0)

        for feat_idx in range(d):
            col_vals = sorted({row[feat_idx] for row in xs})
            if len(col_vals) < 2:
                continue
            # Evaluate candidate midpoints
            thresholds = [(col_vals[k] + col_vals[k + 1]) * 0.5 for k in range(len(col_vals) - 1)]
            for thresh in thresholds:
                left_r = [r for row, r in zip(xs, residuals) if row[feat_idx] <= thresh]
                right_r = [r for row, r in zip(xs, residuals) if row[feat_idx] > thresh]
                if not left_r or not right_r:
                    continue
                l_mean = sum(left_r) / len(left_r)
                r_mean = sum(right_r) / len(right_r)
                sse = sum((r - l_mean) ** 2 for r in left_r) + sum((r - r_mean) ** 2 for r in right_r)
                if sse < best_sse:
                    best_sse = sse
                    best_stump = (feat_idx, thresh, l_mean, r_mean)

        stumps.append(best_stump)
        f_idx, thresh, l_mean, r_mean = best_stump
        for i, row in enumerate(xs):
            preds[i] += learning_rate * (l_mean if row[f_idx] <= thresh else r_mean)

    def _predict_row(row: list[float]) -> float:
        p = base_pred
        for f_idx, thresh, l_mean, r_mean in stumps:
            p += learning_rate * (l_mean if row[f_idx] <= thresh else r_mean)
        return max(1.0, p)

    fitted = list(history[:start]) + [max(1.0, p) for p in preds]

    buf = list(history)
    forecasts: list[float] = []
    for step in range(horizon):
        t = n + step
        pred = _predict_row(_gbdt_feature_row(buf, t))
        forecasts.append(pred)
        buf.append(pred)

    return fitted, forecasts


def _compute_error_metrics(actual: list[float], predicted: list[float]) -> tuple[float, float, float]:
    n = max(1, len(actual))
    abs_errs = [abs(a - p) for a, p in zip(actual, predicted)]
    sq_errs = [(a - p) ** 2 for a, p in zip(actual, predicted)]
    ape = [abs(a - p) / max(1e-6, abs(a)) * 100.0 for a, p in zip(actual, predicted)]
    mape = sum(ape) / n
    rmse = math.sqrt(sum(sq_errs) / n)
    mae = sum(abs_errs) / n
    return round(mape, 2), round(rmse, 2), round(mae, 2)


def _quantile(vals: list[float], q: float) -> float:
    s = sorted(vals)
    idx = (len(s) - 1) * q
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def run_demand_forecast(req: ForecastRunRequest) -> ForecastRunResponse:
    """Run inverse-MAPE weighted 3-model ensemble forecast, anomaly detection, and RTO risk scoring."""
    sku = SKUS.get(req.sku_id)
    if sku is None:
        raise ValueError(f"Unknown sku_id: {req.sku_id}")

    total_hist = 42
    visible_hist = 28
    visible_start = total_hist - visible_hist  # 14
    history = _generate_history(sku, total_days=total_hist)

    hw_fit, hw_fc = _fit_holt_winters(history, req.horizon_days)
    ridge_fit, ridge_fc = _fit_ridge_lag(history, req.horizon_days)
    gbdt_fit, gbdt_fc = _fit_boosted_stumps(history, req.horizon_days)

    # Evaluate validation metrics on last 14 historical days for inverse-MAPE weighting
    val_slice = slice(total_hist - 14, total_hist)
    val_actual = history[val_slice]
    hw_mape, hw_rmse, hw_mae = _compute_error_metrics(val_actual, hw_fit[val_slice])
    ridge_mape, ridge_rmse, ridge_mae = _compute_error_metrics(val_actual, ridge_fit[val_slice])
    gbdt_mape, gbdt_rmse, gbdt_mae = _compute_error_metrics(val_actual, gbdt_fit[val_slice])

    eps = 0.5
    inv_scores = [
        1.0 / (hw_mape + eps),
        1.0 / (ridge_mape + eps),
        1.0 / (gbdt_mape + eps),
    ]
    inv_sum = sum(inv_scores)
    w_hw = round(inv_scores[0] / inv_sum, 4)
    w_ridge = round(inv_scores[1] / inv_sum, 4)
    w_gbdt = round(1.0 - w_hw - w_ridge, 4)

    # Combine historical ensemble fit over visible 28 days
    ens_fit_vis: list[float] = []
    for t in range(visible_start, total_hist):
        ens_val = w_hw * hw_fit[t] + w_ridge * ridge_fit[t] + w_gbdt * gbdt_fit[t]
        ens_fit_vis.append(ens_val)

    vis_actual = history[visible_start:total_hist]
    ens_mape, ens_rmse, ens_mae = _compute_error_metrics(vis_actual, ens_fit_vis)

    # Residual distribution for 90% PI & z-score/IQR anomaly detection
    residuals = [a - p for a, p in zip(vis_actual, ens_fit_vis)]
    res_mean = sum(residuals) / len(residuals)
    res_std = max(1.5, math.sqrt(sum((r - res_mean) ** 2 for r in residuals) / len(residuals)))
    q1 = _quantile(residuals, 0.25)
    q3 = _quantile(residuals, 0.75)
    iqr = max(1.0, q3 - q1)
    iqr_lo = q1 - 1.5 * iqr
    iqr_hi = q3 + 1.5 * iqr

    # Build unified 28-day history + horizon-day forecast series
    anchor_date = date(2026, 3, 15)
    series: list[ForecastPoint] = []
    anomalies_out: list[dict[str, float | int | str]] = []

    for idx_vis, t in enumerate(range(visible_start, total_hist)):
        d_label = (anchor_date - timedelta(days=visible_hist - 1 - idx_vis)).strftime("%b %d")
        res = residuals[idx_vis]
        z_score = (res - res_mean) / res_std
        is_anom = abs(z_score) >= 2.0 or res < iqr_lo or res > iqr_hi
        reason = None
        if is_anom:
            if t in sku["anomalies"]:
                reason = sku["anomalies"][t][1]
            else:
                reason = "Demand Surge Anomaly" if res > 0 else "Supply / Stockout Dip"
            anomalies_out.append(
                {
                    "day_index": idx_vis,
                    "date_label": d_label,
                    "actual": round(history[t], 1),
                    "expected": round(ens_fit_vis[idx_vis], 1),
                    "z_score": round(z_score, 2),
                    "reason": reason,
                }
            )

        series.append(
            ForecastPoint(
                day_index=idx_vis,
                date_label=d_label,
                is_forecast=False,
                actual=round(history[t], 1),
                ensemble=round(ens_fit_vis[idx_vis], 1),
                lower_90=None,
                upper_90=None,
                holt_winters=round(hw_fit[t], 1),
                ridge_lag=round(ridge_fit[t], 1),
                gbdt_stumps=round(gbdt_fit[t], 1),
                is_anomaly=is_anom,
                anomaly_zscore=round(z_score, 2) if is_anom else None,
                anomaly_reason=reason,
            )
        )

    # Forecast horizon points with promo uplift & 90% prediction interval (z = 1.645)
    promo_factor = 1.0 + (req.promo_uplift_pct / 100.0)
    # Use trimmed residual std (excluding extreme spikes) so prediction bands stay realistic
    trimmed_res = sorted(abs(r) for r in residuals)[: max(1, int(len(residuals) * 0.85))]
    band_sigma = max(2.2, (sum(r * r for r in trimmed_res) / len(trimmed_res)) ** 0.5)

    forecast_total_units = 0.0
    for h in range(req.horizon_days):
        d_label = (anchor_date + timedelta(days=h + 1)).strftime("%b %d")
        # Promo uplift ramps smoothly during days 2..min(9, horizon)
        uplift = promo_factor if (1 <= h <= min(8, req.horizon_days - 1)) else (1.0 + (req.promo_uplift_pct / 100.0) * 0.35)
        hw_v = hw_fc[h] * uplift
        ridge_v = ridge_fc[h] * uplift
        gbdt_v = gbdt_fc[h] * uplift
        ens_v = w_hw * hw_v + w_ridge * ridge_v + w_gbdt * gbdt_v

        half_width = 1.64485 * band_sigma * math.sqrt(1.0 + 0.16 * h)
        lo_90 = max(0.0, ens_v - half_width)
        hi_90 = ens_v + half_width
        forecast_total_units += ens_v

        series.append(
            ForecastPoint(
                day_index=visible_hist + h,
                date_label=d_label,
                is_forecast=True,
                actual=None,
                ensemble=round(ens_v, 1),
                lower_90=round(lo_90, 1),
                upper_90=round(hi_90, 1),
                holt_winters=round(hw_v, 1),
                ridge_lag=round(ridge_v, 1),
                gbdt_stumps=round(gbdt_v, 1),
                is_anomaly=False,
            )
        )

    # SKU-level RTO (Return-to-Origin) Risk Score (0-100)
    cod_component = min(100.0, sku["cod_share"] * 155.0)
    transit_component = min(100.0, sku["lead_time_days"] * 9.5)
    volatility_component = min(100.0, ens_mape * 3.8 + len(anomalies_out) * 8.0)
    promo_component = min(100.0, req.promo_uplift_pct * 1.9 + 12.0)

    rto_score = round(
        0.34 * cod_component + 0.26 * transit_component + 0.22 * volatility_component + 0.18 * promo_component,
        1,
    )
    tier: Literal["Low", "Moderate", "Elevated"]
    if rto_score >= 62.0:
        tier = "Elevated"
        action_note = "Enable prepaid incentive discount & WhatsApp/SMS address confirmation before dispatch."
    elif rto_score >= 38.0:
        tier = "Moderate"
        action_note = "Apply automated PIN-code COD verification on first-time buyers during promo window."
    else:
        tier = "Low"
        action_note = "Standard fulfillment SLA; low return-to-origin exposure across active shipping lanes."

    expected_rto_pct = round(sku["base_return_pct"] + req.promo_uplift_pct * 0.08, 1)
    avg_daily_fc = forecast_total_units / max(1, req.horizon_days)
    safety_stock = int(round(1.65 * band_sigma * math.sqrt(sku["lead_time_days"]) + avg_daily_fc * 1.2))

    rto_report = RtoRiskReport(
        score=rto_score,
        tier=tier,
        recommended_safety_stock=safety_stock,
        expected_rto_rate_pct=expected_rto_pct,
        action_note=action_note,
        factors=[
            RtoRiskFactor(name="COD Order Share", score=round(cod_component, 1), detail=f"{int(sku['cod_share'] * 100)}% cash-on-delivery checkout mix"),
            RtoRiskFactor(name="Transit Lead Time", score=round(transit_component, 1), detail=f"{sku['lead_time_days']}-day average warehouse-to-door SLA"),
            RtoRiskFactor(name="Demand Volatility", score=round(volatility_component, 1), detail=f"{ens_mape:.1f}% ensemble MAPE · {len(anomalies_out)} anomalies"),
            RtoRiskFactor(name="Promo Impulse Risk", score=round(promo_component, 1), detail=f"+{req.promo_uplift_pct:.0f}% promotional surge uplift"),
        ],
    )

    models = [
        ModelWeightSummary(
            model_id="holt_winters",
            display_name="Holt-Winters Trend-Seasonal",
            weight=w_hw,
            val_mape=hw_mape,
            val_rmse=hw_rmse,
            val_mae=hw_mae,
            color="#14b8a6",
        ),
        ModelWeightSummary(
            model_id="ridge_lag",
            display_name="L2 Ridge Lag Regressor",
            weight=w_ridge,
            val_mape=ridge_mape,
            val_rmse=ridge_rmse,
            val_mae=ridge_mae,
            color="#38bdf8",
        ),
        ModelWeightSummary(
            model_id="gbdt_stumps",
            display_name="Boosted Residual Stumps (GBDT)",
            weight=w_gbdt,
            val_mape=gbdt_mape,
            val_rmse=gbdt_rmse,
            val_mae=gbdt_mae,
            color="#f59e0b",
        ),
    ]

    metrics: dict[str, float | int] = {
        "ensemble_mape": ens_mape,
        "ensemble_rmse": ens_rmse,
        "ensemble_mae": ens_mae,
        "forecast_total_units": int(round(forecast_total_units)),
        "forecast_revenue_usd": round(forecast_total_units * sku["unit_price"], 2),
        "anomaly_count": len(anomalies_out),
        "recommended_safety_stock": safety_stock,
    }

    return ForecastRunResponse(
        sku_id=sku["id"],
        sku_name=sku["name"],
        sku_code=sku["sku_code"],
        category=sku["category"],
        unit_price=sku["unit_price"],
        horizon_days=req.horizon_days,
        promo_uplift_pct=req.promo_uplift_pct,
        metrics=metrics,
        models=models,
        series=series,
        anomalies=anomalies_out,
        rto_risk=rto_report,
    )

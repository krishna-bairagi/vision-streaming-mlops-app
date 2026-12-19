import React, { useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  Layers,
  Package,
  ShieldCheck,
  SlidersHorizontal,
  TrendingUp,
} from "lucide-react";
import type { ForecastPoint, ForecastRunResponse, SkuMeta } from "../types";

interface DemandForecastTabProps {
  skus: SkuMeta[];
  skuId: string;
  onSkuChange: (id: string) => void;
  horizonDays: number;
  onHorizonChange: (v: number) => void;
  promoUpliftPct: number;
  onPromoChange: (v: number) => void;
  data: ForecastRunResponse | null;
  loading: boolean;
}

function ForecastChartSvg({
  series,
  showComponents,
}: {
  series: ForecastPoint[];
  showComponents: boolean;
}) {
  const width = 760;
  const height = 285;
  const padL = 48;
  const padR = 20;
  const padT = 22;
  const padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const allVals: number[] = [];
  for (const p of series) {
    allVals.push(p.ensemble);
    if (p.actual !== null) allVals.push(p.actual);
    if (p.upper_90 !== null) allVals.push(p.upper_90);
    if (p.lower_90 !== null) allVals.push(p.lower_90);
    if (showComponents) {
      allVals.push(p.holt_winters, p.ridge_lag, p.gbdt_stumps);
    }
  }
  const rawMin = Math.min(...allVals);
  const rawMax = Math.max(...allVals);
  const yMin = Math.max(0, Math.floor((rawMin * 0.88) / 10) * 10);
  const yMax = Math.ceil((rawMax * 1.08) / 10) * 10;
  const ySpan = Math.max(10, yMax - yMin);

  const xPos = (idx: number) => padL + (idx / Math.max(1, series.length - 1)) * plotW;
  const yPos = (val: number) => padT + plotH - ((val - yMin) / ySpan) * plotH;

  const histPoints = series.filter((p) => !p.is_forecast);
  const fcPoints = series.filter((p) => p.is_forecast);
  const splitIdx = histPoints.length - 1;

  const actualPath = histPoints
    .map((p, i) => `${i === 0 ? "M" : "L"} ${xPos(p.day_index).toFixed(1)} ${yPos(p.actual ?? p.ensemble).toFixed(1)}`)
    .join(" ");

  const ensHistPath = histPoints
    .map((p, i) => `${i === 0 ? "M" : "L"} ${xPos(p.day_index).toFixed(1)} ${yPos(p.ensemble).toFixed(1)}`)
    .join(" ");

  const fcBridge = histPoints.length > 0 ? [histPoints[histPoints.length - 1], ...fcPoints] : fcPoints;
  const ensFcPath = fcBridge
    .map((p, i) => `${i === 0 ? "M" : "L"} ${xPos(p.day_index).toFixed(1)} ${yPos(p.ensemble).toFixed(1)}`)
    .join(" ");

  // 90% CI Band Polygon
  const ciUpper = fcPoints.map((p) => `${xPos(p.day_index).toFixed(1)},${yPos(p.upper_90 ?? p.ensemble).toFixed(1)}`);
  const ciLower = [...fcPoints]
    .reverse()
    .map((p) => `${xPos(p.day_index).toFixed(1)},${yPos(p.lower_90 ?? p.ensemble).toFixed(1)}`);
  const ciPolygon = ciUpper.length > 0 ? [...ciUpper, ...ciLower].join(" ") : "";

  const makeComponentPath = (key: "holt_winters" | "ridge_lag" | "gbdt_stumps") =>
    fcBridge
      .map((p, i) => `${i === 0 ? "M" : "L"} ${xPos(p.day_index).toFixed(1)} ${yPos(p[key]).toFixed(1)}`)
      .join(" ");

  const tickStep = Math.max(4, Math.ceil(series.length / 8));

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="chart-svg"
      role="img"
      aria-label="ERP Ensemble Demand Forecast and 90% Prediction Interval chart"
    >
      {/* Forecast zone shading */}
      {splitIdx >= 0 && (
        <rect
          x={xPos(splitIdx)}
          y={padT}
          width={width - padR - xPos(splitIdx)}
          height={plotH}
          fill="rgba(20,184,166,0.05)"
        />
      )}

      {/* Horizontal gridlines */}
      {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
        const val = yMin + ySpan * frac;
        const y = yPos(val);
        return (
          <g key={frac}>
            <line
              x1={padL}
              y1={y}
              x2={width - padR}
              y2={y}
              stroke="rgba(148,163,184,0.12)"
              strokeDasharray={frac === 0 ? undefined : "3 3"}
            />
            <text
              x={padL - 8}
              y={y + 3.5}
              textAnchor="end"
              fontSize="9.5"
              className="mono"
              fill="#94a3b8"
            >
              {Math.round(val)}
            </text>
          </g>
        );
      })}

      {/* Forecast boundary line */}
      {splitIdx >= 0 && (
        <g>
          <line
            x1={xPos(splitIdx)}
            y1={padT}
            x2={xPos(splitIdx)}
            y2={padT + plotH}
            stroke="rgba(245,158,11,0.55)"
            strokeWidth="1.3"
            strokeDasharray="5 4"
          />
          <text
            x={xPos(splitIdx) + 6}
            y={padT + 12}
            fontSize="9.2"
            className="mono"
            fill="#fbbf24"
          >
            FORECAST HORIZON →
          </text>
        </g>
      )}

      {/* 90% Prediction Interval band */}
      {ciPolygon && (
        <polygon points={ciPolygon} fill="rgba(20,184,166,0.20)" stroke="rgba(20,184,166,0.35)" strokeWidth="0.8" />
      )}

      {/* Optional individual model forecasts */}
      {showComponents && (
        <g opacity={0.78}>
          <path d={makeComponentPath("holt_winters")} fill="none" stroke="#14b8a6" strokeWidth="1.2" strokeDasharray="4 3" />
          <path d={makeComponentPath("ridge_lag")} fill="none" stroke="#38bdf8" strokeWidth="1.2" strokeDasharray="4 3" />
          <path d={makeComponentPath("gbdt_stumps")} fill="none" stroke="#f59e0b" strokeWidth="1.2" strokeDasharray="4 3" />
        </g>
      )}

      {/* Ensemble Historical Fit */}
      <path d={ensHistPath} fill="none" stroke="#14b8a6" strokeWidth="1.6" strokeOpacity="0.65" strokeDasharray="4 3" />

      {/* Actual Historical Demand */}
      <path d={actualPath} fill="none" stroke="#e2e8f0" strokeWidth="2.1" />

      {/* Ensemble Multi-Horizon Forecast */}
      <path d={ensFcPath} fill="none" stroke="#14b8a6" strokeWidth="2.7" />

      {/* Anomaly markers */}
      {histPoints
        .filter((p) => p.is_anomaly && p.actual !== null)
        .map((p) => (
          <g key={`anom-${p.day_index}`}>
            <circle
              cx={xPos(p.day_index)}
              cy={yPos(p.actual!)}
              r="6.5"
              fill="rgba(244,63,94,0.22)"
              stroke="#f43f5e"
              strokeWidth="1.6"
            />
            <circle cx={xPos(p.day_index)} cy={yPos(p.actual!)} r="2.6" fill="#f43f5e" />
          </g>
        ))}

      {/* X-axis date ticks */}
      {series.map((p, idx) => {
        if (idx % tickStep !== 0 && idx !== series.length - 1) return null;
        return (
          <text
            key={p.day_index}
            x={xPos(p.day_index)}
            y={height - 10}
            textAnchor="middle"
            fontSize="9"
            className="mono"
            fill={p.is_forecast ? "#5eead4" : "#94a3b8"}
          >
            {p.date_label}
          </text>
        );
      })}
    </svg>
  );
}

export const DemandForecastTab: React.FC<DemandForecastTabProps> = ({
  skus,
  skuId,
  onSkuChange,
  horizonDays,
  onHorizonChange,
  promoUpliftPct,
  onPromoChange,
  data,
  loading,
}) => {
  const [showComponents, setShowComponents] = useState(true);

  return (
    <div className="tab-stack">
      {/* Control Deck */}
      <section className="panel control-panel">
        <div className="control-header">
          <div>
            <div className="eyebrow">
              <TrendingUp size={14} /> Inverse-MAPE 3-Model Ensemble · Anomaly &amp; RTO Risk Engine
            </div>
            <h2>ERP Multi-Horizon Demand Forecaster</h2>
          </div>
          <div className="pill-row">
            {skus.map((s) => (
              <button
                key={s.id}
                type="button"
                className={`pill-btn ${skuId === s.id ? "active" : ""}`}
                onClick={() => onSkuChange(s.id)}
              >
                <Package size={13} />
                <span>{s.name}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="controls-grid controls-grid-2">
          <div className="control-card">
            <div className="slider-head">
              <label className="control-label">
                <SlidersHorizontal size={13} /> Forecast Horizon
              </label>
              <span className="mono value-tag">{horizonDays} Days</span>
            </div>
            <input
              type="range"
              min={7}
              max={21}
              step={1}
              value={horizonDays}
              onChange={(e) => onHorizonChange(parseInt(e.target.value, 10))}
              aria-label="Forecast Horizon Days"
            />
          </div>

          <div className="control-card">
            <div className="slider-head">
              <label className="control-label">
                <SlidersHorizontal size={13} /> Campaign / Promo Uplift
              </label>
              <span className="mono value-tag">+{promoUpliftPct.toFixed(0)}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={40}
              step={2}
              value={promoUpliftPct}
              onChange={(e) => onPromoChange(parseFloat(e.target.value))}
              aria-label="Promo Uplift Percentage"
            />
          </div>
        </div>
      </section>

      {/* KPI Strip */}
      {data && (
        <section className="kpi-grid kpi-grid-5">
          <div className="kpi-card accent-teal">
            <span className="kpi-label">Ensemble MAPE</span>
            <span className="kpi-value mono">{data.metrics.ensemble_mape.toFixed(1)}%</span>
            <span className="kpi-sub">
              RMSE {data.metrics.ensemble_rmse} · MAE {data.metrics.ensemble_mae}
            </span>
          </div>
          <div className="kpi-card accent-cyan">
            <span className="kpi-label">{data.horizon_days}d Forecast Units</span>
            <span className="kpi-value mono">{data.metrics.forecast_total_units.toLocaleString()}</span>
            <span className="kpi-sub">{data.sku_code} · ${data.unit_price}/unit</span>
          </div>
          <div className="kpi-card accent-amber">
            <span className="kpi-label">Projected Revenue</span>
            <span className="kpi-value mono">
              ${Math.round(data.metrics.forecast_revenue_usd).toLocaleString()}
            </span>
            <span className="kpi-sub">Incl. +{data.promo_uplift_pct.toFixed(0)}% promo uplift</span>
          </div>
          <div className="kpi-card">
            <span className="kpi-label">Safety Stock Buffer</span>
            <span className="kpi-value mono">{data.metrics.recommended_safety_stock} units</span>
            <span className="kpi-sub">90% service-level coverage</span>
          </div>
          <div className="kpi-card">
            <span className="kpi-label">RTO Risk Score</span>
            <span className="kpi-value mono">
              {data.rto_risk.score.toFixed(0)} / 100
            </span>
            <span className="kpi-sub">
              {data.rto_risk.tier} tier · ~{data.rto_risk.expected_rto_rate_pct}% RTO
            </span>
          </div>
        </section>
      )}

      {/* Main Forecast Chart */}
      {data && (
        <section className={`panel forecast-chart-panel ${loading ? "is-loading" : ""}`}>
          <div className="panel-head">
            <div>
              <h3>
                {data.sku_name} — 28-Day Actuals &amp; {data.horizon_days}-Day Ensemble Forecast
              </h3>
              <p className="panel-sub">
                {data.category} · Inverse-MAPE weighted Holt-Winters, L2 Ridge Lag, and Boosted Stumps with 90% prediction interval
              </p>
            </div>
            <div className="layer-toggles">
              <button
                type="button"
                className={`mini-toggle ${showComponents ? "on" : ""}`}
                onClick={() => setShowComponents((v) => !v)}
              >
                <Layers size={12} /> Component Models
              </button>
            </div>
          </div>

          <div className="chart-wrap">
            <ForecastChartSvg series={data.series} showComponents={showComponents} />
          </div>

          <div className="legend-row forecast-legend">
            <span className="legend-item">
              <i className="swatch swatch-white" /> Historical Actuals
            </span>
            <span className="legend-item">
              <i className="swatch swatch-teal" /> Ensemble Forecast
            </span>
            <span className="legend-item">
              <i className="swatch swatch-band" /> 90% Prediction Interval
            </span>
            <span className="legend-item">
              <i className="swatch swatch-rose" /> Z-Score / IQR Anomaly ({data.anomalies.length})
            </span>
          </div>
        </section>
      )}

      {/* Bottom Split: Model Weights + RTO Risk & Anomalies */}
      {data && (
        <div className="workspace-split forecast-bottom-split">
          <section className="panel">
            <div className="panel-head">
              <div>
                <h3>
                  <BarChart3 size={16} className="inline-icon" /> Inverse-MAPE Dynamic Weights
                </h3>
                <p className="panel-sub">Automatic walk-forward validation weighting (sums to 100%)</p>
              </div>
            </div>

            <div className="weight-list">
              {data.models.map((m) => (
                <div key={m.model_id} className="weight-card">
                  <div className="weight-top">
                    <div className="weight-name-wrap">
                      <span className="color-dot" style={{ background: m.color }} />
                      <span className="weight-name">{m.display_name}</span>
                    </div>
                    <span className="mono weight-pct">{(m.weight * 100).toFixed(1)}%</span>
                  </div>
                  <div className="progress-track">
                    <div
                      className="progress-fill"
                      style={{ width: `${Math.min(100, m.weight * 100)}%`, background: m.color }}
                    />
                  </div>
                  <div className="weight-metrics mono">
                    <span>Val MAPE: {m.val_mape.toFixed(1)}%</span>
                    <span>RMSE: {m.val_rmse.toFixed(1)}</span>
                    <span>MAE: {m.val_mae.toFixed(1)}</span>
                  </div>
                </div>
              ))}
            </div>

            {/* Detected Anomalies */}
            <div className="sub-section">
              <h4>
                <AlertTriangle size={14} className="inline-icon" /> Detected Demand Anomalies
              </h4>
              <div className="anomaly-list">
                {data.anomalies.map((a) => (
                  <div key={`${a.day_index}-${a.date_label}`} className="anomaly-row">
                    <div>
                      <div className="anomaly-reason">{a.reason}</div>
                      <div className="anomaly-sub mono">
                        {a.date_label} · Actual {a.actual} vs Expected {a.expected}
                      </div>
                    </div>
                    <span className="status-badge mono badge-err">z = {a.z_score > 0 ? `+${a.z_score}` : a.z_score}</span>
                  </div>
                ))}
              </div>
            </div>
          </section>

          <section className="panel">
            <div className="panel-head">
              <div>
                <h3>
                  <ShieldCheck size={16} className="inline-icon" /> SKU Return-to-Origin (RTO) Risk
                </h3>
                <p className="panel-sub">Fulfillment exposure scoring &amp; inventory guardrails</p>
              </div>
              <span className={`sev-badge mono rto-${data.rto_risk.tier.toLowerCase()}`}>
                {data.rto_risk.tier.toUpperCase()} ({data.rto_risk.score.toFixed(0)}/100)
              </span>
            </div>

            <div className="rto-note">{data.rto_risk.action_note}</div>

            <div className="rto-factor-list">
              {data.rto_risk.factors.map((f) => (
                <div key={f.name} className="rto-factor-card">
                  <div className="weight-top">
                    <span className="weight-name">{f.name}</span>
                    <span className="mono value-tag">{f.score.toFixed(0)}/100</span>
                  </div>
                  <div className="progress-track">
                    <div
                      className="progress-fill"
                      style={{
                        width: `${Math.min(100, f.score)}%`,
                        background:
                          f.score >= 65 ? "#f43f5e" : f.score >= 40 ? "#f59e0b" : "#14b8a6",
                      }}
                    />
                  </div>
                  <div className="rto-detail">{f.detail}</div>
                </div>
              ))}
            </div>
          </section>
        </div>
      )}
    </div>
  );
};

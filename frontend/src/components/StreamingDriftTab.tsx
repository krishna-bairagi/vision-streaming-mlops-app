import React, { useEffect, useState } from "react";
import {
  Activity,
  AlertOctagon,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Radio,
  ShieldAlert,
  SlidersHorizontal,
} from "lucide-react";
import type { DriftAnalyzeResponse, FeatureDriftReport, RegimeMeta } from "../types";

interface StreamingDriftTabProps {
  regimes: RegimeMeta[];
  regimeId: string;
  onRegimeChange: (id: string) => void;
  windowMinutes: 5 | 15;
  onWindowChange: (w: 5 | 15) => void;
  trafficMultiplier: number;
  onTrafficChange: (v: number) => void;
  data: DriftAnalyzeResponse | null;
  loading: boolean;
}

function DualHistogramSvg({ feature }: { feature: FeatureDriftReport }) {
  const width = 620;
  const height = 240;
  const padL = 40;
  const padR = 16;
  const padT = 22;
  const padB = 46;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const maxPct = Math.max(
    18,
    ...feature.bins.map((b) => Math.max(b.reference_pct, b.live_pct))
  );
  const yMax = Math.ceil(maxPct / 5) * 5;
  const groupW = plotW / feature.bins.length;
  const barW = Math.max(8, groupW * 0.34);

  const liveColor =
    feature.severity === "critical"
      ? "#f43f5e"
      : feature.severity === "moderate"
      ? "#f59e0b"
      : "#38bdf8";

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="chart-svg"
      role="img"
      aria-label={`Reference vs Live 10-bin distribution for ${feature.display_name}`}
    >
      {/* Horizontal gridlines */}
      {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
        const y = padT + plotH * (1 - frac);
        const val = Math.round(yMax * frac);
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
              x={padL - 7}
              y={y + 3.5}
              textAnchor="end"
              fontSize="9.5"
              className="mono"
              fill="#94a3b8"
            >
              {val}%
            </text>
          </g>
        );
      })}

      {/* Grouped bars per quantile bin */}
      {feature.bins.map((bin, idx) => {
        const gx = padL + idx * groupW;
        const refH = (bin.reference_pct / yMax) * plotH;
        const liveH = (bin.live_pct / yMax) * plotH;
        const refX = gx + groupW * 0.14;
        const liveX = refX + barW + 3;
        return (
          <g key={bin.bin_index}>
            <rect
              x={refX}
              y={padT + plotH - refH}
              width={barW}
              height={Math.max(1, refH)}
              rx="2.5"
              fill="#14b8a6"
              fillOpacity="0.82"
            />
            <rect
              x={liveX}
              y={padT + plotH - liveH}
              width={barW}
              height={Math.max(1, liveH)}
              rx="2.5"
              fill={liveColor}
              fillOpacity="0.9"
            />
            <text
              x={gx + groupW / 2}
              y={height - 22}
              textAnchor="middle"
              fontSize="8.8"
              className="mono"
              fill="#94a3b8"
            >
              B{idx + 1}
            </text>
            <text
              x={gx + groupW / 2}
              y={height - 9}
              textAnchor="middle"
              fontSize="8"
              className="mono"
              fill={bin.psi_contribution >= 0.04 ? "#fbbf24" : "#64748b"}
            >
              +{bin.psi_contribution.toFixed(2)}
            </text>
          </g>
        );
      })}

      <text x={padL} y={13} fontSize="9.5" className="mono" fill="#64748b">
        Share (%) per Reference Quantile Bin (Bottom row: per-bin PSI contribution)
      </text>
    </svg>
  );
}

export const StreamingDriftTab: React.FC<StreamingDriftTabProps> = ({
  regimes,
  regimeId,
  onRegimeChange,
  windowMinutes,
  onWindowChange,
  trafficMultiplier,
  onTrafficChange,
  data,
  loading,
}) => {
  const [selectedFeatureKey, setSelectedFeatureKey] = useState<string>("cart_velocity_5m");

  useEffect(() => {
    if (data && !data.features.some((f) => f.feature === selectedFeatureKey)) {
      setSelectedFeatureKey(data.features[0]?.feature ?? "cart_velocity_5m");
    }
  }, [data, selectedFeatureKey]);

  const activeFeature =
    data?.features.find((f) => f.feature === selectedFeatureKey) ?? data?.features[0] ?? null;

  return (
    <div className="tab-stack">
      {/* Control Deck */}
      <section className="panel control-panel">
        <div className="control-header">
          <div>
            <div className="eyebrow">
              <Radio size={14} /> Partitioned Kafka ETL · Online Feature Store Telemetry
            </div>
            <h2>Streaming Feature Pipeline &amp; PSI / KS Drift Monitor</h2>
          </div>
          <div className="pill-row">
            {regimes.map((r) => (
              <button
                key={r.id}
                type="button"
                className={`pill-btn ${regimeId === r.id ? "active" : ""}`}
                onClick={() => onRegimeChange(r.id)}
              >
                <span className={`sev-dot sev-${r.expected_severity}`} />
                <span>{r.name}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="controls-grid controls-grid-2">
          <div className="control-card">
            <label className="control-label">
              <Activity size={13} /> Sliding Feature Aggregation Window
            </label>
            <div className="segmented">
              <button
                type="button"
                className={windowMinutes === 5 ? "active" : ""}
                onClick={() => onWindowChange(5)}
              >
                5-Min Tumbling / Sliding
              </button>
              <button
                type="button"
                className={windowMinutes === 15 ? "active" : ""}
                onClick={() => onWindowChange(15)}
              >
                15-Min Smoothed Window
              </button>
            </div>
          </div>

          <div className="control-card">
            <div className="slider-head">
              <label className="control-label">
                <SlidersHorizontal size={13} /> Stream Traffic Load Multiplier
              </label>
              <span className="mono value-tag">{trafficMultiplier.toFixed(1)}x</span>
            </div>
            <input
              type="range"
              min={0.5}
              max={3.0}
              step={0.25}
              value={trafficMultiplier}
              onChange={(e) => onTrafficChange(parseFloat(e.target.value))}
              aria-label="Stream Traffic Load Multiplier"
            />
          </div>
        </div>
      </section>

      {/* Automated Alert Playbook Banner */}
      {data && (
        <section className={`playbook-banner severity-${data.playbook.overall_severity}`}>
          <div className="playbook-head">
            <div className="playbook-title-wrap">
              <span className={`sev-badge mono sev-badge-${data.playbook.overall_severity}`}>
                {data.playbook.overall_severity === "critical" ? (
                  <AlertOctagon size={13} />
                ) : data.playbook.overall_severity === "moderate" ? (
                  <AlertTriangle size={13} />
                ) : (
                  <CheckCircle2 size={13} />
                )}
                {data.playbook.action_code}
              </span>
              <h3>{data.playbook.headline}</h3>
            </div>
            <div className="playbook-kpis mono">
              <span>Avg PSI: {data.avg_psi.toFixed(3)}</span>
              <span>Max PSI: {data.max_psi.toFixed(3)}</span>
              <span>Max KS: {data.max_ks.toFixed(3)}</span>
              <span>
                Events ({data.window_minutes}m): {(data.total_events_in_window / 1_000_000).toFixed(2)}M
              </span>
            </div>
          </div>
          <p className="playbook-summary">{data.playbook.summary}</p>
          <div className="playbook-steps">
            {data.playbook.steps.map((step, idx) => (
              <div key={idx} className="playbook-step">
                <span className="step-num mono">0{idx + 1}</span>
                <span>{step}</span>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Kafka Partition Telemetry Strip */}
      {data && (
        <section className="partition-grid">
          {data.partitions.map((p) => (
            <div key={p.partition_id} className={`partition-card part-${p.status}`}>
              <div className="partition-top">
                <div className="partition-name mono">
                  <Cpu size={14} /> {p.partition_id}
                </div>
                <span className={`status-badge mono badge-part-${p.status}`}>{p.status.toUpperCase()}</span>
              </div>
              <div className="partition-topic mono">{p.topic}</div>
              <div className="partition-stats mono">
                <div>
                  <span className="stat-k">Throughput</span>
                  <strong>{p.events_per_sec.toLocaleString()} /s</strong>
                </div>
                <div>
                  <span className="stat-k">Lag</span>
                  <strong>{p.consumer_lag.toLocaleString()}</strong>
                </div>
                <div>
                  <span className="stat-k">p99 Win</span>
                  <strong>{p.p99_window_ms} ms</strong>
                </div>
                <div>
                  <span className="stat-k">Null Rate</span>
                  <strong>{p.null_rate_pct}%</strong>
                </div>
              </div>
            </div>
          ))}
        </section>
      )}

      {/* Feature Drift Selector + Dual Histogram */}
      <div className={`workspace-split drift-split ${loading ? "is-loading" : ""}`}>
        <section className="panel feature-list-panel">
          <div className="panel-head">
            <div>
              <h3>Online Feature Drift Matrix</h3>
              <p className="panel-sub">Select a feature to inspect 10-quantile Reference vs Live shift</p>
            </div>
            <span className="mono muted-tag">PSI &lt;0.10 OK · ≥0.25 CRIT</span>
          </div>

          <div className="feature-cards">
            {data?.features.map((feat) => {
              const isSelected = activeFeature?.feature === feat.feature;
              return (
                <button
                  key={feat.feature}
                  type="button"
                  className={`feature-card ${isSelected ? "selected" : ""}`}
                  onClick={() => setSelectedFeatureKey(feat.feature)}
                >
                  <div className="feature-card-top">
                    <div>
                      <div className="feature-name">{feat.display_name}</div>
                      <div className="feature-key mono">{feat.feature}</div>
                    </div>
                    <span className={`sev-badge mono sev-badge-${feat.severity}`}>
                      PSI {feat.psi.toFixed(3)}
                    </span>
                  </div>
                  <div className="feature-card-meta mono">
                    <span>KS D={feat.ks_statistic.toFixed(3)}</span>
                    <span>
                      Mean {feat.ref_mean} → {feat.live_mean} {feat.unit}
                    </span>
                    <span>Null {feat.null_rate_pct}%</span>
                  </div>
                </button>
              );
            })}
          </div>
        </section>

        <section className="panel histogram-panel">
          {activeFeature && (
            <>
              <div className="panel-head">
                <div>
                  <h3>
                    <ShieldAlert size={16} className="inline-icon" /> {activeFeature.display_name} Distribution Shift
                  </h3>
                  <p className="panel-sub">
                    Exact 10-quantile PSI ({activeFeature.psi.toFixed(4)}) &amp; Two-Sample KS D=
                    {activeFeature.ks_statistic.toFixed(4)} (p={activeFeature.ks_p_value.toFixed(4)})
                  </p>
                </div>
                <div className="legend-row">
                  <span className="legend-item">
                    <i className="swatch swatch-teal" /> Reference Baseline
                  </span>
                  <span className="legend-item">
                    <i
                      className={`swatch ${
                        activeFeature.severity === "critical"
                          ? "swatch-rose"
                          : activeFeature.severity === "moderate"
                          ? "swatch-amber"
                          : "swatch-cyan"
                      }`}
                    />{" "}
                    Live Window
                  </span>
                </div>
              </div>

              <div className="chart-wrap">
                <DualHistogramSvg feature={activeFeature} />
              </div>

              <div className="drift-stat-strip mono">
                <div className="mini-stat">
                  <span>Ref Mean</span>
                  <strong>
                    {activeFeature.ref_mean} {activeFeature.unit}
                  </strong>
                </div>
                <div className="mini-stat">
                  <span>Live Mean</span>
                  <strong>
                    {activeFeature.live_mean} {activeFeature.unit}
                  </strong>
                </div>
                <div className="mini-stat">
                  <span>Ref P95</span>
                  <strong>{activeFeature.ref_p95}</strong>
                </div>
                <div className="mini-stat">
                  <span>Live P95</span>
                  <strong>{activeFeature.live_p95}</strong>
                </div>
                <div className="mini-stat">
                  <span>Null Rate</span>
                  <strong>{activeFeature.null_rate_pct}%</strong>
                </div>
              </div>
            </>
          )}
        </section>
      </div>
    </div>
  );
};

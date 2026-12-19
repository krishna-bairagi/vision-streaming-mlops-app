import React, { useState } from "react";
import {
  CheckCircle2,
  Eye,
  Grid2x2,
  Layers,
  ScanSearch,
  SlidersHorizontal,
  Sparkles,
  AlertTriangle,
} from "lucide-react";
import type { DetectionBox, GroundTruthObject, SceneMeta, VisionDetectResponse } from "../types";

interface VisionQaTabProps {
  scenes: SceneMeta[];
  sceneId: string;
  onSceneChange: (id: string) => void;
  fusionMethod: "wbf" | "nms";
  onFusionChange: (method: "wbf" | "nms") => void;
  tileGrid: "1x1" | "2x2" | "3x2";
  onTileGridChange: (grid: "1x1" | "2x2" | "3x2") => void;
  iouThreshold: number;
  onIouChange: (v: number) => void;
  confThreshold: number;
  onConfChange: (v: number) => void;
  data: VisionDetectResponse | null;
  loading: boolean;
}

function SceneBackdrop({ theme, objects }: { theme: string; objects: GroundTruthObject[] }) {
  return (
    <g>
      {/* Subtle dark inspection grid */}
      <defs>
        <pattern id="cvGrid" width="32" height="32" patternUnits="userSpaceOnUse">
          <path d="M 32 0 L 0 0 0 32" fill="none" stroke="rgba(148,163,184,0.06)" strokeWidth="1" />
        </pattern>
      </defs>
      <rect x="0" y="0" width="640" height="400" fill="#09101c" />
      <rect x="0" y="0" width="640" height="400" fill="url(#cvGrid)" />

      {theme === "shelf" && (
        <g>
          {/* Chiller cabinet frame & 3 metallic shelves */}
          <rect x="24" y="24" width="592" height="356" rx="10" fill="rgba(15,23,42,0.72)" stroke="rgba(148,163,184,0.22)" strokeWidth="1.5" />
          {[126, 252, 368].map((y) => (
            <g key={y}>
              <rect x="30" y={y} width="580" height="10" rx="2" fill="#1e293b" stroke="rgba(56,189,248,0.22)" />
              <line x1="34" y1={y + 2} x2="606" y2={y + 2} stroke="rgba(255,255,255,0.12)" strokeWidth="1" />
            </g>
          ))}
        </g>
      )}

      {theme === "conveyor" && (
        <g>
          {/* Conveyor belt tracks & textile garment panels */}
          <rect x="20" y="34" width="600" height="332" rx="10" fill="#0e1726" stroke="rgba(148,163,184,0.2)" />
          {[68, 128, 188, 248, 308].map((y) => (
            <line key={y} x1="22" y1={y} x2="618" y2={y} stroke="rgba(148,163,184,0.09)" strokeDasharray="8 6" />
          ))}
          <rect x="64" y="64" width="460" height="114" rx="12" fill="rgba(30,41,59,0.68)" stroke="rgba(148,163,184,0.28)" strokeDasharray="4 4" />
          <rect x="64" y="210" width="460" height="138" rx="12" fill="rgba(30,41,59,0.68)" stroke="rgba(148,163,184,0.28)" strokeDasharray="4 4" />
        </g>
      )}

      {theme === "rack" && (
        <g>
          {/* Metallic warehouse pallet racking */}
          <rect x="28" y="30" width="12" height="344" fill="#1e293b" stroke="rgba(245,158,11,0.35)" />
          <rect x="600" y="30" width="12" height="344" fill="#1e293b" stroke="rgba(245,158,11,0.35)" />
          <rect x="312" y="30" width="10" height="344" fill="#1e293b" stroke="rgba(245,158,11,0.28)" />
          <rect x="36" y="150" width="568" height="14" rx="2" fill="#334155" stroke="rgba(245,158,11,0.45)" />
          <rect x="36" y="316" width="568" height="14" rx="2" fill="#334155" stroke="rgba(245,158,11,0.45)" />
        </g>
      )}

      {theme === "blister" && (
        <g>
          {/* Dual pharmaceutical blister cards */}
          <rect x="52" y="48" width="248" height="296" rx="18" fill="rgba(30,41,59,0.78)" stroke="rgba(148,163,184,0.34)" strokeWidth="2" />
          <rect x="340" y="48" width="248" height="296" rx="18" fill="rgba(30,41,59,0.78)" stroke="rgba(148,163,184,0.34)" strokeWidth="2" />
          <line x1="72" y1="264" x2="280" y2="264" stroke="rgba(148,163,184,0.2)" strokeDasharray="3 3" />
          <line x1="360" y1="264" x2="568" y2="264" stroke="rgba(148,163,184,0.2)" strokeDasharray="3 3" />
        </g>
      )}

      {/* Render stylized physical SKU / item silhouettes inside GT regions */}
      {objects.map((gt) => {
        const [x1, y1, x2, y2] = gt.bbox;
        const w = x2 - x1;
        const h = y2 - y1;
        return (
          <g key={`item-${gt.id}`}>
            <rect
              x={x1 + 2}
              y={y1 + 2}
              width={Math.max(4, w - 4)}
              height={Math.max(4, h - 4)}
              rx={theme === "blister" && !gt.label.includes("Lot") ? 14 : 6}
              fill={gt.color}
              fillOpacity={gt.is_defect ? 0.22 : 0.16}
              stroke={gt.color}
              strokeOpacity={0.35}
              strokeWidth="1"
            />
            {theme === "shelf" && !gt.label.includes("Tag") && (
              <rect
                x={x1 + w * 0.28}
                y={y1 - 4}
                width={w * 0.44}
                height={7}
                rx="2"
                fill={gt.color}
                fillOpacity={0.35}
              />
            )}
            {gt.is_defect && (
              <path
                d={`M ${x1 + 6} ${y1 + 6} L ${x2 - 6} ${y2 - 6} M ${x2 - 6} ${y1 + 6} L ${x1 + 6} ${y2 - 6}`}
                stroke={gt.color}
                strokeOpacity={0.5}
                strokeWidth="1.4"
              />
            )}
          </g>
        );
      })}
    </g>
  );
}

export const VisionQaTab: React.FC<VisionQaTabProps> = ({
  scenes,
  sceneId,
  onSceneChange,
  fusionMethod,
  onFusionChange,
  tileGrid,
  onTileGridChange,
  iouThreshold,
  onIouChange,
  confThreshold,
  onConfChange,
  data,
  loading,
}) => {
  const [showTiles, setShowTiles] = useState(true);
  const [showRaw, setShowRaw] = useState(true);
  const [showFused, setShowFused] = useState(true);
  const [showGt, setShowGt] = useState(false);
  const [selectedBox, setSelectedBox] = useState<DetectionBox | null>(null);

  const metrics = data?.metrics;

  return (
    <div className="tab-stack">
      {/* Control Deck */}
      <section className="panel control-panel">
        <div className="control-header">
          <div>
            <div className="eyebrow">
              <ScanSearch size={14} /> SAHI Tiled Inference &amp; Multi-Tile Box Fusion
            </div>
            <h2>Retail Shelf &amp; Factory Vision QA Inspector</h2>
          </div>
          <div className="pill-row">
            {scenes.map((s) => (
              <button
                key={s.id}
                type="button"
                className={`pill-btn ${sceneId === s.id ? "active" : ""}`}
                onClick={() => {
                  setSelectedBox(null);
                  onSceneChange(s.id);
                }}
              >
                <span>{s.name}</span>
                <span className="pill-count mono">{s.object_count}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="controls-grid">
          <div className="control-card">
            <label className="control-label">
              <Sparkles size={13} /> Fusion Algorithm
            </label>
            <div className="segmented">
              <button
                type="button"
                className={fusionMethod === "wbf" ? "active" : ""}
                onClick={() => onFusionChange("wbf")}
              >
                WBF (Weighted Fusion)
              </button>
              <button
                type="button"
                className={fusionMethod === "nms" ? "active" : ""}
                onClick={() => onFusionChange("nms")}
              >
                Greedy NMS
              </button>
            </div>
          </div>

          <div className="control-card">
            <label className="control-label">
              <Grid2x2 size={13} /> SAHI Slice Grid
            </label>
            <div className="segmented">
              {(["1x1", "2x2", "3x2"] as const).map((grid) => (
                <button
                  key={grid}
                  type="button"
                  className={tileGrid === grid ? "active" : ""}
                  onClick={() => onTileGridChange(grid)}
                >
                  {grid === "1x1" ? "1x1 Full" : `${grid} SAHI`}
                </button>
              ))}
            </div>
          </div>

          <div className="control-card">
            <div className="slider-head">
              <label className="control-label">
                <SlidersHorizontal size={13} /> IoU Merge Threshold
              </label>
              <span className="mono value-tag">{iouThreshold.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.25}
              max={0.8}
              step={0.05}
              value={iouThreshold}
              onChange={(e) => onIouChange(parseFloat(e.target.value))}
              aria-label="IoU Merge Threshold"
            />
          </div>

          <div className="control-card">
            <div className="slider-head">
              <label className="control-label">
                <SlidersHorizontal size={13} /> Confidence Gate
              </label>
              <span className="mono value-tag">{confThreshold.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.2}
              max={0.85}
              step={0.05}
              value={confThreshold}
              onChange={(e) => onConfChange(parseFloat(e.target.value))}
              aria-label="Confidence Threshold"
            />
          </div>
        </div>
      </section>

      {/* KPI Row */}
      {metrics && data && (
        <section className="kpi-grid kpi-grid-5">
          <div className="kpi-card accent-teal">
            <span className="kpi-label">mAP@0.5</span>
            <span className="kpi-value mono">{(metrics.map_50 * 100).toFixed(1)}%</span>
            <span className="kpi-sub">Mean IoU {(metrics.mean_iou * 100).toFixed(1)}%</span>
          </div>
          <div className="kpi-card accent-cyan">
            <span className="kpi-label">Precision / Recall</span>
            <span className="kpi-value mono">
              {(metrics.precision * 100).toFixed(0)}% / {(metrics.recall * 100).toFixed(0)}%
            </span>
            <span className="kpi-sub">
              TP {metrics.true_positives} · FP {metrics.false_positives} · FN {metrics.false_negatives}
            </span>
          </div>
          <div className="kpi-card accent-amber">
            <span className="kpi-label">F1 Score</span>
            <span className="kpi-value mono">{(metrics.f1 * 100).toFixed(1)}%</span>
            <span className="kpi-sub">{data.fusion_method.toUpperCase()} · {data.tile_grid} slices</span>
          </div>
          <div className="kpi-card">
            <span className="kpi-label">Duplicate Reduction</span>
            <span className="kpi-value mono">-{metrics.duplicate_reduction_pct.toFixed(0)}%</span>
            <span className="kpi-sub">
              {metrics.raw_box_count} raw → {metrics.fused_box_count} fused
            </span>
          </div>
          <div className="kpi-card">
            <span className="kpi-label">Pipeline Latency</span>
            <span className="kpi-value mono">{data.latency_ms.total_ms.toFixed(1)} ms</span>
            <span className="kpi-sub">
              Tiles {data.latency_ms.tile_inference_ms}ms · Fusion {data.latency_ms.fusion_ms}ms
            </span>
          </div>
        </section>
      )}

      {/* Main Split: Canvas + Inspection / Audit */}
      <div className="workspace-split vision-split">
        <section className="panel canvas-panel">
          <div className="panel-head">
            <div>
              <h3>{data?.scene_name || "Loading scene..."}</h3>
              <p className="panel-sub">{data?.description}</p>
            </div>
            <div className="layer-toggles">
              <button
                type="button"
                className={`mini-toggle ${showTiles ? "on" : ""}`}
                onClick={() => setShowTiles((v) => !v)}
              >
                <Grid2x2 size={12} /> Tiles
              </button>
              <button
                type="button"
                className={`mini-toggle ${showRaw ? "on" : ""}`}
                onClick={() => setShowRaw((v) => !v)}
              >
                <Layers size={12} /> Raw ({data?.raw_tile_boxes.length ?? 0})
              </button>
              <button
                type="button"
                className={`mini-toggle ${showFused ? "on" : ""}`}
                onClick={() => setShowFused((v) => !v)}
              >
                <Eye size={12} /> Fused ({data?.fused_boxes.length ?? 0})
              </button>
              <button
                type="button"
                className={`mini-toggle ${showGt ? "on" : ""}`}
                onClick={() => setShowGt((v) => !v)}
              >
                GT
              </button>
            </div>
          </div>

          <div className={`svg-stage ${loading ? "is-loading" : ""}`}>
            {data && (
              <svg
                viewBox={`0 0 ${data.canvas_width} ${data.canvas_height}`}
                className="vision-svg"
                role="img"
                aria-label={`${data.scene_name} object detection canvas`}
              >
                <SceneBackdrop theme={data.background_theme} objects={data.ground_truth} />

                {/* SAHI Tile Grid Overlay */}
                {showTiles &&
                  data.tiles.map((tile) => {
                    const [x1, y1, x2, y2] = tile.bbox;
                    return (
                      <g key={tile.tile_id}>
                        <rect
                          x={x1 + 1}
                          y={y1 + 1}
                          width={x2 - x1 - 2}
                          height={y2 - y1 - 2}
                          fill="none"
                          stroke="rgba(56,189,248,0.34)"
                          strokeWidth="1.2"
                          strokeDasharray="6 4"
                        />
                        <rect x={x1 + 5} y={y1 + 5} width="26" height="15" rx="3" fill="rgba(13,20,32,0.82)" />
                        <text
                          x={x1 + 18}
                          y={y1 + 15.5}
                          textAnchor="middle"
                          fontSize="9"
                          className="mono"
                          fill="#38bdf8"
                        >
                          {tile.tile_id}
                        </text>
                      </g>
                    );
                  })}

                {/* Raw per-tile candidate boxes */}
                {showRaw &&
                  data.raw_tile_boxes.map((box) => {
                    const [x1, y1, x2, y2] = box.bbox;
                    return (
                      <rect
                        key={box.id}
                        x={x1}
                        y={y1}
                        width={Math.max(2, x2 - x1)}
                        height={Math.max(2, y2 - y1)}
                        fill="none"
                        stroke={box.color}
                        strokeOpacity="0.34"
                        strokeWidth="1"
                        strokeDasharray="3 2"
                      />
                    );
                  })}

                {/* Optional Ground Truth Outline */}
                {showGt &&
                  data.ground_truth.map((gt) => {
                    const [x1, y1, x2, y2] = gt.bbox;
                    return (
                      <rect
                        key={`gt-box-${gt.id}`}
                        x={x1}
                        y={y1}
                        width={x2 - x1}
                        height={y2 - y1}
                        fill="none"
                        stroke="#e2e8f0"
                        strokeWidth="1.5"
                        strokeDasharray="2 2"
                      />
                    );
                  })}

                {/* Fused WBF / NMS Detection Boxes with collision-free label tags */}
                {showFused &&
                  (() => {
                    const placedLabels: Array<[number, number, number, number]> = [];
                    const overlapsAny = (r: [number, number, number, number]) =>
                      placedLabels.some(
                        (p) => !(r[2] + 2 < p[0] || r[0] > p[2] + 2 || r[3] + 2 < p[1] || r[1] > p[3] + 2)
                      );

                    return data.fused_boxes.map((box) => {
                      const [x1, y1, x2, y2] = box.bbox;
                      const isSelected = selectedBox?.id === box.id;
                      const strokeColor = box.is_tp ? box.color : "#f43f5e";
                      const shortName = box.label.split(" ")[0].slice(0, 8);
                      const tagText = `${shortName} ${(box.confidence * 100).toFixed(0)}%`;
                      const tagW = Math.max(52, tagText.length * 5.2 + 8);
                      const tagH = 14;
                      const tagX = Math.max(4, Math.min(x1, data.canvas_width - tagW - 4));

                      const candidateYs = [
                        y1 - tagH - 2,
                        y2 + 3,
                        y1 - tagH * 2 - 4,
                        y2 + tagH + 5,
                        y1 + 2,
                      ].filter((cy) => cy >= 3 && cy + tagH <= data.canvas_height - 3);

                      let tagY = candidateYs[0] ?? 4;
                      for (const cy of candidateYs) {
                        const rect: [number, number, number, number] = [tagX, cy, tagX + tagW, cy + tagH];
                        if (!overlapsAny(rect)) {
                          tagY = cy;
                          break;
                        }
                      }
                      placedLabels.push([tagX, tagY, tagX + tagW, tagY + tagH]);

                      return (
                        <g
                          key={box.id}
                          className="det-box-group"
                          onClick={() => setSelectedBox(box)}
                        >
                          <title>
                            {`${box.label} (${box.sku_code}) — ${(box.confidence * 100).toFixed(1)}% · ${
                              box.is_tp ? "TP" : "FP"
                            }`}
                          </title>
                          <rect
                            x={x1}
                            y={y1}
                            width={Math.max(4, x2 - x1)}
                            height={Math.max(4, y2 - y1)}
                            rx="3"
                            fill={strokeColor}
                            fillOpacity={isSelected ? 0.24 : 0.08}
                            stroke={strokeColor}
                            strokeWidth={isSelected ? 2.6 : 1.9}
                          />
                          <rect
                            x={tagX}
                            y={tagY}
                            width={tagW}
                            height={tagH}
                            rx="3"
                            fill="rgba(7,11,17,0.92)"
                            stroke={strokeColor}
                            strokeWidth="0.9"
                          />
                          <text
                            x={tagX + 4}
                            y={tagY + 10}
                            fontSize="8.3"
                            className="mono"
                            fill="#f8fafc"
                          >
                            {tagText}
                          </text>
                        </g>
                      );
                    });
                  })()}
              </svg>
            )}
          </div>

          <div className="canvas-footer">
            <div className="legend-row">
              <span className="legend-item">
                <i className="swatch swatch-dashed" /> SAHI Overlapping Tiles
              </span>
              <span className="legend-item">
                <i className="swatch swatch-teal" /> Fused True Positive
              </span>
              <span className="legend-item">
                <i className="swatch swatch-rose" /> False Positive (Tune Conf Gate)
              </span>
            </div>
            {selectedBox && (
              <div className="inspector-chip mono">
                <strong>{selectedBox.label}</strong> ({selectedBox.sku_code}) · conf{" "}
                {(selectedBox.confidence * 100).toFixed(1)}% · cluster {selectedBox.cluster_size} · IoU{" "}
                {selectedBox.iou_with_gt.toFixed(2)} · {selectedBox.is_tp ? "TP" : "FP"}
              </div>
            )}
          </div>
        </section>

        {/* SKU / Defect QA Audit Table */}
        <section className="panel audit-panel">
          <div className="panel-head">
            <div>
              <h3>Automated SKU &amp; Defect Audit</h3>
              <p className="panel-sub">Real-time planogram count reconciliation &amp; invoice valuation</p>
            </div>
            {metrics && (
              <div className="invoice-pill mono">
                Total ${metrics.audit_total_usd.toFixed(2)}
              </div>
            )}
          </div>

          <div className="audit-list">
            {data?.sku_audit.map((row) => (
              <div key={row.sku_code + row.label} className="audit-card">
                <div className="audit-card-top">
                  <div className="audit-title-group">
                    <span className="color-dot" style={{ background: row.color }} />
                    <div>
                      <div className="audit-name">{row.label}</div>
                      <div className="audit-code mono">
                        {row.sku_code} {row.is_defect ? "· DEFECT" : "· SKU"}
                      </div>
                    </div>
                  </div>
                  <span
                    className={`status-badge mono ${
                      row.delta === 0 ? "badge-ok" : row.delta > 0 ? "badge-warn" : "badge-err"
                    }`}
                  >
                    {row.delta === 0 ? (
                      <>
                        <CheckCircle2 size={11} /> EXACT
                      </>
                    ) : (
                      <>
                        <AlertTriangle size={11} /> {row.delta > 0 ? `+${row.delta}` : row.delta}
                      </>
                    )}
                  </span>
                </div>
                <div className="audit-card-metrics mono">
                  <span>GT: {row.gt_count}</span>
                  <span>Det: {row.detected_count}</span>
                  <span>Conf: {(row.avg_confidence * 100).toFixed(0)}%</span>
                  <span>${row.line_total_usd.toFixed(2)}</span>
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
};

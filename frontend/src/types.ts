export interface SceneMeta {
  id: string;
  name: string;
  category: string;
  description: string;
  object_count: number;
  background_theme: string;
}

export interface RegimeMeta {
  id: string;
  name: string;
  description: string;
  expected_severity: "stable" | "moderate" | "critical";
}

export interface SkuMeta {
  id: string;
  name: string;
  sku_code: string;
  category: string;
  unit_price: number;
  description: string;
}

export interface CatalogResponse {
  scenes: SceneMeta[];
  regimes: RegimeMeta[];
  skus: SkuMeta[];
}

export interface GroundTruthObject {
  id: string;
  label: string;
  sku_code: string;
  category: string;
  unit_price: number;
  is_defect: boolean;
  color: string;
  bbox: [number, number, number, number];
}

export interface TileSlice {
  tile_id: string;
  row: number;
  col: number;
  bbox: [number, number, number, number];
}

export interface DetectionBox {
  id: string;
  label: string;
  sku_code: string;
  confidence: number;
  bbox: [number, number, number, number];
  color: string;
  is_defect: boolean;
  tile_id: string | null;
  cluster_size: number;
  matched_gt_id: string | null;
  iou_with_gt: number;
  is_tp: boolean;
}

export interface SkuAuditRow {
  label: string;
  sku_code: string;
  is_defect: boolean;
  unit_price: number;
  gt_count: number;
  detected_count: number;
  delta: number;
  line_total_usd: number;
  avg_confidence: number;
  color: string;
}

export interface VisionDetectResponse {
  scene_id: string;
  scene_name: string;
  category: string;
  description: string;
  background_theme: string;
  canvas_width: number;
  canvas_height: number;
  fusion_method: "wbf" | "nms";
  tile_grid: "1x1" | "2x2" | "3x2";
  iou_threshold: number;
  conf_threshold: number;
  tiles: TileSlice[];
  ground_truth: GroundTruthObject[];
  raw_tile_boxes: DetectionBox[];
  fused_boxes: DetectionBox[];
  metrics: {
    map_50: number;
    precision: number;
    recall: number;
    f1: number;
    mean_iou: number;
    true_positives: number;
    false_positives: number;
    false_negatives: number;
    ground_truth_count: number;
    raw_box_count: number;
    fused_box_count: number;
    duplicate_reduction_pct: number;
    audit_total_usd: number;
  };
  latency_ms: {
    tile_inference_ms: number;
    fusion_ms: number;
    total_ms: number;
  };
  sku_audit: SkuAuditRow[];
}

export interface HistogramBin {
  bin_index: number;
  range_label: string;
  low: number;
  high: number;
  reference_pct: number;
  live_pct: number;
  psi_contribution: number;
}

export interface FeatureDriftReport {
  feature: string;
  display_name: string;
  unit: string;
  psi: number;
  ks_statistic: number;
  ks_p_value: number;
  severity: "stable" | "moderate" | "critical";
  ref_mean: number;
  live_mean: number;
  ref_p95: number;
  live_p95: number;
  null_rate_pct: number;
  bins: HistogramBin[];
}

export interface PartitionTelemetry {
  partition_id: string;
  topic: string;
  events_per_sec: number;
  consumer_lag: number;
  p99_window_ms: number;
  null_rate_pct: number;
  watermark_delay_ms: number;
  status: "healthy" | "degraded" | "lagging";
}

export interface DriftAlertPlaybook {
  overall_severity: "stable" | "moderate" | "critical";
  action_code: string;
  headline: string;
  summary: string;
  steps: string[];
}

export interface DriftAnalyzeResponse {
  regime_id: string;
  regime_name: string;
  regime_description: string;
  window_minutes: number;
  traffic_multiplier: number;
  total_events_in_window: number;
  avg_psi: number;
  max_psi: number;
  max_ks: number;
  drifted_feature_count: number;
  partitions: PartitionTelemetry[];
  features: FeatureDriftReport[];
  playbook: DriftAlertPlaybook;
}

export interface ForecastPoint {
  day_index: number;
  date_label: string;
  is_forecast: boolean;
  actual: number | null;
  ensemble: number;
  lower_90: number | null;
  upper_90: number | null;
  holt_winters: number;
  ridge_lag: number;
  gbdt_stumps: number;
  is_anomaly: boolean;
  anomaly_zscore: number | null;
  anomaly_reason: string | null;
}

export interface ModelWeightSummary {
  model_id: string;
  display_name: string;
  weight: number;
  val_mape: number;
  val_rmse: number;
  val_mae: number;
  color: string;
}

export interface RtoRiskFactor {
  name: string;
  score: number;
  detail: string;
}

export interface RtoRiskReport {
  score: number;
  tier: "Low" | "Moderate" | "Elevated";
  recommended_safety_stock: number;
  expected_rto_rate_pct: number;
  action_note: string;
  factors: RtoRiskFactor[];
}

export interface ForecastRunResponse {
  sku_id: string;
  sku_name: string;
  sku_code: string;
  category: string;
  unit_price: number;
  horizon_days: number;
  promo_uplift_pct: number;
  metrics: {
    ensemble_mape: number;
    ensemble_rmse: number;
    ensemble_mae: number;
    forecast_total_units: number;
    forecast_revenue_usd: number;
    anomaly_count: number;
    recommended_safety_stock: number;
  };
  models: ModelWeightSummary[];
  series: ForecastPoint[];
  anomalies: Array<{
    day_index: number;
    date_label: string;
    actual: number;
    expected: number;
    z_score: number;
    reason: string;
  }>;
  rto_risk: RtoRiskReport;
}

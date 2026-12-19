import type {
  CatalogResponse,
  DriftAnalyzeResponse,
  ForecastRunResponse,
  VisionDetectResponse,
} from "./types";

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API ${res.status}: ${text || res.statusText}`);
  }
  return (await res.json()) as T;
}

export function fetchCatalog(): Promise<CatalogResponse> {
  return jsonFetch<CatalogResponse>("/api/scenes");
}

export function runVisionDetect(payload: {
  scene_id: string;
  fusion_method: "wbf" | "nms";
  tile_grid: "1x1" | "2x2" | "3x2";
  iou_threshold: number;
  conf_threshold: number;
}): Promise<VisionDetectResponse> {
  return jsonFetch<VisionDetectResponse>("/api/vision/detect", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function runDriftAnalyze(payload: {
  regime_id: string;
  window_minutes: 5 | 15;
  traffic_multiplier: number;
}): Promise<DriftAnalyzeResponse> {
  return jsonFetch<DriftAnalyzeResponse>("/api/drift/analyze", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function runDemandForecast(payload: {
  sku_id: string;
  horizon_days: number;
  promo_uplift_pct: number;
}): Promise<ForecastRunResponse> {
  return jsonFetch<ForecastRunResponse>("/api/forecast/run", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

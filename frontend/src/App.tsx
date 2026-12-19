import React, { useEffect, useState } from "react";
import { Activity, Cpu, Radar, ScanSearch, TrendingUp } from "lucide-react";
import { fetchCatalog, runDemandForecast, runDriftAnalyze, runVisionDetect } from "./api";
import { DemandForecastTab } from "./components/DemandForecastTab";
import { StreamingDriftTab } from "./components/StreamingDriftTab";
import { VisionQaTab } from "./components/VisionQaTab";
import type {
  CatalogResponse,
  DriftAnalyzeResponse,
  ForecastRunResponse,
  VisionDetectResponse,
} from "./types";

type TabId = "vision" | "drift" | "forecast";

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>("vision");
  const [catalog, setCatalog] = useState<CatalogResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Vision QA state
  const [sceneId, setSceneId] = useState("supermarket_beverage_aisle");
  const [fusionMethod, setFusionMethod] = useState<"wbf" | "nms">("wbf");
  const [tileGrid, setTileGrid] = useState<"1x1" | "2x2" | "3x2">("3x2");
  const [iouThreshold, setIouThreshold] = useState(0.5);
  const [confThreshold, setConfThreshold] = useState(0.45);
  const [visionData, setVisionData] = useState<VisionDetectResponse | null>(null);
  const [visionLoading, setVisionLoading] = useState(false);

  // Drift Monitor state
  const [regimeId, setRegimeId] = useState("flash_sale_shift");
  const [windowMinutes, setWindowMinutes] = useState<5 | 15>(5);
  const [trafficMultiplier, setTrafficMultiplier] = useState(1.0);
  const [driftData, setDriftData] = useState<DriftAnalyzeResponse | null>(null);
  const [driftLoading, setDriftLoading] = useState(false);

  // Demand Forecaster state
  const [skuId, setSkuId] = useState("velvet_sofa");
  const [horizonDays, setHorizonDays] = useState(14);
  const [promoUpliftPct, setPromoUpliftPct] = useState(10);
  const [forecastData, setForecastData] = useState<ForecastRunResponse | null>(null);
  const [forecastLoading, setForecastLoading] = useState(false);

  useEffect(() => {
    let cancelled = false;
    fetchCatalog()
      .then((res) => {
        if (!cancelled) setCatalog(res);
      })
      .catch((err) => {
        if (!cancelled) setErrorMsg(String(err));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    setVisionLoading(true);
    runVisionDetect({
      scene_id: sceneId,
      fusion_method: fusionMethod,
      tile_grid: tileGrid,
      iou_threshold: iouThreshold,
      conf_threshold: confThreshold,
    })
      .then((res) => {
        if (!cancelled) {
          setVisionData(res);
          setErrorMsg(null);
        }
      })
      .catch((err) => {
        if (!cancelled) setErrorMsg(String(err));
      })
      .finally(() => {
        if (!cancelled) setVisionLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [sceneId, fusionMethod, tileGrid, iouThreshold, confThreshold]);

  useEffect(() => {
    let cancelled = false;
    setDriftLoading(true);
    runDriftAnalyze({
      regime_id: regimeId,
      window_minutes: windowMinutes,
      traffic_multiplier: trafficMultiplier,
    })
      .then((res) => {
        if (!cancelled) {
          setDriftData(res);
          setErrorMsg(null);
        }
      })
      .catch((err) => {
        if (!cancelled) setErrorMsg(String(err));
      })
      .finally(() => {
        if (!cancelled) setDriftLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [regimeId, windowMinutes, trafficMultiplier]);

  useEffect(() => {
    let cancelled = false;
    setForecastLoading(true);
    runDemandForecast({
      sku_id: skuId,
      horizon_days: horizonDays,
      promo_uplift_pct: promoUpliftPct,
    })
      .then((res) => {
        if (!cancelled) {
          setForecastData(res);
          setErrorMsg(null);
        }
      })
      .catch((err) => {
        if (!cancelled) setErrorMsg(String(err));
      })
      .finally(() => {
        if (!cancelled) setForecastLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [skuId, horizonDays, promoUpliftPct]);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-left">
          <div className="brand-mark" aria-hidden="true">
            <Radar size={21} />
          </div>
          <div className="brand-copy">
            <div className="brand-title-row">
              <h1>VisionOps &amp; Streaming ML Control Plane</h1>
              <span className="env-pill mono">
                <Cpu size={11} /> APPLIED ML · FASTAPI ENGINE
              </span>
            </div>
            <p className="brand-subtitle">
              SAHI Tiled Vision QA (NMS/WBF) · Kafka Partitioned PSI/KS Drift Monitor · ERP 3-Model Demand Ensemble
            </p>
          </div>
        </div>

        <nav className="tab-nav" aria-label="Control Plane Modules">
          <button
            type="button"
            className={`tab-btn ${activeTab === "vision" ? "active" : ""}`}
            onClick={() => setActiveTab("vision")}
          >
            <ScanSearch size={15} />
            <span>VisionQA SAHI</span>
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "drift" ? "active" : ""}`}
            onClick={() => setActiveTab("drift")}
          >
            <Activity size={15} />
            <span>Streaming Drift</span>
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "forecast" ? "active" : ""}`}
            onClick={() => setActiveTab("forecast")}
          >
            <TrendingUp size={15} />
            <span>ERP Forecaster</span>
          </button>
        </nav>
      </header>

      {errorMsg && (
        <div className="error-banner mono" role="alert">
          API Warning: {errorMsg}
        </div>
      )}

      <main className="main-content">
        {activeTab === "vision" && (
          <VisionQaTab
            scenes={catalog?.scenes ?? []}
            sceneId={sceneId}
            onSceneChange={setSceneId}
            fusionMethod={fusionMethod}
            onFusionChange={setFusionMethod}
            tileGrid={tileGrid}
            onTileGridChange={setTileGrid}
            iouThreshold={iouThreshold}
            onIouChange={setIouThreshold}
            confThreshold={confThreshold}
            onConfChange={setConfThreshold}
            data={visionData}
            loading={visionLoading}
          />
        )}

        {activeTab === "drift" && (
          <StreamingDriftTab
            regimes={catalog?.regimes ?? []}
            regimeId={regimeId}
            onRegimeChange={setRegimeId}
            windowMinutes={windowMinutes}
            onWindowChange={setWindowMinutes}
            trafficMultiplier={trafficMultiplier}
            onTrafficChange={setTrafficMultiplier}
            data={driftData}
            loading={driftLoading}
          />
        )}

        {activeTab === "forecast" && (
          <DemandForecastTab
            skus={catalog?.skus ?? []}
            skuId={skuId}
            onSkuChange={setSkuId}
            horizonDays={horizonDays}
            onHorizonChange={setHorizonDays}
            promoUpliftPct={promoUpliftPct}
            onPromoChange={setPromoUpliftPct}
            data={forecastData}
            loading={forecastLoading}
          />
        )}
      </main>

      <footer className="app-footer">
        <span>Built by Krishna Bairagi · Pure-Python Applied ML &amp; MLOps Control Plane</span>
        <span className="mono">WBF/NMS · 10-Bin PSI &amp; 2-Sample KS · Holt-Winters + Ridge + GBDT</span>
      </footer>
    </div>
  );
}

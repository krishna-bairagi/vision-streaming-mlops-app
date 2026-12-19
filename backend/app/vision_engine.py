"""Pure-Python SAHI tiled retail/QA object detection, IoU, NMS, WBF fusion, and mAP@0.5 evaluation."""

from __future__ import annotations

import math
import random
from collections import defaultdict

from app.models import (
    DetectionBox,
    GroundTruthObject,
    SceneMeta,
    SkuAuditRow,
    TileSlice,
    VisionDetectRequest,
    VisionDetectResponse,
)

CANVAS_W = 640
CANVAS_H = 400


def _build_scenes() -> dict[str, dict]:
    return {
        "supermarket_beverage_aisle": {
            "id": "supermarket_beverage_aisle",
            "name": "Supermarket Beverage Aisle",
            "category": "Retail Planogram & Auto-Billing",
            "description": "3-tier retail beverage chiller with overlapping bottles, cans, and cartons for SAHI planogram compliance & SKU invoice counting.",
            "background_theme": "shelf",
            "ground_truth": [
                # Top shelf (y: 42..126)
                GroundTruthObject(id="gt-1", label="Sparkling Water", sku_code="BEV-330-SPK", category="Can", unit_price=2.40, is_defect=False, color="#38bdf8", bbox=[52, 52, 102, 124]),
                GroundTruthObject(id="gt-2", label="Sparkling Water", sku_code="BEV-330-SPK", category="Can", unit_price=2.40, is_defect=False, color="#38bdf8", bbox=[112, 52, 162, 124]),
                GroundTruthObject(id="gt-3", label="Cold Brew Can", sku_code="BEV-250-CBR", category="Can", unit_price=4.25, is_defect=False, color="#f59e0b", bbox=[210, 56, 254, 124]),
                GroundTruthObject(id="gt-4", label="Cold Brew Can", sku_code="BEV-250-CBR", category="Can", unit_price=4.25, is_defect=False, color="#f59e0b", bbox=[264, 56, 308, 124]),
                GroundTruthObject(id="gt-5", label="Matcha Tonic", sku_code="BEV-200-MTC", category="Mini Bottle", unit_price=3.90, is_defect=False, color="#14b8a6", bbox=[404, 68, 438, 124]),
                GroundTruthObject(id="gt-6", label="Matcha Tonic", sku_code="BEV-200-MTC", category="Mini Bottle", unit_price=3.90, is_defect=False, color="#14b8a6", bbox=[448, 68, 482, 124]),
                GroundTruthObject(id="gt-7", label="Price Tag", sku_code="TAG-PROMO", category="Small Tag", unit_price=0.0, is_defect=False, color="#a78bfa", bbox=[524, 96, 568, 122]),
                # Middle shelf (y: 168..252)
                GroundTruthObject(id="gt-8", label="Oat Milk Carton", sku_code="BEV-1L-OAT", category="Carton", unit_price=5.50, is_defect=False, color="#10b981", bbox=[68, 168, 134, 250]),
                GroundTruthObject(id="gt-9", label="Oat Milk Carton", sku_code="BEV-1L-OAT", category="Carton", unit_price=5.50, is_defect=False, color="#10b981", bbox=[146, 168, 212, 250]),
                GroundTruthObject(id="gt-10", label="Electrolyte Bottle", sku_code="BEV-500-ELC", category="Bottle", unit_price=3.20, is_defect=False, color="#fb923c", bbox=[316, 166, 368, 250]),
                GroundTruthObject(id="gt-11", label="Electrolyte Bottle", sku_code="BEV-500-ELC", category="Bottle", unit_price=3.20, is_defect=False, color="#fb923c", bbox=[378, 166, 430, 250]),
                # Bottom shelf (y: 288..372)
                GroundTruthObject(id="gt-12", label="Cold Brew Can", sku_code="BEV-250-CBR", category="Can", unit_price=4.25, is_defect=False, color="#f59e0b", bbox=[180, 298, 224, 366]),
                GroundTruthObject(id="gt-13", label="Matcha Tonic", sku_code="BEV-200-MTC", category="Mini Bottle", unit_price=3.90, is_defect=False, color="#14b8a6", bbox=[492, 308, 526, 366]),
            ],
        },
        "apparel_defect_qa": {
            "id": "apparel_defect_qa",
            "name": "Apparel Defect QA Line",
            "category": "Factory Conveyor Vision QA",
            "description": "High-speed garment conveyor inspection detecting micro stitch skips, fabric snags, color bleed, and misaligned buttons.",
            "background_theme": "conveyor",
            "ground_truth": [
                GroundTruthObject(id="gt-a1", label="Stitch Skip", sku_code="DEF-ST-01", category="Micro Defect", unit_price=18.50, is_defect=True, color="#f43f5e", bbox=[96, 84, 136, 114]),
                GroundTruthObject(id="gt-a2", label="Fabric Snag", sku_code="DEF-SN-02", category="Surface Defect", unit_price=24.00, is_defect=True, color="#f59e0b", bbox=[214, 118, 264, 160]),
                GroundTruthObject(id="gt-a3", label="Button Misalign", sku_code="DEF-BT-03", category="Trim Defect", unit_price=12.00, is_defect=True, color="#fb923c", bbox=[310, 96, 344, 128]),
                GroundTruthObject(id="gt-a4", label="Color Bleed", sku_code="DEF-CB-04", category="Dye Defect", unit_price=32.00, is_defect=True, color="#c084fc", bbox=[422, 86, 496, 146]),
                GroundTruthObject(id="gt-a5", label="Stitch Skip", sku_code="DEF-ST-01", category="Micro Defect", unit_price=18.50, is_defect=True, color="#f43f5e", bbox=[164, 248, 206, 278]),
                GroundTruthObject(id="gt-a6", label="Loose Thread", sku_code="DEF-LT-05", category="Micro Defect", unit_price=9.50, is_defect=True, color="#38bdf8", bbox=[288, 232, 326, 266]),
                GroundTruthObject(id="gt-a7", label="Fabric Snag", sku_code="DEF-SN-02", category="Surface Defect", unit_price=24.00, is_defect=True, color="#f59e0b", bbox=[442, 234, 494, 278]),
                GroundTruthObject(id="gt-a8", label="QC Pass Tag", sku_code="TAG-QC-OK", category="Label", unit_price=0.0, is_defect=False, color="#14b8a6", bbox=[524, 178, 578, 224]),
                GroundTruthObject(id="gt-a9", label="Loose Thread", sku_code="DEF-LT-05", category="Micro Defect", unit_price=9.50, is_defect=True, color="#38bdf8", bbox=[84, 294, 120, 324]),
                GroundTruthObject(id="gt-a10", label="Button Misalign", sku_code="DEF-BT-03", category="Trim Defect", unit_price=12.00, is_defect=True, color="#fb923c", bbox=[356, 304, 392, 336]),
            ],
        },
        "electronics_warehouse_rack": {
            "id": "electronics_warehouse_rack",
            "name": "Electronics Warehouse Rack",
            "category": "Pallet Inventory & Damage Audit",
            "description": "Multi-bay fulfillment rack monitoring GPU devkits, SSD bulk trays, Li-Ion hazard stickers, and crushed carton corners.",
            "background_theme": "rack",
            "ground_truth": [
                GroundTruthObject(id="gt-e1", label="GPU DevKit Box", sku_code="ELC-GPU-09", category="Carton", unit_price=499.00, is_defect=False, color="#14b8a6", bbox=[54, 62, 162, 148]),
                GroundTruthObject(id="gt-e2", label="GPU DevKit Box", sku_code="ELC-GPU-09", category="Carton", unit_price=499.00, is_defect=False, color="#14b8a6", bbox=[176, 62, 284, 148]),
                GroundTruthObject(id="gt-e3", label="Li-Ion Label", sku_code="HAZ-LI-01", category="Small Label", unit_price=0.0, is_defect=False, color="#f59e0b", bbox=[124, 114, 156, 142]),
                GroundTruthObject(id="gt-e4", label="SSD Bulk Tray", sku_code="ELC-SSD-24", category="Tray", unit_price=289.00, is_defect=False, color="#38bdf8", bbox=[346, 70, 464, 148]),
                GroundTruthObject(id="gt-e5", label="Damaged Corner", sku_code="DMG-CRN-01", category="Damage Defect", unit_price=120.00, is_defect=True, color="#f43f5e", bbox=[436, 70, 474, 104]),
                GroundTruthObject(id="gt-e6", label="SSD Bulk Tray", sku_code="ELC-SSD-24", category="Tray", unit_price=289.00, is_defect=False, color="#38bdf8", bbox=[488, 70, 594, 148]),
                GroundTruthObject(id="gt-e7", label="GPU DevKit Box", sku_code="ELC-GPU-09", category="Carton", unit_price=499.00, is_defect=False, color="#14b8a6", bbox=[68, 224, 180, 314]),
                GroundTruthObject(id="gt-e8", label="Barcode Skew", sku_code="DEF-BAR-02", category="Scan Defect", unit_price=15.00, is_defect=True, color="#fb923c", bbox=[136, 276, 174, 304]),
                GroundTruthObject(id="gt-e9", label="SSD Bulk Tray", sku_code="ELC-SSD-24", category="Tray", unit_price=289.00, is_defect=False, color="#38bdf8", bbox=[236, 232, 356, 314]),
                GroundTruthObject(id="gt-e10", label="Li-Ion Label", sku_code="HAZ-LI-01", category="Small Label", unit_price=0.0, is_defect=False, color="#f59e0b", bbox=[316, 278, 348, 306]),
                GroundTruthObject(id="gt-e11", label="Damaged Corner", sku_code="DMG-CRN-01", category="Damage Defect", unit_price=120.00, is_defect=True, color="#f43f5e", bbox=[444, 224, 488, 264]),
            ],
        },
        "pharmacy_blister_audit": {
            "id": "pharmacy_blister_audit",
            "name": "Pharmacy Blister Pack Audit",
            "category": "High-Density Small-Object QA",
            "description": "Precision blister foil verification where tiny missing tablets, cracked seals, and lot stamps require SAHI overlapping slices.",
            "background_theme": "blister",
            "ground_truth": [
                GroundTruthObject(id="gt-p1", label="Intact Capsule", sku_code="PHR-CAP-OK", category="Capsule", unit_price=1.10, is_defect=False, color="#14b8a6", bbox=[84, 78, 128, 114]),
                GroundTruthObject(id="gt-p2", label="Intact Capsule", sku_code="PHR-CAP-OK", category="Capsule", unit_price=1.10, is_defect=False, color="#14b8a6", bbox=[158, 78, 202, 114]),
                GroundTruthObject(id="gt-p3", label="Cracked Foil", sku_code="DEF-FOIL-01", category="Micro Defect", unit_price=14.00, is_defect=True, color="#f43f5e", bbox=[234, 78, 274, 112]),
                GroundTruthObject(id="gt-p4", label="Intact Capsule", sku_code="PHR-CAP-OK", category="Capsule", unit_price=1.10, is_defect=False, color="#14b8a6", bbox=[366, 78, 410, 114]),
                GroundTruthObject(id="gt-p5", label="Missing Tablet", sku_code="DEF-MISS-02", category="Critical Defect", unit_price=22.00, is_defect=True, color="#f59e0b", bbox=[440, 78, 482, 114]),
                GroundTruthObject(id="gt-p6", label="Intact Capsule", sku_code="PHR-CAP-OK", category="Capsule", unit_price=1.10, is_defect=False, color="#14b8a6", bbox=[514, 78, 558, 114]),
                GroundTruthObject(id="gt-p7", label="Intact Capsule", sku_code="PHR-CAP-OK", category="Capsule", unit_price=1.10, is_defect=False, color="#14b8a6", bbox=[84, 180, 128, 216]),
                GroundTruthObject(id="gt-p8", label="Missing Tablet", sku_code="DEF-MISS-02", category="Critical Defect", unit_price=22.00, is_defect=True, color="#f59e0b", bbox=[158, 180, 200, 216]),
                GroundTruthObject(id="gt-p9", label="Intact Capsule", sku_code="PHR-CAP-OK", category="Capsule", unit_price=1.10, is_defect=False, color="#14b8a6", bbox=[232, 180, 276, 216]),
                GroundTruthObject(id="gt-p10", label="Intact Capsule", sku_code="PHR-CAP-OK", category="Capsule", unit_price=1.10, is_defect=False, color="#14b8a6", bbox=[366, 180, 410, 216]),
                GroundTruthObject(id="gt-p11", label="Seal Tear", sku_code="DEF-TEAR-03", category="Micro Defect", unit_price=16.50, is_defect=True, color="#fb7185", bbox=[442, 182, 480, 212]),
                GroundTruthObject(id="gt-p12", label="Intact Capsule", sku_code="PHR-CAP-OK", category="Capsule", unit_price=1.10, is_defect=False, color="#14b8a6", bbox=[514, 180, 558, 216]),
                GroundTruthObject(id="gt-p13", label="Lot Stamp", sku_code="TAG-LOT-99", category="Micro Print", unit_price=0.0, is_defect=False, color="#38bdf8", bbox=[114, 294, 198, 324]),
                GroundTruthObject(id="gt-p14", label="Lot Stamp", sku_code="TAG-LOT-99", category="Micro Print", unit_price=0.0, is_defect=False, color="#38bdf8", bbox=[402, 294, 486, 324]),
            ],
        },
    }


SCENES = _build_scenes()


def list_scene_meta() -> list[SceneMeta]:
    return [
        SceneMeta(
            id=s["id"],
            name=s["name"],
            category=s["category"],
            description=s["description"],
            object_count=len(s["ground_truth"]),
            background_theme=s["background_theme"],
        )
        for s in SCENES.values()
    ]


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    """Compute exact Intersection-over-Union (IoU) between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def _intersection_ratio(inner: list[float], outer: list[float]) -> float:
    ix1 = max(inner[0], outer[0])
    iy1 = max(inner[1], outer[1])
    ix2 = min(inner[2], outer[2])
    iy2 = min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area


def generate_sahi_tiles(tile_grid: str) -> list[TileSlice]:
    """Generate SAHI overlapping slice tiles covering 640x400 canvas."""
    if tile_grid == "1x1":
        return [TileSlice(tile_id="T0", row=0, col=0, bbox=[0.0, 0.0, float(CANVAS_W), float(CANVAS_H)])]

    cols, rows = (2, 2) if tile_grid == "2x2" else (3, 2)
    overlap_x = 0.22 if cols == 3 else 0.20
    overlap_y = 0.22

    tile_w = CANVAS_W / (cols - (cols - 1) * overlap_x)
    tile_h = CANVAS_H / (rows - (rows - 1) * overlap_y)
    stride_x = tile_w * (1.0 - overlap_x)
    stride_y = tile_h * (1.0 - overlap_y)

    tiles: list[TileSlice] = []
    idx = 0
    for r in range(rows):
        for c in range(cols):
            x1 = min(c * stride_x, CANVAS_W - tile_w)
            y1 = min(r * stride_y, CANVAS_H - tile_h)
            x2 = min(float(CANVAS_W), x1 + tile_w)
            y2 = min(float(CANVAS_H), y1 + tile_h)
            tiles.append(
                TileSlice(
                    tile_id=f"T{idx}",
                    row=r,
                    col=c,
                    bbox=[round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                )
            )
            idx += 1
    return tiles


def _generate_raw_tile_detections(
    scene: dict,
    tiles: list[TileSlice],
    tile_grid: str,
) -> list[DetectionBox]:
    """Deterministically simulate per-tile raw detector proposals before fusion."""
    seed_val = sum(ord(ch) for ch in f"{scene['id']}:{tile_grid}") * 137 + 19
    rng = random.Random(seed_val)
    raw: list[DetectionBox] = []
    det_counter = 0

    zoom_boost = {"1x1": 0.0, "2x2": 0.09, "3x2": 0.14}[tile_grid]
    jitter_scale = {"1x1": 4.2, "2x2": 2.9, "3x2": 2.1}[tile_grid]

    for gt in scene["ground_truth"]:
        gt_w = gt.bbox[2] - gt.bbox[0]
        gt_h = gt.bbox[3] - gt.bbox[1]
        gt_area = gt_w * gt_h
        is_small = gt_area < 1900.0

        for tile in tiles:
            vis = _intersection_ratio(gt.bbox, tile.bbox)
            if vis < 0.34:
                continue

            # Single-pass 1x1 misses very small objects with lower confidence
            if tile_grid == "1x1" and is_small and rng.random() < 0.45:
                continue

            base_conf = 0.78 if not is_small else 0.61
            conf = min(0.98, max(0.28, base_conf + zoom_boost - (1.0 - vis) * 0.22 + rng.uniform(-0.07, 0.06)))

            # Slight coordinate jitter simulating real tile boundary prediction noise
            jx1 = rng.uniform(-jitter_scale, jitter_scale)
            jy1 = rng.uniform(-jitter_scale, jitter_scale)
            jx2 = rng.uniform(-jitter_scale, jitter_scale)
            jy2 = rng.uniform(-jitter_scale, jitter_scale)

            x1 = max(tile.bbox[0], min(CANVAS_W - 8.0, gt.bbox[0] + jx1))
            y1 = max(tile.bbox[1], min(CANVAS_H - 8.0, gt.bbox[1] + jy1))
            x2 = min(tile.bbox[2], max(x1 + 10.0, gt.bbox[2] + jx2))
            y2 = min(tile.bbox[3], max(y1 + 10.0, gt.bbox[3] + jy2))

            det_counter += 1
            raw.append(
                DetectionBox(
                    id=f"raw-{det_counter}",
                    label=gt.label,
                    sku_code=gt.sku_code,
                    confidence=round(conf, 3),
                    bbox=[round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    color=gt.color,
                    is_defect=gt.is_defect,
                    tile_id=tile.tile_id,
                    cluster_size=1,
                )
            )

            # Secondary overlapping proposal (multi-anchor detector duplicate)
            if vis > 0.72 and rng.random() < (0.55 if tile_grid != "1x1" else 0.35):
                det_counter += 1
                conf_dup = max(0.24, conf - rng.uniform(0.06, 0.17))
                dx = rng.uniform(-5.5, 5.5)
                dy = rng.uniform(-4.5, 4.5)
                raw.append(
                    DetectionBox(
                        id=f"raw-{det_counter}",
                        label=gt.label,
                        sku_code=gt.sku_code,
                        confidence=round(conf_dup, 3),
                        bbox=[
                            round(max(2.0, x1 + dx), 1),
                            round(max(2.0, y1 + dy), 1),
                            round(min(CANVAS_W - 2.0, x2 + dx * 0.7), 1),
                            round(min(CANVAS_H - 2.0, y2 + dy * 0.7), 1),
                        ],
                        color=gt.color,
                        is_defect=gt.is_defect,
                        tile_id=tile.tile_id,
                        cluster_size=1,
                    )
                )

    # Add 3 realistic low-to-mid confidence background false positives so conf slider matters
    fp_templates = scene["ground_truth"][:3]
    fp_coords = [
        [28, 340, 74, 378],
        [562, 46, 610, 92],
        [292, 16, 336, 46],
    ]
    for idx, (tpl, coords) in enumerate(zip(fp_templates, fp_coords)):
        det_counter += 1
        fp_conf = round(0.26 + idx * 0.11 + rng.uniform(-0.02, 0.03), 3)
        raw.append(
            DetectionBox(
                id=f"raw-fp-{det_counter}",
                label=tpl.label,
                sku_code=tpl.sku_code,
                confidence=fp_conf,
                bbox=[float(v) for v in coords],
                color=tpl.color,
                is_defect=tpl.is_defect,
                tile_id=tiles[idx % len(tiles)].tile_id,
                cluster_size=1,
            )
        )

    return raw


def run_nms(boxes: list[DetectionBox], iou_threshold: float) -> list[DetectionBox]:
    """Per-class greedy Non-Maximum Suppression (NMS)."""
    by_class: dict[str, list[DetectionBox]] = defaultdict(list)
    for b in boxes:
        by_class[b.label].append(b)

    kept: list[DetectionBox] = []
    fused_idx = 0
    for label in sorted(by_class.keys()):
        candidates = sorted(by_class[label], key=lambda b: b.confidence, reverse=True)
        while candidates:
            best = candidates.pop(0)
            suppressed = 0
            remaining: list[DetectionBox] = []
            for other in candidates:
                if compute_iou(best.bbox, other.bbox) >= iou_threshold:
                    suppressed += 1
                else:
                    remaining.append(other)
            candidates = remaining
            fused_idx += 1
            kept.append(
                best.model_copy(
                    update={
                        "id": f"nms-{fused_idx}",
                        "cluster_size": 1 + suppressed,
                    }
                )
            )
    kept.sort(key=lambda b: b.confidence, reverse=True)
    return kept


def run_wbf(boxes: list[DetectionBox], iou_threshold: float) -> list[DetectionBox]:
    """Pure-Python Weighted Boxes Fusion (Solovyev et al.) per class.

    Clusters boxes with IoU >= iou_threshold against the running confidence-weighted
    cluster average, returning fused coordinates and consensus-boosted confidence.
    """
    by_class: dict[str, list[DetectionBox]] = defaultdict(list)
    for b in boxes:
        by_class[b.label].append(b)

    fused: list[DetectionBox] = []
    fused_idx = 0

    for label in sorted(by_class.keys()):
        candidates = sorted(by_class[label], key=lambda b: b.confidence, reverse=True)
        clusters: list[dict] = []

        for cand in candidates:
            best_iou = -1.0
            best_cluster = None
            for cluster in clusters:
                iou = compute_iou(cand.bbox, cluster["weighted_bbox"])
                if iou >= iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_cluster = cluster

            if best_cluster is None:
                clusters.append(
                    {
                        "members": [cand],
                        "weighted_bbox": list(cand.bbox),
                    }
                )
            else:
                best_cluster["members"].append(cand)
                members: list[DetectionBox] = best_cluster["members"]
                weight_sum = sum(m.confidence for m in members)
                best_cluster["weighted_bbox"] = [
                    sum(m.bbox[k] * m.confidence for m in members) / weight_sum
                    for k in range(4)
                ]

        for cluster in clusters:
            members = cluster["members"]
            mean_conf = sum(m.confidence for m in members) / len(members)
            # Consensus factor rewards multi-tile agreement without exceeding 0.99
            consensus_bonus = min(0.08, 0.03 * (len(members) - 1))
            fused_conf = min(0.99, mean_conf + consensus_bonus)
            rep = members[0]
            fused_idx += 1
            fused.append(
                DetectionBox(
                    id=f"wbf-{fused_idx}",
                    label=rep.label,
                    sku_code=rep.sku_code,
                    confidence=round(fused_conf, 3),
                    bbox=[round(v, 1) for v in cluster["weighted_bbox"]],
                    color=rep.color,
                    is_defect=rep.is_defect,
                    tile_id=",".join(sorted({m.tile_id for m in members if m.tile_id})),
                    cluster_size=len(members),
                )
            )

    fused.sort(key=lambda b: b.confidence, reverse=True)
    return fused


def _evaluate_detections(
    fused_boxes: list[DetectionBox],
    ground_truth: list[GroundTruthObject],
    match_iou: float = 0.50,
) -> tuple[list[DetectionBox], dict[str, float | int]]:
    """Compute exact TP/FP/FN, Precision, Recall, F1, mean IoU, and mAP@0.5."""
    gt_by_class: dict[str, list[GroundTruthObject]] = defaultdict(list)
    for gt in ground_truth:
        gt_by_class[gt.label].append(gt)

    matched_gt_ids: set[str] = set()
    evaluated: list[DetectionBox] = []
    tp_total = 0
    fp_total = 0
    matched_ious: list[float] = []

    # Sort descending by confidence for standard AP calculation
    ordered = sorted(fused_boxes, key=lambda b: b.confidence, reverse=True)
    per_class_records: dict[str, list[tuple[float, int]]] = defaultdict(list)

    for box in ordered:
        best_iou = 0.0
        best_gt: GroundTruthObject | None = None
        for gt in gt_by_class.get(box.label, []):
            if gt.id in matched_gt_ids:
                continue
            iou = compute_iou(box.bbox, gt.bbox)
            if iou > best_iou:
                best_iou = iou
                best_gt = gt

        if best_gt is not None and best_iou >= match_iou:
            matched_gt_ids.add(best_gt.id)
            tp_total += 1
            matched_ious.append(best_iou)
            per_class_records[box.label].append((box.confidence, 1))
            evaluated.append(
                box.model_copy(
                    update={
                        "matched_gt_id": best_gt.id,
                        "iou_with_gt": round(best_iou, 3),
                        "is_tp": True,
                    }
                )
            )
        else:
            fp_total += 1
            per_class_records[box.label].append((box.confidence, 0))
            evaluated.append(
                box.model_copy(
                    update={
                        "matched_gt_id": None,
                        "iou_with_gt": round(best_iou, 3),
                        "is_tp": False,
                    }
                )
            )

    fn_total = len(ground_truth) - tp_total
    precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
    recall = tp_total / len(ground_truth) if ground_truth else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # All-point interpolated AP per GT class -> exact mAP@0.5
    ap_values: list[float] = []
    for label, gts in gt_by_class.items():
        records = per_class_records.get(label, [])
        if not records:
            ap_values.append(0.0)
            continue
        cum_tp = 0
        cum_fp = 0
        recalls: list[float] = [0.0]
        precisions: list[float] = [1.0]
        for _, is_tp in records:
            if is_tp:
                cum_tp += 1
            else:
                cum_fp += 1
            recalls.append(cum_tp / len(gts))
            precisions.append(cum_tp / (cum_tp + cum_fp))
        recalls.append(1.0)
        precisions.append(0.0)

        # Monotonic precision envelope
        for i in range(len(precisions) - 2, -1, -1):
            precisions[i] = max(precisions[i], precisions[i + 1])

        ap = 0.0
        for i in range(1, len(recalls)):
            if recalls[i] != recalls[i - 1]:
                ap += (recalls[i] - recalls[i - 1]) * precisions[i]
        ap_values.append(ap)

    map_50 = sum(ap_values) / len(ap_values) if ap_values else 0.0
    mean_iou = sum(matched_ious) / len(matched_ious) if matched_ious else 0.0

    metrics: dict[str, float | int] = {
        "map_50": round(map_50, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_iou": round(mean_iou, 4),
        "true_positives": tp_total,
        "false_positives": fp_total,
        "false_negatives": fn_total,
        "ground_truth_count": len(ground_truth),
    }
    return evaluated, metrics


def run_vision_detection(req: VisionDetectRequest) -> VisionDetectResponse:
    """Execute SAHI tiled inference simulation, NMS/WBF fusion, and SKU/defect QA audit."""
    scene = SCENES.get(req.scene_id)
    if scene is None:
        raise ValueError(f"Unknown scene_id: {req.scene_id}")

    tiles = generate_sahi_tiles(req.tile_grid)
    raw_all = _generate_raw_tile_detections(scene, tiles, req.tile_grid)
    filtered_raw = [b for b in raw_all if b.confidence >= req.conf_threshold]

    if req.fusion_method == "wbf":
        fused_raw = run_wbf(filtered_raw, req.iou_threshold)
    else:
        fused_raw = run_nms(filtered_raw, req.iou_threshold)

    evaluated_boxes, metrics = _evaluate_detections(fused_raw, scene["ground_truth"], match_iou=0.50)

    # Itemized SKU / Defect Audit Tally
    gt_counts: dict[str, int] = defaultdict(int)
    meta_by_label: dict[str, GroundTruthObject] = {}
    for gt in scene["ground_truth"]:
        gt_counts[gt.label] += 1
        meta_by_label[gt.label] = gt

    det_by_label: dict[str, list[DetectionBox]] = defaultdict(list)
    for b in evaluated_boxes:
        det_by_label[b.label].append(b)

    sku_audit: list[SkuAuditRow] = []
    total_invoice = 0.0
    for label in sorted(meta_by_label.keys()):
        meta = meta_by_label[label]
        dets = det_by_label.get(label, [])
        det_count = len(dets)
        gt_count = gt_counts[label]
        avg_conf = sum(d.confidence for d in dets) / det_count if det_count else 0.0
        line_total = round(det_count * meta.unit_price, 2)
        total_invoice += line_total
        sku_audit.append(
            SkuAuditRow(
                label=label,
                sku_code=meta.sku_code,
                is_defect=meta.is_defect,
                unit_price=meta.unit_price,
                gt_count=gt_count,
                detected_count=det_count,
                delta=det_count - gt_count,
                line_total_usd=line_total,
                avg_confidence=round(avg_conf, 3),
                color=meta.color,
            )
        )

    metrics["raw_box_count"] = len(filtered_raw)
    metrics["fused_box_count"] = len(evaluated_boxes)
    metrics["duplicate_reduction_pct"] = (
        round((1.0 - len(evaluated_boxes) / len(filtered_raw)) * 100.0, 1)
        if filtered_raw
        else 0.0
    )
    metrics["audit_total_usd"] = round(total_invoice, 2)

    tile_ms = round(len(tiles) * 6.4 + 4.1, 1)
    fusion_ms = round((1.4 if req.fusion_method == "wbf" else 0.7) + len(filtered_raw) * 0.04, 2)
    latency_ms = {
        "tile_inference_ms": tile_ms,
        "fusion_ms": fusion_ms,
        "total_ms": round(tile_ms + fusion_ms, 1),
    }

    return VisionDetectResponse(
        scene_id=scene["id"],
        scene_name=scene["name"],
        category=scene["category"],
        description=scene["description"],
        background_theme=scene["background_theme"],
        canvas_width=CANVAS_W,
        canvas_height=CANVAS_H,
        fusion_method=req.fusion_method,
        tile_grid=req.tile_grid,
        iou_threshold=req.iou_threshold,
        conf_threshold=req.conf_threshold,
        tiles=tiles,
        ground_truth=scene["ground_truth"],
        raw_tile_boxes=filtered_raw,
        fused_boxes=evaluated_boxes,
        metrics=metrics,
        latency_ms=latency_ms,
        sku_audit=sku_audit,
    )

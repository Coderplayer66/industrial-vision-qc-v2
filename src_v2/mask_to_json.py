"""mask_to_json.py — Structured bridge from anomalib v2 outputs to QA JSON.

Converts binary `pred_mask` and float `anomaly_map` arrays (plus image-level
`pred_score` and `pred_label`) into strictly pixel-grounded JSON with explicit
`calibrated` / `mm_per_px` metadata so downstream LLMs never fabricate physical
millimeter dimensions or unmeasured foundry telemetry.

Usage:
    python mask_to_json.py --self-test
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def _to_2d_numpy(arr: Any, dtype: Any = np.float32) -> np.ndarray:
    """Convert a Tensor or ndarray into a squeezed 2D numpy array."""
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    out = np.squeeze(np.asarray(arr))
    if out.ndim != 2:
        raise ValueError(f"Expected 2D array after squeeze, got shape {out.shape}")
    return out.astype(dtype, copy=False)


def _spatial_quadrant(cx: float, cy: float, width: int, height: int) -> str:
    horiz = "left" if cx < width / 2.0 else "right"
    vert = "upper" if cy < height / 2.0 else "lower"
    return f"{vert}_{horiz}"


def mask_to_json(
    pred_mask: Any,
    anomaly_map: Any,
    pred_score: float,
    pred_label: int,
    part_id: str,
    model_name: str,
    image_path: Optional[str] = None,
    mm_per_px: Optional[float] = None,
    min_area_px: int = 4,
    threshold_used: Optional[float] = None,
) -> Dict[str, Any]:
    """Extract connected-component defect regions into structured QA JSON.

    Args:
        pred_mask: Binary anomaly mask from `batch.pred_mask`.
        anomaly_map: Float heatmap from `batch.anomaly_map`.
        pred_score: Image-level anomaly score (`float(batch.pred_score)`).
        pred_label: Image-level binary label (`0` = PASS, `1` = FAIL).
        part_id: Isolated part / SKU identifier (e.g., `"casting_512x512_clean_v2"`).
        model_name: Model descriptor (e.g., `"Patchcore_256x256"`).
        image_path: Optional source image path or filename.
        mm_per_px: Physical calibration scale if measured via target; `None` if uncalibrated.
        min_area_px: Minimum connected-component area in pixels to retain.
        threshold_used: Optional binarization/decision threshold recorded for auditability.

    Returns:
        JSON-serializable dict grounded strictly in pixel coordinates and anomaly scores.
    """
    mask_f = _to_2d_numpy(pred_mask, dtype=np.float32)
    amap = _to_2d_numpy(anomaly_map, dtype=np.float32)

    height, width = amap.shape
    if mask_f.shape != (height, width):
        mask_f = cv2.resize(mask_f, (width, height), interpolation=cv2.INTER_NEAREST)

    binary = (mask_f > 0.5).astype(np.uint8)
    total_pixels = int(height * width)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

    regions: List[Dict[str, Any]] = []
    total_area_px = 0

    for comp_id in range(1, num_labels):
        x = int(stats[comp_id, cv2.CC_STAT_LEFT])
        y = int(stats[comp_id, cv2.CC_STAT_TOP])
        w = int(stats[comp_id, cv2.CC_STAT_WIDTH])
        h = int(stats[comp_id, cv2.CC_STAT_HEIGHT])
        area = int(stats[comp_id, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue

        comp_pixels = labels == comp_id
        comp_scores = amap[comp_pixels]
        cx, cy = float(centroids[comp_id][0]), float(centroids[comp_id][1])

        regions.append(
            {
                "id": len(regions) + 1,
                "bbox_px": [x, y, w, h],
                "area_px": area,
                "area_ratio": round(area / total_pixels, 6),
                "centroid_px": [round(cx, 1), round(cy, 1)],
                "spatial_quadrant": _spatial_quadrant(cx, cy, width, height),
                "max_score": round(float(np.max(comp_scores)), 4),
                "mean_score": round(float(np.mean(comp_scores)), 4),
            }
        )
        total_area_px += area

    regions.sort(key=lambda r: r["max_score"], reverse=True)
    for idx, region in enumerate(regions, start=1):
        region["id"] = idx

    calibrated = mm_per_px is not None
    verdict = "FAIL" if int(pred_label) == 1 else "PASS"

    return {
        "schema_version": "2.0",
        "part_id": part_id,
        "model_name": model_name,
        "image_path": image_path,
        "image_size": [height, width],
        "verdict": verdict,
        "pred_label": int(pred_label),
        "pred_score": round(float(pred_score), 4),
        "threshold_used": round(float(threshold_used), 4) if threshold_used is not None else None,
        "calibrated": calibrated,
        "mm_per_px": float(mm_per_px) if calibrated else None,
        "unit": "mm" if calibrated else "px",
        "region_count": len(regions),
        "total_defect_area_px": total_area_px,
        "total_defect_area_ratio": round(total_area_px / total_pixels, 6),
        "regions": regions,
    }


def run_self_test() -> Dict[str, Any]:
    """Run a synthetic 256x256 defect mask self-test and return the resulting payload."""
    h, w = 256, 256
    amap = np.full((h, w), 0.12, dtype=np.float32)
    mask = np.zeros((h, w), dtype=np.uint8)

    # Synthetic crack-like region in upper-left quadrant
    cv2.line(mask, (42, 58), (88, 66), 1, thickness=3)
    cv2.line(amap, (42, 58), (88, 66), 0.87, thickness=3)

    # Synthetic pinhole/inclusion in lower-right quadrant
    cv2.circle(mask, (186, 174), 6, 1, thickness=-1)
    cv2.circle(amap, (186, 174), 6, 0.94, thickness=-1)

    # 1-pixel noise speck (should be filtered out by min_area_px=4)
    mask[10, 10] = 1
    amap[10, 10] = 0.60

    payload = mask_to_json(
        pred_mask=mask,
        anomaly_map=amap,
        pred_score=0.9421,
        pred_label=1,
        part_id="casting_512x512_clean_v2",
        model_name="Patchcore_256x256",
        image_path="cast_def_0_4026.jpeg",
        mm_per_px=None,
        min_area_px=4,
    )

    assert payload["calibrated"] is False
    assert payload["mm_per_px"] is None
    assert payload["unit"] == "px"
    assert payload["verdict"] == "FAIL"
    assert payload["region_count"] == 2
    assert payload["regions"][0]["max_score"] >= payload["regions"][1]["max_score"]
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert anomalib v2 masks to grounded QA JSON.")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic 256x256 self-test.")
    parser.add_argument("--out", type=str, default=None, help="Optional output JSON file path.")
    args = parser.parse_args()

    if args.self_test:
        payload = run_self_test()
        text = json.dumps(payload, indent=2)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(text + "\n")
        print(text)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

"""Unit tests for Phase 5 delivery scripts (mask_to_json.py & deepseek_qa_v2.py)
and integrity checks on synced Phase 1 / Phase 3 / Phase 4 JSON artifacts.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_V2 = REPO_ROOT / "src_v2"
sys.path.insert(0, str(SRC_V2))

import mask_to_json as m2j  # noqa: E402
import deepseek_qa_v2 as qa2  # noqa: E402


class TestMaskToJson(unittest.TestCase):
    def test_self_test_payload_contract(self) -> None:
        payload = m2j.run_self_test()
        self.assertEqual(payload["schema_version"], "2.0")
        self.assertEqual(payload["verdict"], "FAIL")
        self.assertFalse(payload["calibrated"])
        self.assertIsNone(payload["mm_per_px"])
        self.assertEqual(payload["unit"], "px")
        self.assertEqual(payload["region_count"], 2)
        self.assertEqual(payload["total_defect_area_px"], 352)
        self.assertEqual(payload["regions"][0]["spatial_quadrant"], "lower_right")
        self.assertEqual(payload["regions"][1]["spatial_quadrant"], "upper_left")
        self.assertGreaterEqual(payload["regions"][0]["max_score"], payload["regions"][1]["max_score"])

    def test_clean_pass_mask_produces_zero_regions(self) -> None:
        mask = np.zeros((128, 128), dtype=np.uint8)
        amap = np.full((128, 128), 0.05, dtype=np.float32)
        payload = m2j.mask_to_json(
            pred_mask=mask,
            anomaly_map=amap,
            pred_score=0.08,
            pred_label=0,
            part_id="metal_plate",
            model_name="Patchcore_256x256",
            mm_per_px=None,
        )
        self.assertEqual(payload["verdict"], "PASS")
        self.assertEqual(payload["region_count"], 0)
        self.assertEqual(payload["total_defect_area_px"], 0)
        self.assertEqual(payload["regions"], [])

    def test_mask_resize_and_calibrated_flag(self) -> None:
        mask = np.zeros((64, 64), dtype=np.uint8)
        cv2.rectangle(mask, (10, 10), (20, 20), 1, -1)
        amap = np.full((128, 128), 0.9, dtype=np.float32)
        payload = m2j.mask_to_json(
            pred_mask=mask,
            anomaly_map=amap,
            pred_score=0.91,
            pred_label=1,
            part_id="casting_512x512_clean_v2",
            model_name="Patchcore_512x512",
            mm_per_px=0.25,
        )
        self.assertTrue(payload["calibrated"])
        self.assertEqual(payload["mm_per_px"], 0.25)
        self.assertEqual(payload["unit"], "mm")
        self.assertEqual(payload["region_count"], 1)


class TestDeepSeekDeHallucination(unittest.TestCase):
    def test_uncalibrated_prompt_and_hallucination_blocker(self) -> None:
        payload = m2j.run_self_test()
        sys_prompt = qa2.build_system_prompt(payload)
        self.assertIn("UNCALIBRATED", sys_prompt)
        self.assertIn("STRICTLY FORBIDDEN", sys_prompt)

        hallucinated = (
            "Found a 0.8 mm rim crack (±0.1 mm tolerance); check pouring temp 1420 °C "
            "and sand moisture 4.2%."
        )
        bad_check = qa2.validate_qa_response(hallucinated, payload)
        self.assertFalse(bad_check["passed"])
        self.assertEqual(bad_check["violation_count"], 5)

        grounded = (
            "Verdict: FAIL (score=0.9421). 2 uncalibrated pixel regions detected "
            "(total 352 px, 0.54% of frame) in lower_right and upper_left quadrants. "
            "Unverified shop-floor hypotheses requiring physical inspection: surface cavity."
        )
        good_check = qa2.validate_qa_response(grounded, payload)
        self.assertTrue(good_check["passed"])
        self.assertEqual(good_check["violation_count"], 0)

    def test_missing_api_key_raises_environment_error(self) -> None:
        payload = m2j.run_self_test()
        prev = os.environ.pop("DEEPSEEK_API_KEY", None)
        try:
            with self.assertRaises(EnvironmentError):
                qa2.call_deepseek(payload)
        finally:
            if prev is not None:
                os.environ["DEEPSEEK_API_KEY"] = prev


class TestSyncedBenchmarkArtifacts(unittest.TestCase):
    def test_merged_v1_v2_and_mpdd_json_integrity(self) -> None:
        p3 = json.loads(
            (REPO_ROOT / "results/phase3_benchmark/v1_vs_v2_casting_benchmark_merged.json").read_text(encoding="utf-8")
        )
        models = {r["model"]: r for r in p3["results"]}
        self.assertEqual(len(models), 4)
        self.assertAlmostEqual(models["V2_Patchcore_512x512"]["fnr_pct"], 0.38, places=2)
        self.assertAlmostEqual(models["V2_Patchcore_256x256"]["f1_pct"], 97.19, places=2)
        self.assertEqual(models["V1_OpenCV_Polar_C2_Baseline"]["n_test"], 800)
        self.assertEqual(models["V2_Patchcore_256x256"]["n_test"], 374)

        p4 = json.loads(
            (REPO_ROOT / "results/phase4_mpdd/mpdd_cross_shape_summary.json").read_text(encoding="utf-8")
        )
        cats = {r["category"]: r for r in p4["summary"]}
        self.assertEqual(set(cats.keys()), {"bracket_black", "metal_plate", "tubes"})
        self.assertAlmostEqual(cats["metal_plate"]["image_auroc"], 1.0, places=4)
        self.assertAlmostEqual(cats["metal_plate"]["pixel_auroc"], 0.9912, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)

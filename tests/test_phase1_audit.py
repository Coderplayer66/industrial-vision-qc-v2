"""Offline unit tests for Phase 1 D4-invariant pHash leakage detection and dataset builder."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src_v2.phase1_data_audit import (  # noqa: E402
    find_cross_split_leaks,
    prepare_and_audit_mpdd_categories,
    prepare_casting_512_clean_dataset,
)


def _make_part_image(seed: int, size: int = 128) -> np.ndarray:
    """Create a deterministic structured grayscale metal-part pattern for testing."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size), 160, dtype=np.uint8)
    for _ in range(10):
        cx = int(rng.integers(20, size - 20))
        cy = int(rng.integers(20, size - 20))
        rad = int(rng.integers(8, 24))
        val = int(rng.integers(20, 235))
        cv2.circle(img, (cx, cy), rad, val, -1)
    cv2.rectangle(img, (10, 15), (40, 50), int(rng.integers(0, 90)), -1)
    return cv2.GaussianBlur(img, (3, 3), 0)


class TestPhase1DataAudit(unittest.TestCase):
    def test_d4_phash_catches_exact_rotation_and_flip_leaks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_dir = root / "train"
            test_dir = root / "test"
            train_dir.mkdir()
            test_dir.mkdir()

            base_a = _make_part_image(seed=101)
            base_b = _make_part_image(seed=202)
            distinct_c = _make_part_image(seed=999)

            cv2.imwrite(str(train_dir / "part_a.png"), base_a)
            cv2.imwrite(str(train_dir / "part_b.png"), base_b)

            # Leaked variants of part_a: exact copy, 90 deg rotation, horizontal flip + 180 deg
            cv2.imwrite(str(test_dir / "leak_exact.png"), base_a)
            cv2.imwrite(str(test_dir / "leak_rot90.png"), np.rot90(base_a, 1))
            cv2.imwrite(str(test_dir / "leak_flip_rot180.png"), np.fliplr(np.rot90(base_a, 2)))
            # Truly unseen distinct part
            cv2.imwrite(str(test_dir / "clean_part_c.png"), distinct_c)

            audit = find_cross_split_leaks(
                sorted(train_dir.iterdir()),
                sorted(test_dir.iterdir()),
                hamming_threshold=6,
                include_diagonals=True,
            )

            leaked_names = {r["test_file"] for r in audit["leaked_pairs"]}
            self.assertEqual(
                leaked_names,
                {"leak_exact.png", "leak_rot90.png", "leak_flip_rot180.png"},
            )
            self.assertNotIn("clean_part_c.png", leaked_names)
            self.assertEqual(audit["n_leaked"], 3)

    def test_prepare_casting_512_quarantines_leak_and_preserves_anomalib_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_ok = root / "raw" / "ok_front"
            raw_def = root / "raw" / "def_front"
            raw_ok.mkdir(parents=True)
            raw_def.mkdir(parents=True)

            # Create 5 OK (3 train + 2 test, where 1 test is a 90-deg rotated duplicate of train[0])
            imgs_ok = [_make_part_image(seed=10 + i) for i in range(4)]
            cv2.imwrite(str(raw_ok / "ok_001.png"), imgs_ok[0])
            cv2.imwrite(str(raw_ok / "ok_002.png"), imgs_ok[1])
            cv2.imwrite(str(raw_ok / "ok_003.png"), imgs_ok[2])
            cv2.imwrite(str(raw_ok / "ok_004_leaked.png"), np.rot90(imgs_ok[0], 1))
            cv2.imwrite(str(raw_ok / "ok_005_clean.png"), imgs_ok[3])

            # Create 5 DEF (first 3 skipped as V1 tuning, last 2 clean test/defect)
            for i in range(5):
                cv2.imwrite(str(raw_def / f"def_{i+1:03d}.png"), _make_part_image(seed=50 + i))

            out_dir = root / "clean_casting"
            rep_dir = root / "reports"
            summary = prepare_casting_512_clean_dataset(
                raw_casting_512_dir=root / "raw",
                output_root=out_dir,
                report_dir=rep_dir,
                v1_tuning_per_class=3,
                hamming_threshold=6,
                include_diagonals=True,
            )

            self.assertEqual(summary["clean_split"]["train_good"], 3)
            self.assertEqual(summary["clean_split"]["test_good"], 1)
            self.assertEqual(summary["clean_split"]["test_defect"], 2)
            self.assertTrue((out_dir / "train" / "good" / "ok_001.png").exists())
            self.assertFalse((out_dir / "test" / "good" / "ok_004_leaked.png").exists())
            self.assertTrue((out_dir / "test" / "good" / "ok_005_clean.png").exists())
            self.assertTrue((rep_dir / "phase1_casting_512_audit.json").exists())
            self.assertTrue((rep_dir / "leaked_pairs_casting_512.csv").exists())

    def test_mpdd_isolated_staging_never_mixes_categories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_mpdd = root / "mpdd_raw"
            for cat_idx, cat in enumerate(("bracket_black", "metal_plate")):
                (raw_mpdd / cat / "train" / "good").mkdir(parents=True)
                (raw_mpdd / cat / "test" / "good").mkdir(parents=True)
                (raw_mpdd / cat / "test" / "scratches").mkdir(parents=True)
                (raw_mpdd / cat / "ground_truth" / "scratches").mkdir(parents=True)
                cv2.imwrite(str(raw_mpdd / cat / "train" / "good" / "000.png"), _make_part_image(seed=300 + cat_idx))
                cv2.imwrite(str(raw_mpdd / cat / "test" / "good" / "001.png"), _make_part_image(seed=400 + cat_idx))
                cv2.imwrite(str(raw_mpdd / cat / "test" / "scratches" / "002.png"), _make_part_image(seed=500 + cat_idx))
                cv2.imwrite(str(raw_mpdd / cat / "ground_truth" / "scratches" / "002_mask.png"), np.zeros((128, 128), dtype=np.uint8))

            iso_root = root / "mpdd_iso"
            summary = prepare_and_audit_mpdd_categories(
                mpdd_raw_root=raw_mpdd,
                mpdd_isolated_root=iso_root,
                report_dir=root / "reports",
                categories=("bracket_black", "metal_plate", "tubes"),
            )
            self.assertEqual(summary["categories"]["bracket_black"]["status"], "ready")
            self.assertTrue(summary["categories"]["bracket_black"]["masks_aligned_with_defects"])
            self.assertEqual(summary["categories"]["tubes"]["status"], "missing")
            self.assertTrue((iso_root / "bracket_black" / "train" / "good" / "000.png").exists())
            self.assertTrue((iso_root / "metal_plate" / "train" / "good" / "000.png").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)

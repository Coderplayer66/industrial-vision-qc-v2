"""Phase 1: Data Leakage Audit & Standardized Anomalib v2 Directory Preparation.

Audits the Dabhi metal casting dataset for exact and rotation/flip near-duplicate
leakage between train and test splits using SHA-256 + D4-invariant 64-bit DCT pHash,
prepares a clean `anomalib` v2 `Folder` dataset aligned with the V1 800-image held-out
split, and validates isolated MPDD categories for cross-shape generalization.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil
from typing import Iterable

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Precomputed 8-bit popcount lookup table for fast vectorized Hamming distance
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def list_images(directory: Path) -> list[Path]:
    """Return lexicographically sorted image paths inside a directory."""
    if not directory.exists():
        return []
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def sha256_file(path: Path) -> str:
    """Compute exact byte-level SHA-256 digest."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_phash64(gray: np.ndarray) -> np.ndarray:
    """Compute a 64-bit DCT perceptual hash packed into 8 uint8 bytes.

    Uses a 32x32 resized grayscale image -> 2D float32 DCT -> top-left 8x8 low-frequency
    block thresholded against the median (excluding the DC component [0, 0]).
    """
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    low_freq = dct[:8, :8].flatten()
    median_val = float(np.median(low_freq[1:]))
    bits = (low_freq > median_val).astype(np.uint8)
    return np.packbits(bits)  # shape (8,), uint8


def d4_symmetries(gray: np.ndarray) -> list[np.ndarray]:
    """Generate all 8 dihedral (D4) symmetries: 0/90/180/270 deg x (orig, hflip)."""
    variants = []
    for k in range(4):
        rot = np.rot90(gray, k)
        variants.append(rot)
        variants.append(np.fliplr(rot))
    return variants


def compute_d4_phashes(path: Path, include_diagonals: bool = False) -> np.ndarray:
    """Compute rotation/flip-invariant pHash bank for one image.

    Returns array of shape (8, 8) uint8 (or (16, 8) if include_diagonals=True),
    where each row is one 64-bit packed hash.
    """
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Unable to read image: {path}")

    variants = d4_symmetries(gray)
    if include_diagonals:
        h, w = gray.shape
        center = (w / 2.0, h / 2.0)
        for angle in (45.0, 135.0, 225.0, 315.0):
            mat = cv2.getRotationMatrix2D(center, angle, 1.0)
            rot45 = cv2.warpAffine(
                gray, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )
            variants.append(rot45)
            variants.append(np.fliplr(rot45))

    return np.stack([compute_phash64(v) for v in variants], axis=0)


def find_cross_split_leaks(
    train_paths: list[Path],
    test_paths: list[Path],
    hamming_threshold: int = 6,
    include_diagonals: bool = False,
) -> dict:
    """Detect exact byte duplicates and D4-invariant pHash near-duplicates between train and test.

    To avoid O(N_train * N_test * 64) redundant comparisons:
    - Each train image stores its single canonical (0 deg) 64-bit pHash: shape (N_train, 8).
    - Each test image stores all 8 (or 16) symmetry pHashes: shape (K, 8).
    Because D4 is a group, min_dist(orig(train), sym_k(test)) == min_dist(sym_i(train), sym_j(test)).
    """
    train_sha_map: dict[str, str] = {}
    train_hashes = np.zeros((len(train_paths), 8), dtype=np.uint8)

    for idx, p in enumerate(train_paths):
        train_sha_map[sha256_file(p)] = p.name
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Unreadable train image: {p}")
        train_hashes[idx] = compute_phash64(gray)

    leaked_records: list[dict] = []
    min_distances: list[int] = []

    for test_p in test_paths:
        test_sha = sha256_file(test_p)
        if test_sha in train_sha_map:
            leaked_records.append(
                {
                    "test_file": test_p.name,
                    "test_path": str(test_p),
                    "matched_train_file": train_sha_map[test_sha],
                    "min_hamming_dist": 0,
                    "match_type": "exact_sha256",
                }
            )
            min_distances.append(0)
            continue

        sym_hashes = compute_d4_phashes(test_p, include_diagonals=include_diagonals)  # (K, 8)
        # Broadcast XOR: (K, 1, 8) ^ (1, N_train, 8) -> (K, N_train, 8)
        xor_bytes = np.bitwise_xor(sym_hashes[:, None, :], train_hashes[None, :, :])
        dists = _POPCOUNT_LUT[xor_bytes].sum(axis=2)  # (K, N_train)
        flat_idx = int(np.argmin(dists))
        sym_idx, train_idx = divmod(flat_idx, len(train_paths))
        best_dist = int(dists[sym_idx, train_idx])
        min_distances.append(best_dist)

        if best_dist <= hamming_threshold:
            leaked_records.append(
                {
                    "test_file": test_p.name,
                    "test_path": str(test_p),
                    "matched_train_file": train_paths[train_idx].name,
                    "min_hamming_dist": best_dist,
                    "match_type": f"d4_phash_sym{sym_idx}",
                }
            )

    return {
        "n_train": len(train_paths),
        "n_test_checked": len(test_paths),
        "hamming_threshold": hamming_threshold,
        "include_diagonals": include_diagonals,
        "n_leaked": len(leaked_records),
        "leak_rate_pct": round(100.0 * len(leaked_records) / max(len(test_paths), 1), 2),
        "min_dist_observed": int(min(min_distances)) if min_distances else None,
        "median_min_dist": float(np.median(min_distances)) if min_distances else None,
        "leaked_pairs": leaked_records,
    }


def _copy_or_link(src: Path, dst: Path, use_symlinks: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if use_symlinks:
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def prepare_casting_512_clean_dataset(
    raw_casting_512_dir: Path,
    output_root: Path,
    report_dir: Path,
    v1_tuning_per_class: int = 250,
    hamming_threshold: int = 6,
    include_diagonals: bool = True,
    use_symlinks: bool = False,
) -> dict:
    """Build a leakage-audited anomalib v2 Folder dataset from casting_512x512.

    Split alignment with V1 OpenCV baseline:
      - train/good  : sorted(ok_front)[:250]   (exact 250 OK parts V1 used for tuning)
      - test/good   : sorted(ok_front)[250:]   (269 held-out OK parts, minus any pHash leaks)
      - test/defect : sorted(def_front)[250:]  (531 held-out defect parts, minus any pHash leaks)
      - def_front[:250] is excluded from both train (unsupervised!) and test (V1 tuning split).
    """
    ok_all = list_images(raw_casting_512_dir / "ok_front")
    def_all = list_images(raw_casting_512_dir / "def_front")
    if len(ok_all) <= v1_tuning_per_class or len(def_all) <= v1_tuning_per_class:
        raise ValueError(
            f"Expected >{v1_tuning_per_class} images per class in {raw_casting_512_dir}; "
            f"found ok_front={len(ok_all)}, def_front={len(def_all)}"
        )

    train_good = ok_all[:v1_tuning_per_class]
    cand_test_good = ok_all[v1_tuning_per_class:]
    cand_test_defect = def_all[v1_tuning_per_class:]

    audit_good = find_cross_split_leaks(
        train_good,
        cand_test_good,
        hamming_threshold=hamming_threshold,
        include_diagonals=include_diagonals,
    )
    audit_defect = find_cross_split_leaks(
        train_good,
        cand_test_defect,
        hamming_threshold=hamming_threshold,
        include_diagonals=include_diagonals,
    )

    leaked_good_names = {r["test_file"] for r in audit_good["leaked_pairs"]}
    leaked_def_names = {r["test_file"] for r in audit_defect["leaked_pairs"]}

    clean_test_good = [p for p in cand_test_good if p.name not in leaked_good_names]
    clean_test_defect = [p for p in cand_test_defect if p.name not in leaked_def_names]

    # Reset target anomalib Folder directory cleanly
    if output_root.exists():
        shutil.rmtree(output_root)

    manifest_rows = []
    for p in train_good:
        _copy_or_link(p, output_root / "train" / "good" / p.name, use_symlinks=use_symlinks)
        manifest_rows.append({"split": "train/good", "filename": p.name, "label": "good", "status": "kept"})
    for p in cand_test_good:
        kept = p.name not in leaked_good_names
        if kept:
            _copy_or_link(p, output_root / "test" / "good" / p.name, use_symlinks=use_symlinks)
        manifest_rows.append(
            {"split": "test/good", "filename": p.name, "label": "good", "status": "kept" if kept else "quarantined_leak"}
        )
    for p in cand_test_defect:
        kept = p.name not in leaked_def_names
        if kept:
            _copy_or_link(p, output_root / "test" / "defect" / p.name, use_symlinks=use_symlinks)
        manifest_rows.append(
            {"split": "test/defect", "filename": p.name, "label": "defect", "status": "kept" if kept else "quarantined_leak"}
        )

    report_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset": "Dabhi Casting Product 512x512 (V1-Aligned Held-Out Split)",
        "raw_counts": {"ok_front": len(ok_all), "def_front": len(def_all)},
        "candidate_split": {
            "train_good": len(train_good),
            "test_good": len(cand_test_good),
            "test_defect": len(cand_test_defect),
            "v1_tuning_defects_excluded": v1_tuning_per_class,
        },
        "clean_split": {
            "train_good": len(train_good),
            "test_good": len(clean_test_good),
            "test_defect": len(clean_test_defect),
            "total_clean_test": len(clean_test_good) + len(clean_test_defect),
        },
        "audit_train_vs_test_good": audit_good,
        "audit_train_vs_test_defect": audit_defect,
        "output_root": str(output_root),
    }

    (report_dir / "phase1_casting_512_audit.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    with (report_dir / "split_manifest_casting_512.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "filename", "label", "status"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    all_leaks = [
        {"test_subset": "test/good", **r} for r in audit_good["leaked_pairs"]
    ] + [
        {"test_subset": "test/defect", **r} for r in audit_defect["leaked_pairs"]
    ]
    if all_leaks:
        with (report_dir / "leaked_pairs_casting_512.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_leaks[0].keys()))
            writer.writeheader()
            writer.writerows(all_leaks)

    return summary


def audit_kaggle_300_diagnostic(
    raw_casting_data_dir: Path,
    report_dir: Path,
    hamming_threshold: int = 6,
) -> dict | None:
    """Diagnostic audit of Kaggle's pre-augmented 300x300 train/test split (for Showcase evidence)."""
    train_ok = list_images(raw_casting_data_dir / "train" / "ok_front")
    test_ok = list_images(raw_casting_data_dir / "test" / "ok_front")
    train_def = list_images(raw_casting_data_dir / "train" / "def_front")
    test_def = list_images(raw_casting_data_dir / "test" / "def_front")
    if not (train_ok and test_ok):
        return None

    ok_audit = find_cross_split_leaks(train_ok, test_ok, hamming_threshold=hamming_threshold, include_diagonals=True)
    def_audit = find_cross_split_leaks(train_def, test_def, hamming_threshold=hamming_threshold, include_diagonals=True)
    result = {
        "dataset": "Dabhi casting_data 300x300 (Diagnostic Only - Pre-Augmented)",
        "ok_train_vs_ok_test": {k: v for k, v in ok_audit.items() if k != "leaked_pairs"},
        "def_train_vs_def_test": {k: v for k, v in def_audit.items() if k != "leaked_pairs"},
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "phase1_casting_300_diagnostic.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def prepare_and_audit_mpdd_categories(
    mpdd_raw_root: Path,
    mpdd_isolated_root: Path,
    report_dir: Path,
    categories: Iterable[str] = ("bracket_black", "metal_plate", "tubes"),
    hamming_threshold: int = 4,
    use_symlinks: bool = False,
) -> dict:
    """Validate and stage MPDD categories into strictly isolated per-part folders.

    Enforces 'one pipeline, one model per part': each category keeps its own
    train/good, test/good, test/<defect_type>, and ground_truth/<defect_type> tree.
    """
    summary = {"mpdd_raw_root": str(mpdd_raw_root), "categories": {}}

    for cat in categories:
        src_cat = mpdd_raw_root / cat
        if not src_cat.exists():
            summary["categories"][cat] = {"status": "missing", "expected_path": str(src_cat)}
            continue

        train_good = list_images(src_cat / "train" / "good")
        test_good = list_images(src_cat / "test" / "good")
        defect_dirs = sorted(
            d for d in (src_cat / "test").iterdir() if d.is_dir() and d.name != "good"
        )
        test_defects: list[Path] = []
        gt_mask_count = 0
        defect_breakdown: dict[str, int] = {}

        for ddir in defect_dirs:
            imgs = list_images(ddir)
            test_defects.extend(imgs)
            defect_breakdown[ddir.name] = len(imgs)
            gt_dir = src_cat / "ground_truth" / ddir.name
            gt_mask_count += len(list_images(gt_dir))

        # Audit train/good vs test/good leakage for this category
        leak_check = find_cross_split_leaks(
            train_good, test_good, hamming_threshold=hamming_threshold, include_diagonals=False
        )

        # Stage isolated copy (preserving MVTec/MPDD layout + flat test/defect convenience copy)
        dst_cat = mpdd_isolated_root / cat
        if dst_cat.exists():
            shutil.rmtree(dst_cat)
        for sub in ("train", "test", "ground_truth"):
            src_sub = src_cat / sub
            if src_sub.exists():
                if use_symlinks:
                    dst_cat.mkdir(parents=True, exist_ok=True)
                    (dst_cat / sub).symlink_to(src_sub.resolve())
                else:
                    shutil.copytree(src_sub, dst_cat / sub)

        summary["categories"][cat] = {
            "status": "ready",
            "isolated_root": str(dst_cat),
            "train_good": len(train_good),
            "test_good": len(test_good),
            "test_defect_total": len(test_defects),
            "defect_subtypes": defect_breakdown,
            "ground_truth_masks": gt_mask_count,
            "masks_aligned_with_defects": gt_mask_count == len(test_defects),
            "train_vs_test_good_leaks": leak_check["n_leaked"],
        }

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "phase1_mpdd_audit.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary

# industrial-vision-qc-v2 — Shape-Agnostic Unsupervised AOI (V1 → V2 Upgrade)

**Engineering Portfolio Showcase:** [https://coderplayer66.github.io/smart-manufacturing-portfolio/#project-vision](https://coderplayer66.github.io/smart-manufacturing-portfolio/#project-vision)  
**V1 Rule-Based Baseline (Preserved Untouched):** [github.com/Coderplayer66/industrial-vision-qc](https://github.com/Coderplayer66/industrial-vision-qc)

An isolated V2 upgrade of `industrial-vision-qc` transitioning from **V1** (OpenCV Dual-Center Polar Unwrap — circular castings only) to **V2** (**`anomalib` v2 API**: `Patchcore` & `EfficientAd`), feeding raw Cartesian imagery with zero circular-geometry assumptions, enforcing **one isolated memory bank per part geometry**, and closing the loop with pixel-grounded JSON extraction and de-hallucinated DeepSeek QA triage.

---

## Why V1 → V2? (Engineering Problem Diagnosis)

| V1 Limitation | Root Cause Observed | V2 Engineering Solution |
|---|---|---|
| **High overkill (`21.56%` FPR)** & hairline misses (`8.85%` FNR) | Outer-chamfer glare triggered rim-notch gate; `<2 px` cracks fell below morphological floor | Unsupervised patch feature matching (`Patchcore`) cuts FNR to **`0.38%`** (`512×512`) and FPR to **`8.26%`** (`256×256`) |
| **Circular-only geometric assumption** | `warpPolar` fails completely on non-axisymmetric brackets, plates, and tubes | Raw Cartesian input — zero polar transforms; validated unchanged on 3 isolated **MPDD** metal shapes |
| **Hidden Kaggle dataset leakage** | Pre-augmented `casting_data` (`300×300`) suffers `98.68%–100.0%` cross-split leakage | Built SHA-256 + D4 pHash leakage auditor (`phase1_data_audit.py`); rejected `300×300` and documented `512×512` silhouette-collision sensitivity |
| **LLM metrology hallucination** | Uncalibrated pixel features prompted DeepSeek to invent millimeter tolerances (`0.8 mm`) and foundry readings | `mask_to_json.py` emits explicit `calibrated: false, mm_per_px: null`; `deepseek_qa_v2.py` enforces regex anti-hallucination validation |

---

## Verified Benchmark Results

### 1. Phase 1 — Leakage Audit & pHash Silhouette-Collision Discovery
- **Pre-augmented `casting_data` (`300×300`, excluded):** D4 pHash (`dist <= 6`) detected **`262/262 (100.0%)`** `ok_front` and **`447/453 (98.68%)`** `def_front` cross-split leaks.
- **Raw `casting_512x512` (`train/good = 250`, candidate test = `269 good + 531 defect`):** Exact SHA-256 duplicates = `0`. At `dist <= 6`, global DCT pHash collided on circular casting silhouettes (`257/269 = 95.54%` good flagged). Tightening to exact D4 perceptual duplicates (`dist <= 0`, `clean_v2`) quarantined `51 good + 2 defect`, yielding **`747` clean test images (`218 good + 529 defect`)**.

### 2. Phase 3 — Circular Metal Castings (V1 vs. V2)

| Model | `n_test` | Acc (%) | Prec (%) | Rec (%) | F1 (%) | FNR (%) | FPR (%) | Image AUROC | TP / TN / FP / FN | Latency (ms/img) | Peak VRAM (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `V1_OpenCV_Polar_C2_Baseline` | 800 | 86.88 | 89.30 | 91.15 | 90.21 | 8.85 | 21.56 | — | 484 / 211 / 58 / 47 | 10.24 *(CPU)* | 0.00 |
| **`V2_Patchcore_256x256`** | 374 | **95.99** | **96.64** | **97.74** | **97.19** | **2.26** | **8.26** | **0.9901** | 259 / 100 / 9 / 6 | 39.55 *(GPU)* | 3.25 |
| **`V2_Patchcore_512x512`** | 374 | **96.79** | 96.00 | **99.62** | **97.78** | **0.38** | 10.09 | **0.9953** | 264 / 98 / 11 / 1 | 450.16 *(GPU)* | 12.94 |
| `V2_EfficientAd_256x256` | 374 | 90.64 | 92.59 | 94.34 | 93.46 | 5.66 | 18.35 | 0.9619 | 250 / 89 / 20 / 15 | 246.67 *(GPU)* | 0.00\* |

*Required Disclosures:*
1. **Split parity (`n = 800` vs. `n = 374`):** V1 reflects the full 800-image held-out split (`269 good + 531 defect`). After quarantining 53 `dist <= 0` duplicates (`747` remaining), `anomalib` `Folder`'s default `val_split_ratio = 0.5` produced `n_test = 374` (`109 good + 265 defect`) for V2 evaluation.
2. **Checkpoint eval:** `V2_EfficientAd_256x256` was evaluated from a saved Lightning checkpoint (`peak_vram_gb = 0.0` indicates VRAM was not logged during checkpoint-only eval).
3. **Visual failure-case insight:** Inspecting V2 false positives (e.g., `cast_ok_0_9591.jpeg`) reveals zero anomaly heat on the machined metal casting itself — activations stem from frame-border edge-padding streaks outside the part, pointing directly to a lightweight border/foreground ROI crop for V3.

### 3. Phase 4 — Cross-Shape Generalization on MPDD (`Patchcore`, `256×256`, Zero Code Changes)

Each category ran with an isolated datamodule, memory bank, and output directory (never mixed):

| Category | `n_test` (good / defect) | Image AUROC | Pixel AUROC | Acc (%) | Prec (%) | Rec (%) | F1 (%) | FNR (%) | FPR (%) | Latency (ms/img) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bracket_black` | 79 (32 / 47) | 0.8856 | **0.9714** | 77.22 | 79.59 | 82.98 | 81.25 | 17.02 | 31.25 | 42.04 |
| `metal_plate` | 97 (26 / 71) | **1.0000** | **0.9912** | **98.97** | **100.00** | **98.59** | **99.29** | **1.41** | **0.00** | 16.73 |
| `tubes` | 101 (32 / 69) | 0.9022 | **0.9884** | 82.18 | 84.93 | 89.86 | 87.32 | 10.14 | 34.38 | 25.38 |

*Honest Limitation:* Pixel-level localization is consistently high (`0.9714–0.9912` Pixel AUROC), but default F1-adaptive thresholding on small 32-image good splits caused elevated FPR on `bracket_black` (`31.25%`) and `tubes` (`34.38%`), highlighting the need for dedicated validation-set threshold calibration in production.

---

## Repository Structure

```text
industrial-vision-qc-v2/
├── src_v2/
│   ├── phase1_data_audit.py          # SHA-256 + D4 pHash leakage auditor & isolated MPDD packager
│   ├── mask_to_json.py               # OpenCV connected-components bridge: pred_mask -> grounded JSON
│   └── deepseek_qa_v2.py             # De-hallucinated DeepSeek QA wrapper & regex validator (env API key)
├── notebooks/
│   ├── Phase1_Data_Audit_and_Prep.ipynb
│   ├── Phase2_Anomalib_v2_MVP.ipynb
│   ├── Phase3_V1_vs_V2_Benchmark_fixed.ipynb
│   └── Phase4_MPDD_Cross_Shape_fixed.ipynb
├── results/
│   ├── phase1_audit/                 # Leakage audit & D4 sensitivity JSONs
│   ├── phase3_benchmark/             # Merged V1 vs V2 CSV/JSON + V1/V2 failure comparison panels
│   └── phase4_mpdd/                  # MPDD cross-shape CSV/JSON + 3-geometry visual panels
├── tests/
│   ├── test_phase1_audit.py          # Unit tests for D4 rotation/flip leak detection & MPDD isolation
│   └── test_phase5_delivery.py       # Unit tests for mask_to_json, anti-hallucination validator & ledgers
└── PHASE5_RESULTS_SUMMARY.md
```

## Local Verification & Reproducibility

```bash
python3 -m py_compile src_v2/phase1_data_audit.py src_v2/mask_to_json.py src_v2/deepseek_qa_v2.py
python3 src_v2/mask_to_json.py --self-test
python3 src_v2/deepseek_qa_v2.py --dry-run
python3 -m unittest discover -s tests -v
```

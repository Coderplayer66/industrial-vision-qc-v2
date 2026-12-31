# `industrial-vision-qc` V2 — Verified Results Summary (Phases 1–5)

> **Architecture Principle:** Shape-agnostic raw Cartesian input (no polar unwrap) · *"One pipeline, one isolated memory bank per part"* · V1 baseline preserved untouched.

---

## 1\. Phase 1 — Data Leakage Audit & Dataset Governance

### 1.1 Pre-Augmented `casting_data` (`300×300`) Diagnostic Leakage Audit

Using D4 8-way global 64-bit DCT pHash (`hamming_threshold = 6`) on Kaggle's pre-augmented `casting_data` subset confirmed severe train/test contamination — validating why V2 refuses to benchmark on `300×300`:

- **`ok_front` train (`2,875`) vs. test (`262`):** `262 / 262` leaked (**100.0%**, median min distance `0.0`).  
- **`def_front` train (`3,758`) vs. test (`453`):** `447 / 453` leaked (**98.68%**, median min distance `2.0`).

### 1.2 Raw `casting_512x512` SHA-256 & D4 pHash Sensitivity Audit

Candidate V1-aligned split: `train/good = 250`, `candidate_test = 269 good + 531 defect` (`800` total).

- **Exact SHA-256 duplicates:** `0` good, `0` defect.  
- **D4 8-way 64-bit DCT pHash sensitivity:**

| Threshold | Good Leaked | Good Remaining | Defect Leaked | Defect Remaining | Total Remaining |
| :---- | ----: | ----: | ----: | ----: | ----: |
| `dist <= 0` *(selected `clean_v2`)* | 51 (18.96%) | **218** | 2 (0.38%) | **529** | **747** |
| `dist <= 2` | 177 (65.80%) | 92 | 5 (0.94%) | 526 | 618 |
| `dist <= 4` | 235 (87.36%) | 34 | 48 (9.04%) | 483 | 517 |
| `dist <= 6` | 257 (95.54%) | 12 | 157 (29.57%) | 374 | 386 |

*Key insight:* Global low-frequency DCT pHash collides heavily on circular casting silhouettes at `dist <= 6`, collapsing the `good` test set to just 12 images (too small to evaluate FPR \< 5%). `clean_v2` quarantines exact D4 perceptual duplicates (`dist <= 0`), leaving **747 test images** (`218 good + 529 defect`).

### 1.3 MPDD Cross-Shape Staging (Hugging Face Mirror)

Because `anomalib.data.MPDD.prepare_data()` requires manual OneDrive authentication, Phase 4 fetched `MPDD.zip` directly from the public Hugging Face mirror (`meksamiao/mpdd`) and extracted only the 3 target shapes with **100% ground-truth mask parity**:

| Category | `train/good` | `test/good` | `test/<defect>` | `ground_truth` masks | Subtypes |
| :---- | ----: | ----: | ----: | ----: | :---- |
| `bracket_black` | 289 | 32 | 47 | 47 | `hole` (12), `scratches` (35) |
| `metal_plate` | 54 | 26 | 71 | 71 | `major_rust` (14), `scratches` (34), `total_rust` (23) |
| `tubes` | 122 | 32 | 69 | 69 | `anomalous` (69) |

---

## 2\. Phase 3 — V1 vs. V2 Circular Casting Benchmark

| Model | `n_test` | Acc (%) | Prec (%) | Rec (%) | F1 (%) | FNR (%) | FPR (%) | Image AUROC | TP / TN / FP / FN | Latency (ms/img) | Peak VRAM (GB) |
| :---- | ----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: | :---- | ----: | ----: |
| `V1_OpenCV_Polar_C2_Baseline` | 800 | 86.88 | 89.30 | 91.15 | 90.21 | 8.85 | 21.56 | — | 484 / 211 / 58 / 47 | 10.24 *(CPU)* | 0.00 |
| **`V2_Patchcore_256x256`** | 374 | **95.99** | **96.64** | **97.74** | **97.19** | **2.26** | **8.26** | **0.9901** | 259 / 100 / 9 / 6 | 39.55 *(GPU)* | 3.25 |
| **`V2_Patchcore_512x512`** | 374 | **96.79** | 96.00 | **99.62** | **97.78** | **0.38** | 10.09 | **0.9953** | 264 / 98 / 11 / 1 | 450.16 *(GPU)* | 12.94 |
| `V2_EfficientAd_256x256` | 374 | 90.64 | 92.59 | 94.34 | 93.46 | 5.66 | 18.35 | 0.9619 | 250 / 89 / 20 / 15 | 246.67 *(GPU)* | 0.00\* |

### Benchmark Disclosures & Engineering Trade-Offs

- **Split difference (`n = 800` vs. `n = 374`):** V1 metrics reflect the full 800-image held-out split (`269 good + 531 defect`). For V2, after quarantining 53 `dist <= 0` duplicates (`747` images remaining: `218 good + 529 defect`), `anomalib`'s `Folder` default `val_split_ratio = 0.5` produced an evaluation test split of **`n = 374`** (`109 good + 265 defect`).  
- **`EfficientAd` checkpoint-only eval:** `V2_EfficientAd_256x256` was evaluated from the saved `v1/weights/lightning/model.ckpt` checkpoint; `peak_vram_gb = 0.0` reflects that VRAM was not captured during checkpoint-only evaluation.  
- **Resolution vs. latency trade-off:** Moving `Patchcore` from `256×256` to `512×512` reduced **FNR from 2.26% to 0.38%** (only **1 missed defect** out of 265; recall **99.62%**) at the cost of **11.4× higher inference latency** (`39.55 ms` → `450.16 ms`) and **4.0× higher peak VRAM** (`3.25 GB` → `12.94 GB`).  
- **Overall improvement over V1:** `Patchcore 256×256` raises Accuracy by **\+9.11 pp**, Recall by **\+6.59 pp**, F1 by **\+6.98 pp**, while cutting FNR by **−6.59 pp** and FPR by **−13.30 pp** (with zero circular-geometry rules).

---

## 3\. Phase 4 — Cross-Shape Generalization on MPDD (`Patchcore`, `256×256`)

One unmodified `run_isolated_category(...)` pipeline ran independently per shape with separate memory banks and directories:

| Category | `n_test` (good / defect) | Image AUROC | Pixel AUROC | Acc (%) | Prec (%) | Rec (%) | F1 (%) | FNR (%) | FPR (%) | TP / TN / FP / FN | Latency (ms/img) |
| :---- | ----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: | :---- | ----: |
| `bracket_black` | 79 (32 / 47\) | 0.8856 | **0.9714** | 77.22 | 79.59 | 82.98 | 81.25 | 17.02 | 31.25 | 39 / 22 / 10 / 8 | 42.04 |
| `metal_plate` | 97 (26 / 71\) | **1.0000** | **0.9912** | **98.97** | **100.00** | **98.59** | **99.29** | **1.41** | **0.00** | 70 / 26 / 0 / 1 | 16.73 |
| `tubes` | 101 (32 / 69\) | 0.9022 | **0.9884** | 82.18 | 84.93 | 89.86 | 87.32 | 10.14 | 34.38 | 62 / 21 / 11 / 7 | 25.38 |

### Honest Caveats

- **Strong localization, uncalibrated default threshold:** Pixel-level localization is consistently high across all three non-circular geometries (**Pixel AUROC `0.9714`–`0.9912`**). However, default F1-adaptive thresholding on small good test splits (`32` good images each on `bracket_black` and `tubes`) drove elevated FPR (`31.25%` and `34.38%`). Dedicated validation-set threshold tuning is the logical next production step.  
- **`tubes` visual panel skew:** All 6 saved PNGs in `tubes/panels/` depict defect cases (0 good panels) due to the sampling filter filling all 6 slots on defect images first.  
- **`EfficientAd` & VRAM:** Phase 4 executed `Patchcore` only (`peak_vram_gb` was not logged in the Phase 4 summary schema).

---

## 4\. Phase 5 — Production Integration & Anti-Hallucination Guardrails

1. **`mask_to_json.py`** — Clean OpenCV `connectedComponentsWithStats` bridge converting `anomalib` v2 `pred_mask` \+ `anomaly_map` into strictly pixel-grounded JSON:  
   - Per-region attributes: `id`, `bbox_px`, `area_px`, `area_ratio`, `centroid_px`, `spatial_quadrant`, `max_score`, `mean_score`.  
   - Top-level audit fields: `part_id`, `model_name`, `image_size`, `verdict`, `pred_score`, `calibrated: false`, `mm_per_px: null`, `unit: "px"`.  
2. **`deepseek_qa_v2.py`** — De-hallucinated QA wrapper reading `DEEPSEEK_API_KEY` solely from the environment:  
   - Enforces strict `calibrated: false` prompt prohibitions blocking fabricated physical dimensions (`mm`, `cm`, `µm`, `in`), tolerances (`±`), temperatures (`°C`/`°F`), and unmeasured foundry telemetry (sand moisture %, furnace readings, PLC logs).  
   - Includes a regex-based `validate_qa_response()` check and `--dry-run` mode to verify prompt grounding before live API calls.  
   - Frames potential defect causes explicitly as *unverified shop-floor hypotheses requiring physical inspection*.  
3. **Isolation Rule Preserved:** Zero V1 baseline files were modified. Every part category operates in an isolated memory bank/directory (*one pipeline, one isolated model per part*).
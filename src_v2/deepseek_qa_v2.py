"""deepseek_qa_v2.py — De-hallucinated QA report wrapper for industrial-vision-qc-v2.

Consumes structured pixel-level JSON emitted by `mask_to_json.py` and enforces
strict anti-hallucination rules when `calibrated == false` (`mm_per_px is None`):
- Prohibits fabricating physical dimensions (mm, cm, um, in), tolerances,
  foundry/machine telemetry, sand moisture %, pouring temperatures, or sensor logs.
- Restricts claims to the provided pixel coordinates, area ratios, and anomaly scores.
- Frames any potential root-cause ideas strictly as unverified shop-floor hypotheses
  requiring physical inspection.

Reads API key strictly from the `DEEPSEEK_API_KEY` environment variable.
Supports `--dry-run` mode to print the grounded prompt and run the validator locally.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.request
from typing import Any, Dict, List, Tuple

DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"
DEFAULT_MODEL = "deepseek-chat"

FORBIDDEN_UNCALIBRATED_PATTERNS: List[Tuple[str, str]] = [
    (r"\b\d+(?:\.\d+)?\s*(?:mm|millimeters?|cm|um|µm|microns?|inches?|in\.)\b", "fabricated physical dimension"),
    (r"[±]\s*\d+(?:\.\d+)?\s*(?:mm|um|µm|%)", "fabricated tolerance specification"),
    (r"\b\d+(?:\.\d+)?\s*°\s*[CF]\b", "fabricated temperature reading"),
    (r"\b(?:sand\s+moisture|pouring\s+temp(?:erature)?|furnace\s+temp|coolant\s+pressure|spindle\s+rpm|plc\s+log)\b[^.\n]{0,40}\d", "fabricated foundry/machine telemetry"),
]


def build_system_prompt(payload: Dict[str, Any]) -> str:
    """Build a strict, calibration-aware system prompt."""
    calibrated = bool(payload.get("calibrated", False)) and payload.get("mm_per_px") is not None
    if calibrated:
        scale_rule = (
            f"Scale IS calibrated at {payload['mm_per_px']} mm/px. "
            "You may convert reported pixel metrics using only this factor and show the pixel values alongside."
        )
    else:
        scale_rule = (
            "CALIBRATION STATUS: UNCALIBRATED (`calibrated: false`, `mm_per_px: null`). "
            "STRICTLY FORBIDDEN: Do NOT state or estimate any millimeter/cm/micron/inch measurements, "
            "depth/width tolerances, pouring temperatures, sand moisture %, furnace readings, "
            "machine sensor telemetry, or PLC logs."
        )

    return (
        "You are a manufacturing quality assurance (QA) triage assistant.\n"
        "Ground every quantitative statement STRICTLY in the provided JSON inspection payload.\n"
        f"{scale_rule}\n\n"
        "Required report structure:\n"
        "1. Inspection Verdict & Score (`PASS`/`FAIL`, `pred_score`, `part_id`, `model_name`).\n"
        "2. Detected Pixel Regions (count, `bbox_px`, `area_px`, `area_ratio`, `spatial_quadrant`, `max_score`, `mean_score`).\n"
        "3. Possible Root-Cause Hypotheses — MUST be explicitly labeled as "
        "'Unverified shop-floor hypotheses requiring physical inspection'.\n"
        "4. Recommended QA Triage Action (e.g., hold lot, optical/gauge re-check, operator sign-off)."
    )


def build_user_prompt(payload: Dict[str, Any]) -> str:
    return (
        "Generate a concise QA triage note strictly from the inspection JSON below. "
        "Do not invent any value absent from this JSON.\n\n"
        f"```json\n{json.dumps(payload, indent=2)}\n```"
    )


def validate_qa_response(text: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Check an LLM response for uncalibrated metrology/telemetry hallucinations."""
    calibrated = bool(payload.get("calibrated", False)) and payload.get("mm_per_px") is not None
    violations: List[Dict[str, str]] = []

    if not calibrated:
        for pattern, label in FORBIDDEN_UNCALIBRATED_PATTERNS:
            for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                violations.append({"type": label, "snippet": match.group(0)})

    return {
        "passed": len(violations) == 0,
        "calibrated": calibrated,
        "violation_count": len(violations),
        "violations": violations,
    }


def call_deepseek(
    payload: Dict[str, Any],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.1,
    timeout: int = 30,
) -> Dict[str, Any]:
    """Call the DeepSeek Chat Completions API using DEEPSEEK_API_KEY from env."""
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "DEEPSEEK_API_KEY is not set in the environment. "
            "Export DEEPSEEK_API_KEY or run with --dry-run."
        )

    body = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": build_system_prompt(payload)},
            {"role": "user", "content": build_user_prompt(payload)},
        ],
    }
    req = urllib.request.Request(
        DEEPSEEK_API_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    content = data["choices"][0]["message"]["content"]
    validation = validate_qa_response(content, payload)
    return {"content": content, "validation": validation}


def main() -> None:
    parser = argparse.ArgumentParser(description="De-hallucinated DeepSeek QA wrapper (v2).")
    parser.add_argument("--input", type=str, default=None, help="Path to JSON file from mask_to_json.py.")
    parser.add_argument("--dry-run", action="store_true", help="Print grounded prompt and run validator self-test.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="DeepSeek model name.")
    args = parser.parse_args()

    if args.input:
        with open(args.input, "r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        from mask_to_json import run_self_test
        payload = run_self_test()

    if args.dry_run:
        print("=== SYSTEM PROMPT ===")
        print(build_system_prompt(payload))
        print("\n=== USER PROMPT ===")
        print(build_user_prompt(payload))

        # Test validator against a bad (hallucinated) response vs a clean response
        bad_sample = "Detected a 0.8 mm crack (±0.1 mm tolerance); furnace temp 1420 °C, sand moisture 4.2%."
        good_sample = (
            f"Verdict: {payload['verdict']} (score={payload['pred_score']}). "
            f"Found {payload['region_count']} uncalibrated pixel region(s) totaling "
            f"{payload['total_defect_area_px']} px ({payload['total_defect_area_ratio']:.4%} of frame). "
            "Unverified shop-floor hypotheses requiring physical inspection: surface crack or inclusion. "
            "Action: quarantine part for visual/gauge inspection."
        )
        print("\n=== VALIDATOR CHECK (HALLUCINATED SAMPLE) ===")
        print(json.dumps(validate_qa_response(bad_sample, payload), indent=2))
        print("\n=== VALIDATOR CHECK (GROUNDED SAMPLE) ===")
        print(json.dumps(validate_qa_response(good_sample, payload), indent=2))
        return

    result = call_deepseek(payload, model=args.model)
    print(result["content"])
    print("\n=== VALIDATION ===")
    print(json.dumps(result["validation"], indent=2))


if __name__ == "__main__":
    main()

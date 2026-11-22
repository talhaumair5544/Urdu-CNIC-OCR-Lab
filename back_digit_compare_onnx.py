#!/usr/bin/env python3
"""OFFLINE compare two independently cropped back-side Chak-digit images.

A single English PP-OCRv5 ONNX session reads the two manually verified NUMBER
regions. This does NOT use one address as another's ground truth, save or change
a digit, approve an identity, or transmit any image/private OCR text.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

from front_ppocrv5_english_onnx import (
    DEFAULT_MODEL, DEFAULT_YAML, read_characters, run_recognizer,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_CURRENT = ROOT / "outputs" / "back_digit_crops" / "current.png"
DEFAULT_PERMANENT = ROOT / "outputs" / "back_digit_crops" / "permanent.png"


def classify_result(raw: str) -> dict:
    """Exact numeric-token shape only, not model confidence or ground truth."""
    candidate = raw.strip()
    format_ok = bool(re.fullmatch(r"[0-9]{1,6}", candidate))
    return {
        "raw_ocr_private": raw,
        "numeric_shape_ok": format_ok,
        "human_image_review_required": True,
        "approved_for_save": False,
    }


def relationship(a: dict, b: dict) -> str:
    if not a["numeric_shape_ok"] or not b["numeric_shape_ok"]:
        return "INCOMPLETE_OR_AMBIGUOUS_OCR_MANUAL_REVIEW"
    if a["raw_ocr_private"].strip() == b["raw_ocr_private"].strip():
        return "SAME_OCR_NOT_PROOF_OF_SAME_ADDRESS"
    return "DIFFERENT_OCR_NOT_PROOF_OF_ERROR"


def printable_result(label: str, report: dict, show_digits: bool,
                     output=print) -> None:
    output(f"{label.upper()}: English PP-OCRv5 short numeric shape valid: "
           f"{report['numeric_shape_ok']}")
    if show_digits:
        output("  PRIVATE NUMBER OCR:", report["raw_ocr_private"])
    output("  UNVERIFIED; operator must inspect original image before any save.")


def main() -> int:
    p = argparse.ArgumentParser(
        description="Compare two locally cropped back-side Chak numbers using English ONNX"
    )
    p.add_argument("--current", type=Path, default=DEFAULT_CURRENT)
    p.add_argument("--permanent", type=Path, default=DEFAULT_PERMANENT)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--metadata", type=Path, default=DEFAULT_YAML)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max-width", type=int, default=960)
    p.add_argument("--show-digits", action="store_true",
                   help="Print PRIVATE digit OCR only on the local PC")
    a = p.parse_args()
    if not 1 <= a.threads <= 32:
        p.error("--threads must be 1..32")
    if a.current.resolve() == a.permanent.resolve():
        p.error("Current and permanent must be different manually reviewed number crops")
    for path in (a.current, a.permanent, a.model, a.metadata):
        if not path.is_file():
            p.error(f"Required local file is missing: {path}")
    try:
        import numpy as np
        import onnxruntime as ort
        from PIL import Image
        chars = read_characters(a.metadata)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = a.threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.log_severity_level = 3
        session = ort.InferenceSession(
            str(a.model), sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        print("OFFLINE English PaddleOCR digit-only cross-check.")
        print("Two manually selected, original-image crops; no network, no private file logs.")
        results = {}
        for label, image in (("current", a.current), ("permanent", a.permanent)):
            raw, ms = run_recognizer(session, chars, image, a.max_width, np, Image)
            report = classify_result(raw)
            results[label] = report
            print(f"{label.upper()} model inference: {ms:.1f} ms")
            printable_result(label, report, a.show_digits)
        print("CROSS-ADDRESS OCR COMPARISON:", relationship(
            results["current"], results["permanent"]
        ))
        print("Even if OCR agrees, current and permanent addresses may differ.")
        print("Do not overwrite a Chak number using geography or the other address.")
        print("FINAL: original image confirmation required; nothing saved or approved.")
        return 0
    except Exception as exc:
        print(f"OFFLINE DIGIT TEST FAILED: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

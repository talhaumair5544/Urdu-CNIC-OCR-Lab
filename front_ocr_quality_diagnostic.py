#!/usr/bin/env python3
"""Offline front CNIC OCR diagnostics for already-saved NAME/FATHER/ID crops.

Loads official English PP-OCRv5 ONNX model ONCE and tests three IN-MEMORY
image variants at two recognition input widths. This is review-only:
- all private images remain in git-ignored outputs/front_crops/
- does NOT write OCR strings, upload anything, correct names or digits
- never chooses a "best" result by frequency or guesses missing CNIC digits
- syntactic 13-digit ID checks are not identity/number verification
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

from back_digit_compare_onnx import classify_result
from front_ppocrv5_english_onnx import (
    DEFAULT_MODEL, DEFAULT_YAML, ROOT, parse_cnic, read_characters,
)
from six_box_digit_enhance import infer_variant, variants_for

FIELD_NAMES = ("name", "father", "cnic")
VARIANTS = ("original", "gray_auto", "contrast_bw")
WIDTHS = (960, 1280)
DEFAULT_CROPS = ROOT / "outputs" / "front_crops"


def field_summary(field: str, readings: list[str]) -> dict:
    if field not in FIELD_NAMES or not readings:
        raise ValueError("Expected front name, father or cnic and nonempty OCR readings")
    distinct = {text.strip() for text in readings}
    if field == "cnic":
        valid = [text for text in readings if parse_cnic(text.strip())["format_5_7_1_or_13_digits"]]
        # Shape-only: format can pass for a completely wrong ID.
        return {
            "field": field,
            "variants": len(readings),
            "distinct_outputs": len(distinct),
            "cnic_shape_pass_count": len(valid),
            "requires_original_image_review": True,
            "auto_approved": False,
            "safe_to_autofill": False,
        }
    return {
        "field": field,
        "variants": len(readings),
        "distinct_outputs": len(distinct),
        "cnic_shape_pass_count": None,
        "requires_original_image_review": True,
        "auto_approved": False,
        "safe_to_autofill": False,
    }


def field_diagnostics(field: str, image, output=print) -> None:
    """Only non-identifying image geometry, never pixel data or OCR text."""
    w, h = image.size
    ratio = w / max(h, 1)
    output(f"[{field}] crop geometry {w} x {h}px | width/height={ratio:.1f}")
    if min(w, h) < 24:
        output("  WARNING: tiny crop may lose important strokes during 48px resize.")
    if ratio > 18:
        output("  WARNING: very wide crop; review if any label/extra text is included.")
    output("  Review image: complete printed characters, small surrounding margin, "
           "no adjacent value, photograph or QR region.")


def print_variant(field: str, width: int, variant: str,
                  raw: str, ms: float, show_text: bool, output=print) -> None:
    if field == "cnic":
        syntactic = parse_cnic(raw)["format_5_7_1_or_13_digits"]
        output(f"  width={width:4d} variant={variant:<12} "
               f"time={ms:.1f}ms format_13digits={syntactic} "
               "NOT_VERIFIED")
    else:
        output(f"  width={width:4d} variant={variant:<12} "
               f"time={ms:.1f}ms chars={len(raw)} NOT_VERIFIED")
    if show_text:
        # Explicitly displayed locally, never logged or sent to public services.
        output("    PRIVATE RAW OCR:", raw if raw else "[empty]")


def run_sweep(
    crops: dict[str, Path], model: Path, metadata: Path,
    widths: tuple[int, ...], threads: int, show_text: bool,
) -> int:
    import numpy as np
    import onnxruntime as ort
    from PIL import Image, ImageOps

    chars = read_characters(metadata)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3  # suppress harmless unused ONNX initializer warnings
    session = ort.InferenceSession(
        str(model), sess_options=opts,
        providers=["CPUExecutionProvider"],
    )

    print("=== WINDOWS OFFLINE FRONT CNIC OCR QUALITY DIAGNOSTIC ===")
    print("Existing LOCAL cropped images only; model loaded once, no new GUI.")
    print("No OCR text saved/uploaded, no auto corrections or approvals.")
    for field in FIELD_NAMES:
        with Image.open(crops[field]) as source:
            field_diagnostics(field, source)
            prepared = variants_for(source, ImageOps)
        readings = []
        for width in widths:
            for variant in VARIANTS:
                raw, ms = infer_variant(
                    session, chars, prepared[variant], width, np, Image
                )
                readings.append(raw)
                print_variant(field, width, variant, raw, ms, show_text)
        review = field_summary(field, readings)
        print(f"  SUMMARY {field.upper()}: {review['distinct_outputs']} distinct "
              f"raw OCR readings across {review['variants']} passes.")
        if field == "cnic":
            print(f"  CNIC syntax-only passes: {review['cnic_shape_pass_count']}"
                  f"/{review['variants']}; zero OCR digits approved.")
        else:
            print("  Spelling not verified. No text was selected as a 'corrected' name.")
        print("  HUMAN ORIGINAL-IMAGE COMPARISON REQUIRED.")
    print("Diagnostic complete. Do not autofill front fields from this experiment.")
    print("If readings remain unstable, inspect/adjust FRONT crop boundaries, "
          "then independently test another OCR model.")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        description="Diagnostic: offline PP-OCRv5 English front CNIC fields "
                    "using local images, 3 contrasts and 2 input widths"
    )
    p.add_argument("--crop-dir", type=Path, default=DEFAULT_CROPS)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--metadata", type=Path, default=DEFAULT_YAML)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--show-text", action="store_true",
                   help="Print private OCR text to local PC console only")
    p.add_argument("--one-width", type=int, choices=WIDTHS,
                   help="For a quick check run 3 variants per field at this width")
    a = p.parse_args()
    if not 1 <= a.threads <= 32:
        p.error("--threads must be between 1 and 32")
    crops = {field: a.crop_dir / f"{field}.png" for field in FIELD_NAMES}
    for item in [*crops.values(), a.model, a.metadata]:
        if not item.is_file():
            p.error(f"Required local crop/model missing: {item}")
    try:
        return run_sweep(
            crops=crops, model=a.model, metadata=a.metadata,
            widths=(a.one_width,) if a.one_width else WIDTHS,
            threads=a.threads, show_text=a.show_text,
        )
    except Exception as exc:
        print(f"OFFLINE FRONT DIAGNOSTIC FAILED: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

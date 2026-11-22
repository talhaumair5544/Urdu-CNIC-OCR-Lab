#!/usr/bin/env python3
"""Recheck EXISTING saved Box 3/Box 6 Chak digit crops using image enhancements.

No new GUI or cropping. Uses the most recent COMPLETE private digit_check
pair from a verified six-box session. One offline PP-OCRv5 English ONNX
session processes three temporary IN-MEMORY image variants per crop.
Reports original output unchanged plus tentative numeric tokens with
explicit warnings. NEVER chooses/approves a numeric value, alters the
reference gazetteer or saves results to SecureEntry or local JSON.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
from time import perf_counter

from front_ppocrv5_english_onnx import (
    DEFAULT_MODEL, DEFAULT_YAML, HEIGHT, decode_ctc, input_width,
    read_characters,
)
from six_box_geo_ocr import latest_complete_session, validate_session

VARIANTS = ("original", "gray_auto", "contrast_bw")


def latest_complete_digit_check(session: Path) -> dict[str, Path]:
    """Never combine digits from different GUI runs; skip incomplete folders."""
    validate_session(session)
    parent = Path(session) / "digit_checks"
    if not parent.is_dir():
        raise FileNotFoundError(
            "No number-crop checks yet. Run six_box_digit_verify.py --latest first."
        )
    dirs = sorted(
        (p for p in parent.glob("check_*") if p.is_dir() and not p.is_symlink()),
        key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True,
    )
    for directory in dirs:
        a, b = directory / "current.png", directory / "permanent.png"
        if all(p.is_file() and p.stat().st_size > 100 and not p.is_symlink()
               for p in (a, b)):
            return {"current": a, "permanent": b}
    raise FileNotFoundError(
        "No complete digit-crop pair found; rerun six_box_digit_verify.py --latest."
    )


def proposed_numeric_token(raw: str) -> dict:
    """Extract a *candidate* from ONE digit run; NOT a cleaned OCR reading.

    'Pu174' contains 174 but is NOT a valid numeric-only OCR result.
    Extra letters may represent a misread digit. It stays unverified.
    """
    stripped = raw.strip()
    pure = bool(re.fullmatch(r"[0-9]{1,6}", stripped))
    groups = re.findall(r"[0-9]+", stripped)
    candidate = groups[0] if len(groups) == 1 and len(groups[0]) <= 6 else None
    return {
        "raw_private": raw,
        "numeric_shape_valid": pure,
        "possible_digits_private": candidate,
        "status": (
            "CLEAN_OCR_STRING_STILL_UNVERIFIED" if pure else
            "NON_DIGIT_NOISE_NEEDS_IMAGE_REVIEW" if candidate is not None else
            "MISSING_OR_MULTIPLE_DIGIT_GROUPS"
        ),
        "operator_image_verification_required": True,
        "approved": False,
        "may_replace_raw": False,
    }


def summary(reports: list[dict]) -> dict:
    if not reports:
        raise ValueError("At least one OCR variant required")
    clean = {r["possible_digits_private"] for r in reports
             if r["numeric_shape_valid"] and r["possible_digits_private"]}
    candidates = {r["possible_digits_private"] for r in reports
                  if r["possible_digits_private"]}
    if len(candidates) > 1:
        outcome = "OCR_VARIANTS_DISAGREE_MANUAL_REVIEW"
    elif len(clean) == 1:
        outcome = "CLEAN_NUMERIC_VARIANT_EXISTS_NOT_VERIFIED"
    elif len(candidates) == 1:
        outcome = "ONE_NOISY_NUMERIC_SUBSTRING_ONLY_UNVERIFIED"
    else:
        outcome = "NO_UNAMBIGUOUS_NUMERIC_CANDIDATE"
    return {
        "status": outcome,
        "tentative_options_private": sorted(candidates),
        "clean_variants": len([r for r in reports if r["numeric_shape_valid"]]),
        "variant_count": len(reports),
        "approved": False,
        "human_image_check_required": True,
    }


def show_variant(label: str, variant: str, report: dict, elapsed: float,
                 show_digits: bool, output=print) -> None:
    output(
        f"  {label} / {variant}: {elapsed:.1f} ms; "
        f"{report['status']} (valid numeric-only={report['numeric_shape_valid']})"
    )
    if show_digits:
        output("    PRIVATE raw OCR:", report["raw_private"])
        output("    PRIVATE tentative digit substring (UNVERIFIED):",
               report["possible_digits_private"])


def variants_for(image, ImageOps):
    """In-memory alternatives; no writes to disk and no model changes."""
    rgb = image.convert("RGB")
    gray = ImageOps.autocontrast(ImageOps.grayscale(rgb), cutoff=1)
    return {
        "original": rgb,
        "gray_auto": gray.convert("RGB"),
        "contrast_bw": gray.point(lambda pixel: 255 if pixel >= 155 else 0)
                           .convert("RGB"),
    }


def image_tensor(image, shape: list, max_width: int, np, Image):
    """Keep the same letter/digit image path preprocessing as front ONNX."""
    if len(shape) != 4 or (isinstance(shape[1], int) and shape[1] != 3):
        raise ValueError("Unsupported ONNX input shape")
    if isinstance(shape[2], int) and shape[2] != HEIGHT:
        raise ValueError("Unexpected ONNX recognition height")
    width = input_width(
        image.width, image.height, max_width,
        fixed_width=shape[3] if isinstance(shape[3], int) else None
    )
    import math
    resized_w = min(width, max(1, math.ceil(HEIGHT * image.width / image.height)))
    resized = image.convert("RGB").resize(
        (resized_w, HEIGHT), Image.Resampling.BILINEAR
    )
    bgr = np.asarray(resized, dtype=np.float32)[:, :, ::-1].copy()
    norm = (bgr.transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
    tensor = np.zeros((1, 3, HEIGHT, width), dtype=np.float32)
    tensor[0, :, :, :resized_w] = norm
    return tensor


def infer_variant(session, chars: list[str], image, max_width: int,
                  np, Image) -> tuple[str, float]:
    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise ValueError("Expected exactly one image input")
    tensor = image_tensor(image, inputs[0].shape, max_width, np, Image)
    start = perf_counter()
    output = session.run(None, {inputs[0].name: tensor})
    elapsed = (perf_counter() - start) * 1000
    if not output:
        raise ValueError("ONNX model gave no output")
    result = np.asarray(output[0])
    if result.ndim != 3 or result.shape[0] != 1:
        raise ValueError(f"Unexpected CTC result shape: {result.shape}")
    tokens = result[0].argmax(axis=1)
    return decode_ctc(tokens, chars, result.shape[2]), elapsed


def main() -> int:
    p = argparse.ArgumentParser(
        description="Offline enhanced recheck of saved six-box Chak digit ROIs"
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--latest", action="store_true",
                       help="Most recent complete six-box session and its last complete digit check")
    group.add_argument("--session", type=Path, help="Exact private six-box session folder")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--metadata", type=Path, default=DEFAULT_YAML)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max-width", type=int, default=960)
    p.add_argument("--show-digits", action="store_true",
                   help="Print private raw OCR and tentative substrings only on this PC")
    args = p.parse_args()
    if not 1 <= args.threads <= 32:
        p.error("threads must be 1..32")
    try:
        home = latest_complete_session() if args.latest else args.session
        crops = latest_complete_digit_check(home)
        if not args.model.is_file() or not args.metadata.is_file():
            raise FileNotFoundError("Installed official Paddle ONNX/metadata missing")
        import numpy as np
        import onnxruntime as ort
        from PIL import Image, ImageOps

        chars = read_characters(args.metadata)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = args.threads
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        session = ort.InferenceSession(
            str(args.model), sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        print("=== OFFLINE NUMBER-CROP IMAGE ENHANCEMENT RECHECK ===")
        print("Reusing saved Box 3 & Box 6 digit crops. NO GUI, new crops or model downloads.")
        print("No private OCR strings are written or sent anywhere.")
        area_results = {}
        for area, box in (("current", 3), ("permanent", 6)):
            print(f"BOX #{box} / {area.upper()}:")
            with Image.open(crops[area]) as photo:
                previews = variants_for(photo, ImageOps)
            reports = []
            for name in VARIANTS:
                raw, milliseconds = infer_variant(
                    session, chars, previews[name], args.max_width, np, Image
                )
                parsed = proposed_numeric_token(raw)
                reports.append(parsed)
                show_variant(
                    area, name, parsed, milliseconds, args.show_digits
                )
            area_results[area] = summary(reports)
            result = area_results[area]
            print(f"  STATUS: {result['status']} | "
                  f"clean numeric variants: {result['clean_variants']}/{result['variant_count']}")
            if args.show_digits:
                print("  PRIVATE tentative numeric options (NOT VERIFIED):",
                      result["tentative_options_private"])
        print("COMPARE: current and permanent refer to distinct address fields.")
        print("No numeric value selected. Even agreement across variants is not proof.")
        print("If a noisy prefix persists, re-crop closer to ONLY the printed digits.")
        print("MANUAL original-image review required. NO automatic correction or save.")
        return 0
    except Exception as exc:
        print(f"RECHECK FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

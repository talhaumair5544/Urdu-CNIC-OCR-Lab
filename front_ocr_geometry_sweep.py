#!/usr/bin/env python3
"""OFFLINE front CNIC OCR geometry diagnostic with ACTUALLY different widths.

Earlier tests varied max-width=960/1280 on narrow 238x96 / 297x92
crops, but both selected an effective 320px recognition tensor.
This script exposes the REAL input width, used content width, and padding.
It then explores horizontal expansions 1x/2x/3x of the existing PRIVATE
local field crops, in memory, with the same English PaddleOCR ONNX model.

Intentional horizontal deformation is DIAGNOSTIC ONLY, not evidence of
correct spelling or identity.  No images, text, approval or production data
are written, uploaded, or automatically corrected.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from front_ocr_quality_diagnostic import (
    DEFAULT_CROPS, FIELD_NAMES, VARIANTS, field_summary,
)
from front_ppocrv5_english_onnx import (
    DEFAULT_MODEL, DEFAULT_YAML, HEIGHT, input_width,
    parse_cnic, read_characters,
)
from six_box_digit_enhance import infer_variant, variants_for

STRETCH_FACTORS = (1, 2, 3)
DEFAULT_MAX_WIDTH = 960


def effective_geometry(
    image_width: int, image_height: int,
    multiplier: int, onnx_shape: list,
    max_width: int = DEFAULT_MAX_WIDTH,
) -> dict:
    """The SAME width math used by infer_variant/image_tensor.

    Recognition canvas is always padded to width >=320 with CTC visual
    content occupying at most ceil(48 * resized_image_width / image_height).
    For a fixed-input ONNX model, report clipping explicitly.
    """
    import math
    if multiplier not in STRETCH_FACTORS:
        raise ValueError("Horizontal multiplier must be 1, 2 or 3")
    if image_width < 8 or image_height < 8:
        raise ValueError("Original crop is too small")
    if len(onnx_shape) != 4:
        raise ValueError("ONNX input must have four dimensions")
    if isinstance(onnx_shape[1], int) and onnx_shape[1] != 3:
        raise ValueError("Expected BGR 3-channel ONNX input")
    if isinstance(onnx_shape[2], int) and onnx_shape[2] != HEIGHT:
        raise ValueError("Unexpected ONNX height")
    scaled_w = image_width * multiplier
    fixed = onnx_shape[3] if isinstance(onnx_shape[3], int) else None
    target = input_width(
        scaled_w, image_height, max_width, fixed_width=fixed
    )
    desired_content = math.ceil(HEIGHT * scaled_w / image_height)
    used_content = min(target, max(1, desired_content))
    return {
        "stretch_x": multiplier,
        "source_width": image_width,
        "source_height": image_height,
        "tensor_width": target,
        "content_pixels": used_content,
        "right_padding_pixels": target - used_content,
        "content_width_capped": desired_content > target,
        "fixed_width_model": fixed is not None,
    }


def horizontal_expand(image, multiplier: int, Image):
    """Keep source height, only stretch width. Never store private crop."""
    if multiplier not in STRETCH_FACTORS:
        raise ValueError("Multiplier must be 1, 2 or 3")
    if multiplier == 1:
        return image.copy()
    new_w = image.width * multiplier
    if new_w > 12000:
        raise ValueError("Refusing an oversized expanded OCR image")
    return image.resize((new_w, image.height), Image.Resampling.LANCZOS)


def print_reading(
    field: str, mode: str, multiplier: int, geom: dict,
    raw: str, elapsed_ms: float, show_text: bool,
    output=print,
) -> None:
    valid_cnic = (
        parse_cnic(raw)["format_5_7_1_or_13_digits"]
        if field == "cnic" else None
    )
    output(
        f"  scale={multiplier}x mode={mode:<12} "
        f"tensor={geom['tensor_width']:>4}px "
        f"content={geom['content_pixels']:>4}px "
        f"rightpad={geom['right_padding_pixels']:>4}px "
        f"time={elapsed_ms:.1f}ms"
        + (f" ID-format={valid_cnic}" if field == "cnic"
           else f" OCR-chars={len(raw)}")
        + " NOT_VERIFIED"
    )
    if geom["content_width_capped"]:
        output("    NOTE: content would exceed the model input width; "
               "this scale may shrink/truncate information.")
    if show_text:
        output("    PRIVATE RAW OCR:", raw if raw else "[empty]")


def run_diagnostic(
    crops: dict[str, Path], model: Path, metadata: Path,
    max_width: int, threads: int, show_text: bool,
    output=print,
) -> int:
    import numpy as np
    import onnxruntime as ort
    from PIL import Image, ImageOps

    chars = read_characters(metadata)
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.log_severity_level = 3
    session = ort.InferenceSession(
        str(model), sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    shape = session.get_inputs()[0].shape
    output("=== OFFLINE FRONT OCR EFFECTIVE GEOMETRY SWEEP ===")
    output(f"Original ONNX input shape: {shape}; max-width cap: {max_width}")
    output("Exploratory horizontal stretching is NOT a verified correction.")
    output("No private OCR file, network transfer, or identity auto-approval.")
    for field in FIELD_NAMES:
        with Image.open(crops[field]) as source:
            rgb = source.convert("RGB")
            original_dims = rgb.size
            prepared = variants_for(rgb, ImageOps)
        before_a = effective_geometry(
            original_dims[0], original_dims[1], 1, shape, 960
        )
        before_b = effective_geometry(
            original_dims[0], original_dims[1], 1, shape, 1280
        )
        output(f"\n[{field.upper()}] saved crop={original_dims[0]}x{original_dims[1]}")
        output(
            f"  PRIOR max-width 960 -> tensor={before_a['tensor_width']} / "
            f"content={before_a['content_pixels']}; "
            f"1280 -> tensor={before_b['tensor_width']} / "
            f"content={before_b['content_pixels']}"
        )
        if (before_a["tensor_width"], before_a["content_pixels"]) == (
            before_b["tensor_width"], before_b["content_pixels"]
        ):
            output("  AUDIT: prior 960/1280 runs used IDENTICAL effective geometry.")
        observed = []
        for factor in STRETCH_FACTORS:
            geom = effective_geometry(
                original_dims[0], original_dims[1], factor,
                shape, max_width
            )
            for mode in VARIANTS:
                expanded = horizontal_expand(prepared[mode], factor, Image)
                raw, ms = infer_variant(
                    session, chars, expanded, max_width, np, Image
                )
                observed.append(raw)
                print_reading(
                    field, mode, factor, geom, raw, ms, show_text, output
                )
        result = field_summary(field, observed)
        output(
            f"  SUMMARY: {result['distinct_outputs']} different raw outputs "
            f"across {result['variants']} diagnostic attempts."
        )
        if field == "cnic":
            output(
                "  13-digit FORMAT ONLY:",
                f"{result['cnic_shape_pass_count']}/{result['variants']} "
                "syntactically valid OCR readings (NONE manually verified)."
            )
        output(
            "  NOT VERIFIED: do not auto-correct/approve any spelling or digits; "
            "inspect the original card."
        )
    output("\nCOMPLETE: all OCR variants in memory, with no uploads or saved OCR.")
    output("If text remains inaccurate, next investigate actual crop margins, "
           "background interference, and an independent offline recognizer.")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        description="Review real effective CTC widths of saved offline front crops"
    )
    p.add_argument("--crop-dir", type=Path, default=DEFAULT_CROPS)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--metadata", type=Path, default=DEFAULT_YAML)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max-width", type=int, default=DEFAULT_MAX_WIDTH)
    p.add_argument("--show-text", action="store_true",
                   help="Display private OCR outputs only to local console")
    args = p.parse_args()
    if not 1 <= args.threads <= 32:
        p.error("Threads must be 1..32")
    if not 320 <= args.max_width <= 3200 or args.max_width % 32:
        p.error("max-width must be 320..3200 and a multiple of 32")
    paths = {field: args.crop_dir / (field + ".png")
             for field in FIELD_NAMES}
    for path in [*paths.values(), args.model, args.metadata]:
        if not path.is_file():
            p.error(f"Local crop/model unavailable: {path}")
    try:
        return run_diagnostic(
            paths, args.model, args.metadata, args.max_width,
            args.threads, args.show_text
        )
    except Exception as exc:
        print(f"OFFLINE GEOMETRY DIAGNOSTIC ERROR: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

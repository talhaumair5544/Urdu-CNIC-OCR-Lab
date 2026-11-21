#!/usr/bin/env python3
"""Diagnose PP-OCRv5 Urdu failure on LONG Nastaliq text lines, fully offline.

Tests a full line, horizontally expanded line and overlapping right-to-left
sub-lines. This is a diagnostic, not a production stitcher; short tiles can
repeat or cut glyphs, and no OCR text is automatically selected or saved.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from time import perf_counter

from ppocrv5_urdu_onnx import (
    DEFAULT_DICT, DEFAULT_MODEL, HEIGHT, choose_width, decode_ctc,
    load_dictionary, preprocess,
)


def tile_boxes(width: int, height: int, count: int,
               overlap_fraction: float = 0.08) -> list[tuple[int, tuple[int, int, int, int]]]:
    """Return (1-based RTL tile number, bounding box) in reading order.

    Rectangles OVERLAP deliberately, so a word cut at a seam may appear
    completely in an adjacent tile. Results must not be auto-concatenated.
    """
    if count not in (2, 3):
        raise ValueError("Expected 2 or 3 tiles")
    if width < 24 or height < 8:
        raise ValueError("Image is too small")
    if not 0 <= overlap_fraction <= 0.25:
        raise ValueError("Invalid tile overlap fraction")
    boundaries = [round(i * width / count) for i in range(count + 1)]
    margin = round((width / count) * overlap_fraction)
    boxes = []
    for rank, index in enumerate(range(count - 1, -1, -1), start=1):
        left = max(0, boundaries[index] - margin)
        right = min(width, boundaries[index + 1] + margin)
        boxes.append((rank, (left, 0, right, height)))
    return boxes


def preprocess_stretched(image, target_width: int, np, Image):
    """Experimental x-axis stretch at original fixed 48px height.

    Uses exactly the same BGR/[0,1]->[-1,1] normalization as existing reader.
    Stretching changes glyph aspect ratio and may damage OCR. Diagnostic only.
    """
    if target_width < 320 or target_width % 32:
        raise ValueError("Target width must be multiple of 32 and >= 320")
    with_image = image.convert("RGB")
    resized = with_image.resize((target_width, HEIGHT), Image.Resampling.BILINEAR)
    rgb = np.asarray(resized, dtype=np.float32)
    bgr = rgb[:, :, ::-1].copy()
    normalized = (bgr.transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
    return normalized[np.newaxis, :, :, :].copy()


def variants_for_image(image, np, Image):
    """Yield images and description; no file writes, no private logs."""
    yield "full_original_ratio", None, image, None
    yield "whole_line_stretch_960", None, image, 960
    for count, tile_width in ((2, 480), (3, 320)):
        for rank, box in tile_boxes(*image.size, count):
            yield f"tiles{count}_rtl_part{rank}", box, image.crop(box), tile_width


def decode_model_output(output, np, chars: list[str]):
    if not output:
        raise ValueError("ONNX inference returned no outputs")
    matrix = np.asarray(output[0])
    if matrix.ndim != 3 or matrix.shape[0] != 1:
        raise ValueError(f"Unexpected ONNX prediction shape: {matrix.shape}")
    raw = matrix[0].argmax(axis=-1)
    return decode_ctc(raw.tolist(), chars, matrix.shape[2], rtl=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare normal, expanded and tiled Urdu recognition, LOCAL ONLY"
    )
    parser.add_argument("--line", type=Path, required=True,
                        help="Existing one-line crop (image stays on phone)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--dictionary", type=Path, default=DEFAULT_DICT)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--show-text", action="store_true",
                        help="Print PRIVATE OCR snippets locally; redact when sharing")
    args = parser.parse_args()
    if not 1 <= args.threads <= 16:
        parser.error("--threads must be 1..16")
    if not args.line.is_file() or not args.model.is_file():
        parser.error("Missing local crop or ONNX model; run setup instructions")
    try:
        import numpy as np
        import onnxruntime as ort
        from PIL import Image
        chars = load_dictionary(args.dictionary)
        options = ort.SessionOptions()
        options.intra_op_num_threads = args.threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(
            str(args.model), sess_options=options, providers=["CPUExecutionProvider"]
        )
        inputs = session.get_inputs()
        if len(inputs) != 1 or len(inputs[0].shape) != 4:
            raise ValueError("Expected one four-dimensional ONNX image input")
        shape = inputs[0].shape
        if shape[1] != 3 or shape[2] != HEIGHT:
            raise ValueError(f"Unexpected recognition input shape: {shape}")
        if isinstance(shape[3], int):
            raise ValueError("Diagnostic requires an ONNX model with dynamic width")
        if len(session.get_outputs()) != 1:
            raise ValueError("Expected one ONNX recognition output")
        output_classes = session.get_outputs()[0].shape[-1]
        if isinstance(output_classes, int) and output_classes not in (
            len(chars) + 1, len(chars) + 2
        ):
            raise ValueError("PaddleOCR model and character dictionary do not match")
    except (ImportError, ValueError, RuntimeError) as exc:
        print("ERROR: OCR runtime or model setup:", exc, file=sys.stderr)
        return 2

    print("PaddleOCR v5 Urdu ONNX diagnostic; LOCAL ONLY; original OCR never overwritten.")
    print("These tiles may contain overlapping or incomplete words. Do not auto-join.")
    print("Input image and output text are not saved or uploaded.")
    with Image.open(args.line) as opened:
        image = opened.convert("RGB")
    print(f"Original image: {image.width}x{image.height}; threads={args.threads}")
    for label, box, tile, forced_width in variants_for_image(image, np, Image):
        try:
            if forced_width is None:
                # Use the unmodified original preprocessing for baseline.
                width = choose_width(tile.size)
                feed = preprocess(args.line, width, np, Image)
            else:
                width = forced_width
                feed = preprocess_stretched(tile, width, np, Image)
            start = perf_counter()
            out = session.run(None, {inputs[0].name: feed})
            elapsed_ms = (perf_counter() - start) * 1000
            decoded = decode_model_output(out, np, chars)
        except Exception as exc:
            print(f"{label}: ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        print(f"{label}: width={width}, chars={len(decoded)}, time={elapsed_ms:.1f} ms"
              + (f", original box={box}" if box else ""))
        if args.show_text:
            print("  PRIVATE OCR:", decoded or "[empty]")
    print("End of diagnostic. Compare each snippet to image, not to geographic guess.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Research-only PP-OCRv5 Nastaliq line cleanup experiment, OFFLINE.

Reads a single private one-line image from the local phone, and compares
in-memory, non-destructive preprocessing variants. No image, address or OCR
text is written to disk or sent over network. None is auto-selected.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from time import perf_counter

from ppocrv5_urdu_onnx import (
    DEFAULT_DICT, DEFAULT_MODEL, HEIGHT, MIN_WIDTH, decode_ctc,
    load_dictionary,
)
from ppocrv5_urdu_diagnose import tile_boxes


def crop_height(image, top_fraction: float = 0.08,
                bottom_fraction: float = 0.82):
    """Experimentally remove top margin and bottom next-line bleed.

    This is NEVER a production crop; verify all dots/descenders remain.
    """
    if not 0 <= top_fraction < bottom_fraction <= 1:
        raise ValueError("Invalid crop bounds")
    top = round(image.height * top_fraction)
    bottom = round(image.height * bottom_fraction)
    if bottom - top < 8:
        raise ValueError("Vertical crop too short")
    return image.crop((0, top, image.width, bottom))


def whiten_security_pattern(image, threshold: int):
    """Plain grayscale black/white threshold; 0 preserves input image.

    Threshold can erase fine Nastaliq dots, so only a human-reviewed
    comparison may choose this variant.
    """
    if threshold == 0:
        return image.convert("RGB")
    if not 1 <= threshold <= 254:
        raise ValueError("Use threshold 1..254, or zero to disable")
    gray = image.convert("L")
    cleaned = gray.point(lambda value: 0 if value < threshold else 255)
    return cleaned.convert("RGB")


def format_input(image, np, Image, output_width: int | None = None,
                 max_width: int = 1600):
    """PaddleOCR BGR 3x48xW input, image in RAM; pad zero to the right.

    output_width=None preserves original aspect ratio. A specified width
    intentionally stretches horizontal glyphs, to be evaluated visually.
    """
    if max_width < MIN_WIDTH or max_width % 32:
        raise ValueError("Invalid max_width")
    iw, ih = image.size
    if iw < 8 or ih < 8:
        raise ValueError("Input image too small")
    if output_width is None:
        target_width = min(
            max_width, max(MIN_WIDTH, math.ceil((HEIGHT * iw / ih) / 32) * 32)
        )
        resized_width = min(target_width, max(1, math.ceil(HEIGHT * iw / ih)))
    else:
        if output_width < MIN_WIDTH or output_width % 32:
            raise ValueError("Output width must be multiple of 32 >=320")
        target_width = output_width
        resized_width = output_width
    resized = image.convert("RGB").resize(
        (resized_width, HEIGHT), Image.Resampling.BILINEAR
    )
    bgr = np.asarray(resized, dtype=np.float32)[:, :, ::-1].copy()
    normalized = (bgr.transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
    input_array = np.zeros((1, 3, HEIGHT, target_width), dtype=np.float32)
    input_array[0, :, :, :resized_width] = normalized
    return input_array, target_width


def cleanup_variants(image):
    """Yield unique labeled variants in fixed order, no file writes."""
    yield "01_original_ratio", image, None
    trimmed = crop_height(image)
    yield "02_tight_original_ratio", trimmed, None
    clean145 = whiten_security_pattern(trimmed, 145)
    clean170 = whiten_security_pattern(trimmed, 170)
    yield "03_tight_bw145_ratio", clean145, None
    yield "04_tight_bw170_ratio", clean170, None
    yield "05_tight_bw145_stretch960", clean145, 960
    yield "06_tight_bw170_stretch960", clean170, 960
    yield "07_tight_bw145_stretch1280", clean145, 1280
    # Short RTL tiles, with overlap, may improve long-line recognition.
    # Crucially, do NOT auto-concatenate: seam words repeat or get cut.
    for rank, box in tile_boxes(*clean145.size, 2):
        yield f"08_tight_bw145_tile{rank}_width640", clean145.crop(box), 640


def main() -> int:
    p = argparse.ArgumentParser(
        description="Local-only Nastaliq pattern, line bleed and width diagnostic"
    )
    p.add_argument("--line", type=Path, required=True)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--dictionary", type=Path, default=DEFAULT_DICT)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--show-text", action="store_true",
                   help="Display PRIVATE OCR candidates on phone, never share unredacted")
    args = p.parse_args()
    if not 1 <= args.threads <= 16:
        p.error("--threads must be 1..16")
    if not args.line.is_file() or not args.model.is_file():
        p.error("Model or private line crop missing. See PPOCRV5_URDU_SETUP.md")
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
            raise ValueError("Unexpected ONNX input structure")
        shape = inputs[0].shape
        if shape[1] != 3 or shape[2] != HEIGHT or isinstance(shape[3], int):
            raise ValueError(f"Expected dynamic width 3x{HEIGHT} model, got {shape}")
        if len(session.get_outputs()) != 1:
            raise ValueError("Expected one CTC output")
        with Image.open(args.line) as file:
            original = file.convert("RGB")
    except Exception as exc:
        print("ERROR loading model or input:", type(exc).__name__, exc, file=sys.stderr)
        return 2

    print("PaddleOCR v5 Urdu: non-destructive crop/cleanup/width diagnostic.")
    print("Research only: results may omit dots or clip letter tails.")
    print("No network requests, private OCR files or automatic spelling changes.")
    print(f"Original line image: {original.width}x{original.height}, threads={args.threads}")
    for name, image, forced_width in cleanup_variants(original):
        try:
            input_array, width = format_input(
                image, np, Image, output_width=forced_width
            )
            start = perf_counter()
            result = session.run(None, {inputs[0].name: input_array})
            ms = (perf_counter() - start) * 1000
            if not result:
                raise ValueError("ONNX model returned no outputs")
            scores = np.asarray(result[0])
            if scores.ndim != 3 or scores.shape[0] != 1:
                raise ValueError(f"Unexpected CTC scores: {scores.shape}")
            indexes = scores[0].argmax(axis=-1).tolist()
            decoded = decode_ctc(indexes, chars, scores.shape[2])
        except Exception as exc:
            print(f"{name}: ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        print(f"{name}: width={width}, chars={len(decoded)}, {ms:.1f} ms CPU")
        if args.show_text:
            print("  PRIVATE OCR:", decoded or "[empty]")
    print("All variants are comparisons ONLY; verify every word and digit by eye.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

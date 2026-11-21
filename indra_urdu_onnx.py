#!/usr/bin/env python3
"""Indra OCR RTL-only CPU line benchmark (ONNX), entirely on local CNIC crops.

Different recognizer from PaddleOCR v5 / UTRNet. Uses the upstream Indra
rec_rtl.onnx, meta.json vocab_rtl and Apache-2.0 bidi flip. NO full Indra
installation, detector, cloud APIs, OCR storage, or automatic field changes.

Weights: modified OpenRAIL-M, NOT unrestricted commercial use.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter

from vendor_indra_rtl import flip, has_rtl

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models" / "indra-rtl"
LINE_HEIGHT = 32
MAX_INPUT_WIDTH = 4096


def load_rtl_characters(path: Path) -> list[str]:
    """Read the *model-provided* RTL dictionary; never substitute PaddleOCR's."""
    meta = json.loads(path.read_text(encoding="utf-8"))
    obj = meta.get("vocab_rtl")
    if obj is None:
        raise ValueError("Indra meta.json has no vocab_rtl; check model version")
    if isinstance(obj, str):
        obj = json.loads(obj)
    if not isinstance(obj, dict) or obj.get("blank", 0) != 0:
        raise ValueError("Malformed Indra RTL CTC vocabulary")
    chars = obj.get("chars")
    if not isinstance(chars, list) or not chars or any(not isinstance(x, str) for x in chars):
        raise ValueError("Missing or invalid RTL vocabulary tokens")
    return chars


def prepare_ink(image, np, Image, *, threshold: int = 0):
    """In-memory image->1ch 32px ink map, 1=ink, 0=paper.

    This approximates upstream's crop_line; our input is already a manually
    inspected text-line crop so no detector is needed. Preserving the line's
    aspect ratio is mandatory; cap long lines to avoid mobile memory spikes.
    """
    if threshold and not 1 <= threshold <= 254:
        raise ValueError("Threshold must be zero or 1..254")
    gray = image.convert("L")
    if threshold:
        gray = gray.point(lambda p: 0 if p < threshold else 255)
    iw, ih = gray.size
    if iw < 8 or ih < 8:
        raise ValueError("Line crop too small")
    width = round(iw * LINE_HEIGHT / ih)
    width = max(32, min(MAX_INPUT_WIDTH, int(width)))
    resized = gray.resize((width, LINE_HEIGHT), Image.Resampling.BILINEAR)
    ink = 1.0 - np.asarray(resized, dtype=np.float32) / 255.0
    out_width = max(32, math.ceil(width / 8) * 8)
    tensor = np.zeros((1, 1, LINE_HEIGHT, out_width), np.float32)
    tensor[0, 0, :, :width] = ink
    widths = np.asarray([width], dtype=np.int64)
    return tensor, widths


def decode_indra_ctc(ids, chars: list[str]) -> str:
    """Indra rec_rtl model outputs frame-level greedy CTC IDs, visual order."""
    previous = None
    tokens = []
    for item in ids:
        idx = int(item)
        if idx < 0 or idx > len(chars):
            raise ValueError(f"Indra model index {idx} outside RTL vocabulary")
        if idx and idx != previous:
            tokens.append(chars[idx - 1])
        previous = idx
    visual = "".join(tokens)
    return flip(visual) if has_rtl(visual) else visual


def main() -> int:
    p = argparse.ArgumentParser(
        description="Research-only Indra RTL ONNX OCR on local one-line Urdu crops"
    )
    p.add_argument("--line", type=Path, action="append", required=True)
    p.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--threshold", type=int, default=0,
                   help="0 original, or 145/170 for experimental in-memory black/white")
    p.add_argument("--show-text", action="store_true",
                   help="Display PRIVATE OCR on phone, never upload unredacted results")
    args = p.parse_args()
    if not 1 <= args.threads <= 16:
        p.error("--threads must be 1..16")
    if args.threshold and not 1 <= args.threshold <= 254:
        p.error("--threshold must be 0..254")
    model_file = args.model_dir / "rec_rtl.onnx"
    meta_file = args.model_dir / "meta.json"
    if not model_file.is_file() or not meta_file.is_file():
        p.error("RTL model files missing; run bash scripts/setup_indra_rtl_termux.sh")
    for line in args.line:
        if not line.is_file():
            p.error(f"Missing local crop: {line}")
    try:
        import numpy as np
        import onnxruntime as ort
        from PIL import Image

        alphabet = load_rtl_characters(meta_file)
        options = ort.SessionOptions()
        options.intra_op_num_threads = args.threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(
            str(model_file), sess_options=options, providers=["CPUExecutionProvider"]
        )
        ins = {x.name: x for x in session.get_inputs()}
        outs = {x.name: x for x in session.get_outputs()}
        if not {"x", "widths"} <= set(ins):
            raise ValueError(f"Indra ONNX model inputs changed: {list(ins)}")
        if not {"ids", "conf", "lengths"} <= set(outs):
            raise ValueError(f"Indra model outputs changed: {list(outs)}")
    except Exception as exc:
        print(f"ERROR loading Indra RTL model: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print("Indra OCR RTL-only ONNX model loaded successfully.")
    print(f"CPU threads={args.threads}; threshold={args.threshold}; model-specific chars={len(alphabet)}")
    print("No Tesseract, PaddleOCR, UTRNet, OCR uploads, private output files or automatic correction.")
    print("Research/evaluation use only; check modified OpenRAIL-M weights licence.")
    for n, line in enumerate(args.line, 1):
        try:
            with Image.open(line) as img:
                x, widths = prepare_ink(img, np, Image, threshold=args.threshold)
            before = perf_counter()
            id_array, conf_array, lengths_array = session.run(
                ["ids", "conf", "lengths"], {"x": x, "widths": widths}
            )
            elapsed_ms = (perf_counter() - before) * 1000
            length = int(lengths_array[0])
            indices = id_array[0, :length].tolist()
            result = decode_indra_ctc(indices, alphabet)
            # Mean confidence is a *model score*, not actual OCR accuracy.
            prob = float(np.mean(conf_array[0, :length])) if length else 0.0
        except Exception as exc:
            print(f"Line {n}: ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        print(f"Line {n}: width={int(widths[0])}, {len(result)} chars, "
              f"{elapsed_ms:.1f} ms ONNX CPU; model score={prob:.3f} (NOT accuracy)")
        if args.show_text:
            print("  PRIVATE OCR:", result or "[empty]")
    print("Only benchmarked; all names/numbers require image-based verification.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

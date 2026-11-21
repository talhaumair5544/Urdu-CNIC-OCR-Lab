#!/usr/bin/env python3
"""Standalone local Urdu printed-line OCR with official PaddleOCR PP-OCRv5 ONNX.

Not Tesseract, not UTRNet, not an Internet OCR service. Author's Apache-2.0
model. Requires Termux python-onnxruntime, python-numpy, python-pillow.
Only user-reviewed one-line images are processed; no network requests, uploads,
log files or automatic address modifications.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import re
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "ppocrv5-urdu" / "inference.onnx"
DEFAULT_DICT = ROOT / "reference" / "models" / "ppocrv5_arabic_dict.txt"
MIN_WIDTH = 320
HEIGHT = 48


def load_dictionary(path: Path) -> list[str]:
    """Official ppocrv5_arabic_dict.txt; CTC class zero is reserved for blank."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing PaddleOCR dictionary: {path}")
    entries = path.read_text(encoding="utf-8-sig").splitlines()
    if not entries or any(not entry for entry in entries):
        raise ValueError("PaddleOCR dictionary contains missing/empty entries")
    if len(entries) < 500 or len(entries) > 1200:
        raise ValueError("Unexpected PaddleOCR Arabic v5 dictionary size")
    return entries


def paddle_reverse(text: str) -> str:
    """Mirror PaddleOCR's Arabic CTC pred_reverse, preserve Latin/digit runs.

    PaddleOCR trains RTL recognition in visual order, and its official
    postprocessor reverses runs but preserves each [a-zA-Z0-9 :*./%+-] run.
    """
    parts = []
    latin = ""
    for char in text:
        if re.search(r"[a-zA-Z0-9 :*./%+-]", char):
            latin += char
        else:
            if latin:
                parts.append(latin)
                latin = ""
            parts.append(char)
    if latin:
        parts.append(latin)
    return "".join(parts[::-1])


def decode_ctc(indices, chars: list[str], n_classes: int, rtl: bool = True) -> str:
    """No silent class-dictionary mismatches; preserve OCR result as decoded."""
    if n_classes == len(chars) + 1:
        alphabet = chars
    elif n_classes == len(chars) + 2 and " " not in chars:
        # Some PaddleOCR releases include use_space_char=True.
        alphabet = chars + [" "]
    else:
        raise ValueError(
            f"Model output has {n_classes} classes but dictionary has "
            f"{len(chars)} symbols; must use matching model + dictionary"
        )
    out = []
    previous = None
    for value in indices:
        idx = int(value)
        if idx < 0 or idx >= n_classes:
            raise ValueError("Invalid CTC label index")
        if idx > 0 and idx != previous:
            out.append(alphabet[idx - 1])
        previous = idx
    result = "".join(out)
    return paddle_reverse(result) if rtl else result


def choose_width(size: tuple[int, int], max_width: int = 960,
                 model_fixed_width: int | None = None) -> int:
    """Use native aspect ratio when ONNX width is dynamic, avoid squeezed lines."""
    width, height = size
    if width < 8 or height < 8:
        raise ValueError("Image too small")
    if max_width < MIN_WIDTH or max_width > 3200 or max_width % 32:
        raise ValueError("Max width must be a multiple of 32 in 320..3200")
    if model_fixed_width:
        return model_fixed_width
    needed = math.ceil((HEIGHT * width / height) / 32) * 32
    return min(max_width, max(MIN_WIDTH, needed))


def preprocess(image_path: Path, width: int, np, Image):
    """PaddleOCR RecResizeImg RGB->BGR and normalization to [-1,1], zero-pad."""
    if width < MIN_WIDTH or width % 32:
        raise ValueError("Invalid PaddleOCR recognition image width")
    with Image.open(image_path) as original:
        image = original.convert("RGB")
        image_w, image_h = image.size
        resized_w = min(width, max(1, math.ceil(HEIGHT * image_w / image_h)))
        resized = image.resize((resized_w, HEIGHT), Image.Resampling.BILINEAR)
        # OpenCV's cv2.imread returns BGR; PaddleOCR model was trained with BGR.
        rgb = np.asarray(resized, dtype=np.float32)
        bgr = rgb[:, :, ::-1].copy()
        transformed = (bgr.transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
        padded = np.zeros((1, 3, HEIGHT, width), dtype=np.float32)
        padded[0, :, :, :resized_w] = transformed
    return padded


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Offline PP-OCRv5 Arabic/Urdu recognition from private one-line CNIC crops"
    )
    parser.add_argument("--line", type=Path, action="append", required=True,
                        help="Local one-line image; repeat for every line")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--dictionary", type=Path, default=DEFAULT_DICT)
    parser.add_argument("--max-width", type=int, default=960,
                        help="Dynamic input width cap; 960 by default")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--show-text", action="store_true",
                        help="Print PRIVATE text on phone; redact before sharing")
    parser.add_argument("--raw-visual-order", action="store_true",
                        help="Diagnostic only: do not apply PaddleOCR RTL postprocessing")
    args = parser.parse_args()
    if not 1 <= args.threads <= 16:
        parser.error("--threads must be 1..16")
    if not args.model.is_file():
        parser.error("ONNX model missing. Run: bash scripts/setup_ppocrv5_urdu_termux.sh")
    for line in args.line:
        if not line.is_file():
            parser.error(f"Crop image missing: {line}")
    try:
        choose_width((400, 48), args.max_width)
        chars = load_dictionary(args.dictionary)
        import numpy as np
        import onnxruntime as ort
        from PIL import Image
    except (ImportError, ValueError, FileNotFoundError) as exc:
        parser.error(f"Dependency or model dictionary error: {exc}")

    try:
        options = ort.SessionOptions()
        options.intra_op_num_threads = args.threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(
            str(args.model), sess_options=options, providers=["CPUExecutionProvider"]
        )
        inputs = session.get_inputs()
        if len(inputs) != 1:
            raise ValueError(f"Expected one OCR image input, got {len(inputs)}")
        input_info = inputs[0]
        shape = input_info.shape
        if len(shape) != 4:
            raise ValueError(f"Unexpected input shape: {shape}")
        if isinstance(shape[1], int) and shape[1] != 3:
            raise ValueError(f"Expected three BGR input channels; model shape {shape}")
        if isinstance(shape[2], int) and shape[2] != HEIGHT:
            raise ValueError(f"Expected height {HEIGHT}, model shape {shape}")
        fixed_width = shape[3] if isinstance(shape[3], int) else None
        if fixed_width is not None and fixed_width % 32:
            raise ValueError(f"Unexpected fixed model input width: {fixed_width}")
    except Exception as exc:
        print("Model initialization failed:", type(exc).__name__, exc, file=sys.stderr)
        return 2

    print("PP-OCRv5 Arabic/Urdu ONNX model loaded on CPU.")
    print(f"Provider: CPUExecutionProvider; threads={args.threads}; input_shape={shape}")
    print("No Tesseract, UTRNet, network requests, private output files or auto-correction.")
    if fixed_width:
        print(f"Model has fixed input width {fixed_width}; using it instead of max-width.")
    for index, path in enumerate(args.line, start=1):
        try:
            with Image.open(path) as im:
                width = choose_width(im.size, args.max_width, fixed_width)
            data = preprocess(path, width, np, Image)
            start = perf_counter()
            outputs = session.run(None, {input_info.name: data})
            ms = (perf_counter() - start) * 1000
            if not outputs:
                raise ValueError("Model returned no outputs")
            probabilities = np.asarray(outputs[0])
            if probabilities.ndim != 3 or probabilities.shape[0] != 1:
                raise ValueError(f"Unexpected output shape: {probabilities.shape}")
            predictions = probabilities[0].argmax(axis=1)
            recognized = decode_ctc(
                predictions.tolist(), chars, probabilities.shape[2],
                rtl=not args.raw_visual_order,
            )
        except Exception as exc:
            print(f"Line {index}: ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        print(f"Line {index}: width={width}, {len(recognized)} chars, {ms:.1f} ms ONNX CPU")
        if args.show_text:
            print("  PRIVATE OCR:", recognized or "[empty result]")
    print("Recognition only. Check all digits against the image; geographic hints never fill missing words.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

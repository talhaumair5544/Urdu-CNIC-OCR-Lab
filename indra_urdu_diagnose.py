#!/usr/bin/env python3
"""Private Android Indra RTL OCR *diagnostic*, not an auto-corrector.

Try safe, reversible in-memory line variants to distinguish low horizontal
resolution, background texture and line-bleed effects. Different candidate
texts are NOT combined, ranked as accuracy, or written to disk.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from time import perf_counter

from indra_urdu_onnx import (
    MODEL_DIR, LINE_HEIGHT, decode_indra_ctc, load_rtl_characters, prepare_ink,
)
from ppocrv5_urdu_clean_diagnose import crop_height, whiten_security_pattern
from ppocrv5_urdu_diagnose import tile_boxes


def make_variants(image):
    """In-memory variants in fixed order; operators must check clipped glyphs.

    All tile boxes are RTL reading order; overlap can repeat partial words.
    """
    yield "01_full_original", image, None
    cropped = crop_height(image, 0.08, 0.82)
    yield "02_trimmed_grayscale", cropped, None
    clean145 = whiten_security_pattern(cropped, 145)
    clean170 = whiten_security_pattern(cropped, 170)
    yield "03_trimmed_bw145", clean145, None
    yield "04_trimmed_bw170", clean170, None
    yield "05_trimmed_bw145_stretch480", clean145, 480
    yield "06_trimmed_bw145_stretch640", clean145, 640
    yield "07_trimmed_bw170_stretch640", clean170, 640
    for rank, box in tile_boxes(*clean145.size, 2, overlap_fraction=0.08):
        yield f"08_bw145_tile{rank}_stretch400", clean145.crop(box), 400


def prepare_variant(image, np, Image, forced_width=None):
    """Exactly reuse Indra input processing except optional x stretching."""
    if forced_width is None:
        return prepare_ink(image, np, Image)
    if not isinstance(forced_width, int) or forced_width < 32 or forced_width > 2048:
        raise ValueError("Forced width must be integer 32..2048")
    if forced_width % 8:
        raise ValueError("Forced width must be multiple of eight")
    if image.width < 8 or image.height < 8:
        raise ValueError("Image too small")
    gray = image.convert("L").resize(
        (forced_width, LINE_HEIGHT), Image.Resampling.BILINEAR
    )
    ink = 1.0 - np.asarray(gray, dtype=np.float32) / 255.0
    x = np.zeros((1, 1, LINE_HEIGHT, forced_width), dtype=np.float32)
    x[0, 0] = ink
    return x, np.asarray([forced_width], dtype=np.int64)


def recognition_from_outputs(id_array, conf_array, lengths_array, alphabet, np):
    """Greedy decoding, without guessing missing digits or words."""
    length = int(lengths_array[0])
    if length < 0 or length > id_array.shape[1] or length > conf_array.shape[1]:
        raise ValueError("Malformed CTC output lengths")
    text = decode_indra_ctc(id_array[0, :length].tolist(), alphabet)
    score = float(np.mean(conf_array[0, :length])) if length else 0.0
    return text, score


def main() -> int:
    p = argparse.ArgumentParser(
        description="Compare Indra RTL OCR on original/tight/background/width variants"
    )
    p.add_argument("--line", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--show-text", action="store_true",
                   help="Show PRIVATE candidate text only in your phone terminal")
    args = p.parse_args()
    if not 1 <= args.threads <= 16:
        p.error("--threads must be 1..16")
    model_path = args.model_dir / "rec_rtl.onnx"
    meta_path = args.model_dir / "meta.json"
    if not args.line.is_file() or not model_path.is_file() or not meta_path.is_file():
        p.error("Local cropped line or Indra model missing. See INDRA_URDU_SETUP.md")
    try:
        import numpy as np
        import onnxruntime as ort
        from PIL import Image
        alphabet = load_rtl_characters(meta_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = args.threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        inputs = {x.name: x for x in session.get_inputs()}
        outputs = {x.name: x for x in session.get_outputs()}
        if not {"x", "widths"} <= inputs.keys() or not {
            "ids", "conf", "lengths"
        } <= outputs.keys():
            raise ValueError("This Indra checkpoint uses an unsupported interface")
        with Image.open(args.line) as img:
            original = img.convert("RGB")
    except Exception as e:
        print(f"ERROR loading Indra diagnostic: {type(e).__name__}: {e}", file=sys.stderr)
        return 2

    print("Indra RTL local-only diagnostic. Model, images and OCR stay on this phone.")
    print("No files saved. No auto-selected corrections. Model score != text accuracy.")
    print("Caution: vertical crop may clip Urdu dots/tails; tiles may duplicate words.")
    print(f"Source size={original.width}x{original.height}; threads={args.threads}")
    for label, image, forced_width in make_variants(original):
        try:
            tensor, widths = prepare_variant(
                image, np, Image, forced_width=forced_width
            )
            start = perf_counter()
            prediction = session.run(
                ["ids", "conf", "lengths"], {"x": tensor, "widths": widths}
            )
            milliseconds = (perf_counter() - start) * 1000
            text, score = recognition_from_outputs(
                *prediction, alphabet, np
            )
        except Exception as e:
            print(f"{label}: ERROR {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        print(
            f"{label}: width={int(widths[0])}, chars={len(text)}, "
            f"{milliseconds:.1f} ms, model_score={score:.3f} (not accuracy)"
        )
        if args.show_text:
            print("  PRIVATE OCR:", text or "[empty]")
    print("Only human inspection of the original image can verify Urdu spelling/digits.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

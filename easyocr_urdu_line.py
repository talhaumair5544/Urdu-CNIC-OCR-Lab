#!/usr/bin/env python3
"""Local-only EasyOCR Arabic-g1 *recognition* experiment for Urdu line crops.

Uses OFFICIAL EasyOCR Arabic Urdu/Persian/Uyghur pretrained weights, the exact
generation1 recognizer (without torchvision import), and CTC greedy decoding.
No detector or OCR network/cloud requests. No private text/images saved.
EasyOCR copyright JaidedAI contributors, licensed Apache 2.0.
"""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import sys
from time import perf_counter

from easyocr_arabic_config import CHARACTERS, WEIGHTS_FILE, WEIGHTS_MD5
from vendor_indra_rtl import flip, has_rtl

ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / "models" / "easyocr-arabic-g1" / WEIGHTS_FILE
LINE_HEIGHT = 64


def weight_is_verified(path: Path) -> bool:
    """Always authenticate pretrained checkpoint against upstream MD5."""
    if not path.is_file():
        return False
    md5 = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            md5.update(chunk)
    return md5.hexdigest() == WEIGHTS_MD5


def easyocr_input(path: Path, np, torch, Image, *, max_width: int = 960):
    """Replicate official EasyOCR 64-high bicubic resize + right-edge pad.

    The resize preserves aspect ratio up to max_width; alternate widths are
    experiments and are not chosen automatically.
    """
    if max_width < 128 or max_width > 2048 or max_width % 32:
        raise ValueError("Width must be a multiple of 32 in 128..2048")
    with Image.open(path) as opened:
        img = opened.convert("L")
        w, h = img.size
        if min(w, h) < 8:
            raise ValueError("Line crop too small")
        resized_w = min(max_width, max(1, math.ceil(w / h * LINE_HEIGHT)))
        resized = img.resize((resized_w, LINE_HEIGHT), Image.Resampling.BICUBIC)
        arr = (np.asarray(resized, np.float32) / 255.0 - 0.5) / 0.5
        arr = np.pad(arr, ((0, 0), (0, max_width - resized_w)), mode="edge")
    return torch.from_numpy(arr.copy()).reshape(1, 1, LINE_HEIGHT, max_width)


def greedy_ctc(ids, alphabet: str) -> str:
    """Mirror upstream CTCLabelConverter.decode_greedy (blank=0)."""
    previous = None
    out = []
    for item in ids:
        token = int(item)
        if token < 0 or token > len(alphabet):
            raise ValueError("Prediction outside EasyOCR character vocabulary")
        if token > 0 and token != previous:
            out.append(alphabet[token - 1])
        previous = token
    return "".join(out)


def main() -> int:
    p = argparse.ArgumentParser(
        description="Offline EasyOCR Urdu recognition only; no image uploads"
    )
    p.add_argument("--line", action="append", type=Path, required=True,
                   help="Single locally cropped Urdu text line; repeat")
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--max-width", type=int, default=960)
    p.add_argument("--show-text", action="store_true",
                   help="Show PRIVATE OCR on device; redact before sharing")
    args = p.parse_args()
    if args.threads < 1 or args.threads > 16:
        p.error("Threads must be 1..16")
    if not weight_is_verified(args.weights):
        p.error("EasyOCR arabic.pth missing or MD5 invalid; run bash scripts/setup_easyocr_urdu_termux.sh")
    for path in args.line:
        if not path.is_file():
            p.error(f"Missing cropped line image: {path}")
    try:
        import numpy as np
        import torch
        from PIL import Image
        from easyocr_arabic_puretorch import Model

        torch.set_num_threads(args.threads)
        model = Model(input_channel=1, output_channel=512,
                      hidden_size=512, num_class=len(CHARACTERS) + 1).cpu()
        checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict):
            raise ValueError("Unexpected pretrained checkpoint format")
        if isinstance(checkpoint.get("state_dict"), dict):
            checkpoint = checkpoint["state_dict"]
        keys = list(checkpoint)
        if not all(isinstance(key, str) for key in keys):
            raise ValueError("Unexpected checkpoint key")
        if all(key.startswith("module.") for key in keys):
            checkpoint = {key[len("module."):]: val for key, val in checkpoint.items()}
        model.load_state_dict(checkpoint, strict=True)
        model.eval()
    except Exception as exc:
        print(f"ERROR loading EasyOCR Arabic: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("Strict checkpoint load failed; do NOT disable verification.", file=sys.stderr)
        return 2

    print("Official EasyOCR Arabic-g1 Urdu-capable pretrained recognition loaded.")
    print(f"CPU threads={args.threads}; line height={LINE_HEIGHT}; max width={args.max_width}")
    print("Weights MD5 verified. No Tesseract, PaddleOCR, UTRNet or Indra inference.")
    print("Image and OCR text stay on phone; no address auto-correction.")
    for n, path in enumerate(args.line, start=1):
        try:
            tensor = easyocr_input(
                path, np, torch, Image, max_width=args.max_width
            )
            before = perf_counter()
            with torch.inference_mode():
                scores = model(tensor, None)
                ids = scores.argmax(dim=2)[0].tolist()
            duration_ms = (perf_counter() - before) * 1000
            raw = greedy_ctc(ids, CHARACTERS)
            # Official EasyOCR applies bidi.get_display to the Arabic output.
            # This lightweight port prints both raw and approximate RTL-reordered
            # form, but DOES NOT select one as correct automatically.
            rtl_candidate = flip(raw) if has_rtl(raw) else raw
        except Exception as exc:
            print(f"Line {n}: ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        print(f"Line {n}: chars={len(raw)}, inference={duration_ms:.1f} ms")
        if args.show_text:
            print("  PRIVATE RAW CTC:", raw or "[empty]")
            print("  PRIVATE RTL REVIEW:", rtl_candidate or "[empty]")
    print("Neither candidate is verified; check original image and every digit.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Read-only offline UTRNet-Small SECOND OPINION on ONE validated Urdu crop.

Separate research lab only; UTRNet upstream noncommercial terms apply.
Existing local PyTorch checkpoint, no downloads or networking.
No automatic text correction, district guessing, DB writes, or trust claims.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from time import perf_counter

from ollama_vision_cnic_offline import find_images, URDU_KEYS
from utrnet_large_infer import DEFAULT_UPSTREAM, SUPPORTED_WIDTHS, glyphs_from_file
from utrnet_small_infer import SMALL_WEIGHTS, prepare_small_options


APPROVED_FIELDS = ("current_1", "current_2", "permanent_1", "permanent_2")


def verify_local_model(upstream: Path, weights: Path) -> None:
    """Check availability before opening any private crop."""
    if not (upstream / "model.py").is_file() or not (upstream / "UrduGlyphs.txt").is_file():
        raise FileNotFoundError("UTRNet author source/glyphs not installed locally")
    if not weights.is_file() or weights.stat().st_size < 1024 * 1024:
        raise FileNotFoundError("UTRNet-Small weights not installed locally")


def open_local_preview(path: Path) -> None:
    """Display the exact selected crop at 1x and 3x; NO photo is saved."""
    import tkinter as tk
    from PIL import Image, ImageTk
    with Image.open(path) as inp:
        original = inp.convert("RGB")
    w, h = original.size
    if w < 8 or h < 8 or w * h > 8_000_000:
        raise ValueError("Unsafe crop dimensions")
    root = tk.Tk()
    root.title("PRIVATE OCR LAB - Original Urdu crop visual review")
    root.geometry("1100x460")
    root.minsize(500, 270)
    tk.Label(root, text="Verify EVERY printed letter, first/last strokes, and cropped edges. Close window to run OCR.",
             font=("Segoe UI", 11), wraplength=1000).pack(pady=9)
    canvas = tk.Canvas(root, highlightthickness=0)
    canvas.pack(fill="both", expand=True)
    xscroll = tk.Scrollbar(root, orient="horizontal", command=canvas.xview)
    xscroll.pack(fill="x")
    canvas.configure(xscrollcommand=xscroll.set)
    scale = 3
    enlarged = original.resize((w*scale, h*scale), Image.Resampling.NEAREST)
    img1 = ImageTk.PhotoImage(original, master=root)
    img3 = ImageTk.PhotoImage(enlarged, master=root)
    canvas.create_text(12, 15, anchor="nw", text=f"ORIGINAL 1x: {w}x{h}", font=("Segoe UI", 10, "bold"))
    canvas.create_image(12, 40, image=img1, anchor="nw")
    canvas.create_text(12, h+60, anchor="nw", text="PIXEL ZOOM 3x (NO new detail)", font=("Segoe UI", 10, "bold"))
    canvas.create_image(12, h+85, image=img3, anchor="nw")
    canvas.configure(scrollregion=(0,0,max(1120,w*scale+30),h*4+115))
    canvas._private_keepalive = (img1, img3)
    tk.Button(root, text="Close inspection / Continue local OCR", command=root.destroy).pack(pady=6)
    root.mainloop()


def format_safe_result(field: str, raw: str, load_s: float, infer_s: float,
                       show_text: bool, output=print) -> bool:
    """No private text printed unless the user explicitly opted in locally."""
    if field not in APPROVED_FIELDS:
        raise ValueError("Non-Urdu field rejected")
    output("UTRNET_RESULT:", field)
    output(f"MODEL_LOAD_SECONDS: {load_s:.2f}")
    output(f"INFERENCE_SECONDS: {infer_s:.3f}")
    output(f"CHARACTERS: {len(raw)}")
    output("OCR TEXT:", raw if show_text else "[PRIVATE OCR HIDDEN]")
    output("UNVERIFIED: compare every letter/digit against printed image.")
    output("No automatic correction or address database update.")
    return bool(raw.strip())


def run_utrnet_one(field: str, *, mode: str = "official", width: int = 400,
                   threads: int = 4, show_text: bool = False,
                   preview: bool = False, upstream: Path = DEFAULT_UPSTREAM,
                   weights: Path = SMALL_WEIGHTS,
                   paths: dict[str, Path] | None = None, output=print,
                   recognizer=None) -> bool:
    if field not in APPROVED_FIELDS or field not in URDU_KEYS:
        raise ValueError("Only four approved Urdu text-line roles allowed")
    if mode not in ("fast", "official") or width not in SUPPORTED_WIDTHS:
        raise ValueError("Invalid recognizer mode or width")
    if not 1 <= threads <= 16:
        raise ValueError("Threads must be 1..16")
    verify_local_model(upstream, weights)
    selected = paths if paths is not None else find_images(scope="back")
    if field not in selected:
        raise ValueError("Missing validated Urdu role")
    path = Path(selected[field])
    if not path.is_file():
        raise FileNotFoundError("Selected private crop unavailable")
    output("=== OFFLINE SINGLE URDU LINE - UTRNET-SMALL SECOND OPINION ===")
    output("Field:", field)
    output("Only selected validated crop; original pixels unchanged.")
    output("No Ollama request, internet access, database writes or model downloads.")
    output(f"Mode: {mode}; width={width}; CPU threads={threads}")
    if preview:
        output("Visual inspection is local only. Closing preview continues OCR.")
        open_local_preview(path)
    start=perf_counter()
    if recognizer is not None:
        raw, infer_s = recognizer(path)
        load_s = perf_counter() - start - infer_s
    else:
        import numpy as np
        import torch
        from PIL import Image
        from smart_hybrid_utrnet import load_checkpoint
        from geo_utrnet_offline import run_recognition
        torch.set_num_threads(threads)
        glyphs = glyphs_from_file(upstream / "UrduGlyphs.txt")
        model = load_checkpoint(
            upstream, weights,
            prepare_small_options(len(glyphs) + 1, width), torch,
        )
        load_s = perf_counter() - start
        raw, infer_s = run_recognition(
            model, path, width, glyphs, torch, np, Image, mode
        )
    return format_safe_result(field, raw, max(0,load_s), infer_s, show_text, output)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Private lab comparison: UTRNet-Small vs previous Qwen Urdu line"
    )
    parser.add_argument("--field", required=True, choices=APPROVED_FIELDS)
    parser.add_argument("--mode", choices=("fast","official"), default="official")
    parser.add_argument("--width", type=int, choices=SUPPORTED_WIDTHS, default=400)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--show-text", action="store_true",
                        help="Show PRIVATE OCR result locally; do NOT paste personal address")
    parser.add_argument("--preview", action="store_true",
                        help="Show selected private image locally at original and pixel zoom")
    args=parser.parse_args()
    try:
        return 0 if run_utrnet_one(
            args.field, mode=args.mode, width=args.width,
            threads=args.threads, show_text=args.show_text, preview=args.preview,
        ) else 2
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print("UTRNET_COMPARE_FAILED: "+type(exc).__name__+
              " (private image/text/path suppressed)", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

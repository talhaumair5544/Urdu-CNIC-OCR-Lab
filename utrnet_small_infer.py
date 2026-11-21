#!/usr/bin/env python3
"""Local-only research UTRNet-Small (UNet + DBiLSTM + CTC) inference.

Compare Small against Large on the SAME checked Urdu text-line crops.
Author's research-only/noncommercial licence applies. No uploads or logs.
Official weights must be downloaded by the operator into ignored models/.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
from time import perf_counter

from utrnet_large_infer import (
    ROOT, DEFAULT_UPSTREAM, build_input, ctc_decode,
    forward_fast_no_dropout, forward_fast_profiled,
    glyphs_from_file, prepare_model_options, SUPPORTED_WIDTHS,
)

SMALL_WEIGHTS = ROOT / "models" / "utrnet-small" / "best_norm_ED.pth"


def prepare_small_options(num_class: int, img_width: int = 400):
    """UTRNet-Small paper uses U-Net rather than Large's HRNet."""
    opt = prepare_model_options(num_class, img_width)
    opt.FeatureExtraction = "UNet"
    opt.output_channel = 512
    return opt


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Research only: compare genuine UTRNet-Small on local Urdu lines"
    )
    parser.add_argument("--line", type=Path, action="append", required=True,
                        help="Local Urdu text-line crop; can repeat")
    parser.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM)
    parser.add_argument("--weights", type=Path, default=SMALL_WEIGHTS)
    parser.add_argument("--mode", choices=["official", "fast"], default="fast",
                        help="fast bypasses author's stochastic dropout ensemble")
    parser.add_argument("--img-width", type=int, choices=SUPPORTED_WIDTHS, default=320,
                        help="Experimental width; 400 is authors' original")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--profile", action="store_true",
                        help="Show stage timings, requires --mode fast")
    parser.add_argument("--show-text", action="store_true",
                        help="Reveal private text in local terminal only")
    args = parser.parse_args()

    if not 1 <= args.threads <= 16:
        parser.error("--threads must be from 1 to 16")
    if args.profile and args.mode != "fast":
        parser.error("--profile requires --mode fast")
    if not args.upstream.is_dir() or not (args.upstream / "model.py").is_file():
        parser.error("UTRNet official source missing; see UTRNET_LARGE_SETUP.md")
    if not args.weights.is_file() or args.weights.stat().st_size < 1024 * 1024:
        parser.error("UTRNet-Small weights missing; see UTRNET_SMALL_SETUP.md")
    for path in args.line:
        if not path.is_file():
            parser.error(f"Image not found: {path}")

    try:
        import numpy as np
        import torch
        from PIL import Image
    except ImportError as exc:
        parser.error(f"Python neural runtime missing: {exc}")
    try:
        torch.set_num_threads(args.threads)
        chars = glyphs_from_file(args.upstream / "UrduGlyphs.txt")
        sys.path.insert(0, str(args.upstream))
        from model import Model  # Official model architecture.
        opts = prepare_small_options(len(chars) + 1, args.img_width)
        model = Model(opts).to("cpu")
        checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
        if isinstance(checkpoint, dict) and isinstance(checkpoint.get("state_dict"), dict):
            checkpoint = checkpoint["state_dict"]
        model.load_state_dict(checkpoint, strict=True)
        model.eval()
    except Exception as exc:
        print(f"ERROR loading Small model: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("Verify weights belong to the author's UTRNet-Small UNet architecture.",
              file=sys.stderr)
        return 2

    print("UTRNet-Small UNet/DBiLSTM/CTC checkpoint loaded successfully.")
    print(f"CPU threads={args.threads}; width={args.img_width}; mode={args.mode}")
    print("Local research only. No Tesseract, no network requests or private logs.")
    print("The experimental fast pass may differ from official dropout ensemble.")
    for number, path in enumerate(args.line, 1):
        try:
            tensor = build_input(path, torch, np, Image, width=args.img_width)
            np.random.seed(0)
            torch.manual_seed(0)
            t0 = perf_counter()
            stages = None
            with torch.inference_mode():
                if args.profile:
                    scores, stages = forward_fast_profiled(model, tensor)
                elif args.mode == "fast":
                    scores = forward_fast_no_dropout(model, tensor)
                else:
                    scores = model(tensor)
                indexes = scores.argmax(dim=2)[0].tolist()
            elapsed = (perf_counter() - t0) * 1000
            text = ctc_decode(indexes, chars)
        except Exception as exc:
            print(f"Line {number}: ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        print(f"Line {number}: {len(text)} characters, {elapsed:.1f} ms CPU inference")
        if stages:
            for key, value in stages.items():
                display_key = "unet_ms" if key == "hrnet_ms" else key
                print(f"  {display_key}: {value:.1f} ms")
        if args.show_text:
            print("  PRIVATE OCR:", text if text else "[empty]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Offline manually-reviewable single-line crops (no OCR / uploads).

Normalized boxes are proposed starting positions, NOT verified coordinates.
Termux: pkg install python-pillow -y
"""
from __future__ import annotations
import argparse
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
DEFAULT_CANDIDATES = {
    "current_1": (0.00, 0.04, 0.69, 0.10),
    "current_2": (0.00, 0.15, 0.69, 0.10),
    "permanent_1": (0.00, 0.26, 0.69, 0.10),
    "permanent_2": (0.00, 0.37, 0.69, 0.10),
}


def box_from_fraction(size: tuple[int, int], fractions: tuple[float, ...]) -> tuple[int, int, int, int]:
    if len(fractions) != 4:
        raise ValueError("Require x,y,width,height")
    x,y,w,h = fractions
    if not all(0 <= f <= 1 for f in fractions) or w <= 0 or h <= 0 or x+w>1 or y+h>1:
        raise ValueError("Invalid normalized crop rectangle")
    W,H=size
    box=(round(x*W),round(y*H),round((x+w)*W),round((y+h)*H))
    if box[2]<=box[0] or box[3]<=box[1]:
        raise ValueError("Empty crop")
    return box


def parse_box(value: str) -> tuple[str, tuple[float, ...]]:
    try:
        label, numeric=value.split(":",1)
        floats=tuple(float(s.strip()) for s in numeric.split(","))
        box_from_fraction((1000,1000),floats)
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("Use LABEL:x,y,width,height (fractions from 0 to 1)") from exc
    if not label.replace("_", "").isalnum() or not label.isascii() or len(label)>32:
        raise argparse.ArgumentTypeError("Label must use ASCII letters/numbers/underscores")
    return label,floats


def main() -> int:
    parser=argparse.ArgumentParser(description="Local Urdu CNIC line-crop preview, NO OCR")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--box", action="append", type=parse_box,
                        help="Override boxes, e.g. address_1:0.01,0.10,0.65,0.08; repeat")
    args=parser.parse_args()
    if not args.image.is_file():
        parser.error("Input image missing")
    zones=args.box if args.box else list(DEFAULT_CANDIDATES.items())
    labels=[label for label,_ in zones]
    if len(labels)!=len(set(labels)):
        parser.error("Duplicate crop label")
    out=ROOT / "outputs" / "utrnet_line_crops"
    out.mkdir(parents=True, exist_ok=True)
    with Image.open(args.image) as source_file:
        image=source_file.convert("RGB")
        W,H=image.size
        debug=image.copy()
        draw=ImageDraw.Draw(debug)
        for label,fractions in zones:
            box=box_from_fraction((W,H),fractions)
            draw.rectangle(box,outline="red",width=max(2,W//600))
            draw.text((box[0]+4,box[1]+2),label,fill="red",stroke_width=1,stroke_fill="white")
            dest=out / f"{label}.png"
            image.crop(box).save(dest)
            print(f"{label}: {box} -> {dest}")
        debug.save(out / "overview.jpg", quality=85)
    print("PREVIEW FIRST: open outputs/utrnet_line_crops/overview.jpg")
    print("Boxes are approximate. Do NOT run UTRNet on boxes with 2 lines/cut words/QR.")
    print("No data sent or committed; all outputs are inside ignored outputs/ folder.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

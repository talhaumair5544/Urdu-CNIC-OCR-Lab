#!/usr/bin/env python3
"""Local-only, operator-reviewed single Urdu text-line crops for UTRNet-Large.

Important: profiles are image-layout HYPOTHESES, never proof of which words
are present. Preview each individual crop before running the neural model.
No photos or personal information are uploaded or committed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent

# Generic starting rectangles are retained for backwards compatibility.
DEFAULT_CANDIDATES = {
    "current_1": (0.00, 0.04, 0.69, 0.10),
    "current_2": (0.00, 0.15, 0.69, 0.10),
    "permanent_1": (0.00, 0.26, 0.69, 0.10),
    "permanent_2": (0.00, 0.37, 0.69, 0.10),
}

# Revised specifically after visual review of the user's 3000x1727 preview,
# Nov 21 2026. These are approximate: labels and diacritics need review.
# x>=0.19 avoids a left-side portrait / signature. Each right edge is
# chosen before QR code/numeric area (apart from the address label area).
SAMPLE_2025 = {
    "current_1": (0.19, 0.04, 0.565, 0.103),
    "current_2": (0.19, 0.125, 0.505, 0.115),
    "permanent_1": (0.19, 0.284, 0.565, 0.113),
    "permanent_2": (0.19, 0.394, 0.505, 0.12),
}
PROFILES = {"generic": DEFAULT_CANDIDATES, "sample_2025": SAMPLE_2025}


def box_from_fraction(size: tuple[int, int], fractions: tuple[float, ...]) -> tuple[int, int, int, int]:
    if len(fractions) != 4:
        raise ValueError("Require x,y,width,height")
    x, y, w, h = fractions
    if not all(0 <= f <= 1 for f in fractions) or w <= 0 or h <= 0 or x + w > 1 or y + h > 1:
        raise ValueError("Invalid normalized crop rectangle")
    width, height = size
    box = (
        round(x * width),
        round(y * height),
        round((x + w) * width),
        round((y + h) * height),
    )
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("Empty crop")
    return box


def parse_box(value: str) -> tuple[str, tuple[float, ...]]:
    try:
        label, numbers = value.split(":", 1)
        fractions = tuple(float(s.strip()) for s in numbers.split(","))
        box_from_fraction((1000, 1000), fractions)
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("Use LABEL:x,y,width,height (fractions 0..1)") from exc
    if not label.replace("_", "").isalnum() or not label.isascii() or len(label) > 32:
        raise argparse.ArgumentTypeError("Label must use ASCII letters/numbers/underscores")
    return label, fractions


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reviewable private Urdu text-line crops, no OCR or uploads"
    )
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--profile", choices=sorted(PROFILES),
                        default="generic", help="Crops for this image layout")
    parser.add_argument("--box", action="append", type=parse_box,
                        help="Override with LABEL:x,y,width,height (repeat for each)")
    parser.add_argument("--gallery", action="store_true",
                        help="Copy private JPG previews to shared Download/UTRNet_CNIC_Review")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error("Input image missing")
    zones = args.box if args.box else list(PROFILES[args.profile].items())
    labels = [label for label, _ in zones]
    if len(set(labels)) != len(labels):
        parser.error("Duplicate crop label")

    out = ROOT / "outputs" / "utrnet_line_crops"
    out.mkdir(parents=True, exist_ok=True)
    gallery = Path.home() / "storage" / "shared" / "Download" / "UTRNet_CNIC_Review"
    if args.gallery:
        if not gallery.parent.is_dir():
            parser.error("Android shared storage unavailable. Run termux-setup-storage.")
        gallery.mkdir(parents=True, exist_ok=True)

    with Image.open(args.image) as source:
        full = source.convert("RGB")
        width, height = full.size
        debug = full.copy()
        draw = ImageDraw.Draw(debug)
        for label, fractions in zones:
            box = box_from_fraction((width, height), fractions)
            draw.rectangle(box, outline="red", width=max(2, width // 600))
            draw.text((box[0] + 4, box[1] + 2), label,
                      fill="red", stroke_width=1, stroke_fill="white")
            crop = full.crop(box)
            file_path = out / f"{label}.png"
            crop.save(file_path)
            print(f"{label}: {box} -> {file_path}")
            if args.gallery:
                crop.save(gallery / f"{label}.jpg", "JPEG", quality=95, subsampling=0)

        overview = out / "overview.jpg"
        debug.save(overview, quality=92)
        if args.gallery:
            debug.save(gallery / "overview.jpg", "JPEG", quality=92)

    print(f"Crop profile: {args.profile if not args.box else 'custom boxes'}")
    print("Review: " + str(overview))
    if args.gallery:
        print("Gallery JPG previews: " + str(gallery))
        print("These copies contain private card information. Delete them after inspection.")
    print("Check for clipped letters, 2 lines in a box, portrait/QR overlap.")
    print("Do not infer any address words from CNIC prefix or geographic references.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

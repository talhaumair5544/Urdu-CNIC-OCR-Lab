#!/usr/bin/env python3
"""CNIC back-side two-zone local OCR experiment for Android Termux.

Experimental ROIs are proportions, NOT guaranteed positions; inspect previews.
Requires: pkg install imagemagick tesseract
No neural PaddleOCR is installed by this script. No network requests.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from hybrid_ocr import review_candidates, visible_tokens
from ocr_cli import recognize
from prefix5_hints import hint_for_prefix5

# Fractions of image (x,y,width,height). Excludes the right-side QR zone.
# Current/permanent address coordinates are hypotheses until user verifies.
DEFAULT_ZONES = {
    "current": (0.00, 0.07, 0.69, 0.38),
    "permanent": (0.00, 0.49, 0.69, 0.40),
}


def convert_fractional_crop(width: int, height: int, zone: tuple) -> str:
    """ImageMagick pixel geometry based on bounded normalized rectangle."""
    x, y, w, h = zone
    if not all(0 <= z <= 1 for z in (x, y, w, h)):
        raise ValueError("Crop fractions must be between zero and one")
    if w <= 0 or h <= 0 or x + w > 1.00001 or y + h > 1.00001:
        raise ValueError("Crop must be nonempty and inside the image")
    left = round(x * width)
    top = round(y * height)
    right = min(width, round((x + w) * width))
    bottom = min(height, round((y + h) * height))
    if right <= left or bottom <= top:
        raise ValueError("Crop is too small")
    return f"{right-left}x{bottom-top}+{left}+{top}"


def image_dimensions(source: Path) -> tuple[int, int]:
    result = subprocess.run(
        ["magick", "identify", "-ping", "-format", "%w %h", str(source)],
        capture_output=True, text=True, timeout=40,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "Unable to identify image")
    width, height = map(int, result.stdout.strip().split())
    if width <= 0 or height <= 0:
        raise ValueError("Invalid image dimensions")
    return width, height


def make_crop(source: Path, destination: Path, geometry: str,
              enhancement: str) -> None:
    cmd = ["magick", str(source), "-crop", geometry, "+repage"]
    if enhancement == "enhanced":
        cmd += ["-colorspace", "Gray", "-auto-level", "-resize", "150%",
                "-sharpen", "0x1"]
    else:
        cmd += ["-colorspace", "Gray"]
    cmd += [str(destination)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "Crop failed")


def parse_zone(text: str) -> tuple:
    try:
        values = tuple(float(x.strip()) for x in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use x,y,width,height fractions") from exc
    if len(values) != 4:
        raise argparse.ArgumentTypeError("Use four fractions: x,y,width,height")
    try:
        convert_fractional_crop(1000, 1000, values)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return values


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Tesseract Urdu back-address ROI test, local only"
    )
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prefix5",
                        help="Optional 5-digit registration hint only (not proof of address)")
    parser.add_argument("--current-zone", type=parse_zone, default=DEFAULT_ZONES["current"],
                        help="Override current address x,y,width,height in fractions 0..1")
    parser.add_argument("--permanent-zone", type=parse_zone, default=DEFAULT_ZONES["permanent"],
                        help="Override permanent address x,y,width,height in fractions 0..1")
    parser.add_argument("--show-raw", action="store_true",
                        help="Show private raw OCR text in local terminal; do not share unmasked")
    parser.add_argument("--psm", choices=(6, 11), type=int, default=6)
    args = parser.parse_args()
    source = args.image.expanduser()
    if not source.is_file():
        parser.error(f"Image not found: {source}")
    if args.prefix5:
        try:
            hint_for_prefix5(args.prefix5)
        except ValueError as exc:
            parser.error(str(exc))
    if not shutil.which("magick"):
        print("ERROR: ImageMagick missing. Run: pkg install imagemagick -y",
              file=sys.stderr)
        return 2
    if not shutil.which("tesseract"):
        print("ERROR: Tesseract missing. Run: pkg install tesseract -y",
              file=sys.stderr)
        return 2
    result = subprocess.run(
        ["tesseract", "--list-langs"], capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    if not {"urd", "eng"}.issubset(set(result.stdout.splitlines()[1:])):
        print("ERROR: Tesseract must include urd and eng data.", file=sys.stderr)
        return 2

    try:
        width, height = image_dimensions(source)
    except (RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        print("ERROR:", exc, file=sys.stderr)
        return 2
    out = Path(__file__).resolve().parent / "outputs" / "address_rois"
    out.mkdir(parents=True, exist_ok=True)
    print("Image dimensions:", width, "x", height)
    print("Local crops saved in ignored directory: outputs/address_rois/")
    print("IMPORTANT: Check that BOTH previews contain complete address text.")
    print("This is a Tesseract crop diagnostic, not the neural Urdu model.")

    readable = 0
    for name, rect in (("current", args.current_zone),
                       ("permanent", args.permanent_zone)):
        try:
            geometry = convert_fractional_crop(width, height, rect)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"\n== {name.upper()} address | geometry {geometry} ==")
        for variant in ("gray", "enhanced"):
            destination = out / f"{name}_{variant}.png"
            try:
                make_crop(source, destination, geometry, variant)
                output = recognize(destination, "urd+eng", args.psm)
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                print(f" {variant}: ERROR: {exc}")
                continue
            if output["error"]:
                print(f" {variant}: OCR ERROR: {output['error']}")
                continue
            text = output["text"]
            readable += bool(text)
            print(f" {variant}: chars={len(text)}, urdu_tokens={len(visible_tokens(text))}")
            print("  Local preview:", destination)
            if args.show_raw:
                print("  PRIVATE raw OCR text:", text if text else "[nothing]")
            suggestions = review_candidates(text, args.prefix5, max_results=5)
            if suggestions:
                print("  Suggestions for REVIEW only:")
                for suggestion in suggestions:
                    print("   ", suggestion["candidate"], "(source similarity:",
                          suggestion["reference_similarity"], ")")
            else:
                print("  No reliable geographic candidates; address unchanged.")
    return 0 if readable else 1


if __name__ == "__main__":
    raise SystemExit(main())

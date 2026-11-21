#!/usr/bin/env python3
"""Independent, local-only Urdu CNIC OCR baseline for Termux.

Run: python ocr_cli.py "/path/to/cnic-back.jpg" --side back
Requires: Termux Python, Tesseract, and Urdu traineddata.
No network calls, CNIC images are never uploaded.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys


def recognize(image: Path, languages: str, psm: int) -> dict:
    command = [
        "tesseract", str(image), "stdout",
        "-l", languages, "--oem", "1", "--psm", str(psm),
    ]
    try:
        result = subprocess.run(
            command, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=120,
        )
    except subprocess.TimeoutExpired:
        return {"psm": psm, "text": "", "error": "OCR timed out after 120 seconds"}
    if result.returncode != 0:
        return {
            "psm": psm,
            "text": "",
            "error": result.stderr.strip() or "Tesseract failed",
        }
    return {"psm": psm, "text": result.stdout.strip(), "error": None}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare Urdu CNIC OCR output using multiple Tesseract page modes."
    )
    parser.add_argument("image", type=Path, help="Local JPG/PNG/TIFF file")
    parser.add_argument("--side", choices=["front", "back"], default="back")
    parser.add_argument("--lang", default="urd+eng",
                        help="Tesseract languages, default: urd+eng")
    parser.add_argument("--psm", type=int, nargs="+", default=[6, 11],
                        help="Page segmentation modes (default: 6 11)")
    parser.add_argument("--save", action="store_true",
                        help="Save OCR text as a LOCAL, git-ignored JSON file")
    args = parser.parse_args()

    if shutil.which("tesseract") is None:
        print("ERROR: Tesseract is not installed. Run: pkg install tesseract", file=sys.stderr)
        return 2

    image = args.image.expanduser()
    if not image.is_file():
        print(f"ERROR: Image not found: {image}", file=sys.stderr)
        return 2

    languages = subprocess.run(
        ["tesseract", "--list-langs"],
        capture_output=True, text=True, encoding="utf-8",
        errors="replace", check=False,
    )
    available = set(languages.stdout.splitlines()[1:])
    missing = [lang for lang in args.lang.split("+") if lang not in available]
    if missing:
        print(f"ERROR: Missing Tesseract language data: {', '.join(missing)}", file=sys.stderr)
        print("Install official urd.traineddata and check: tesseract --list-langs", file=sys.stderr)
        return 2

    results = []
    for psm in args.psm:
        result = recognize(image, args.lang, psm)
        results.append(result)
        print("\n" + "=" * 48)
        print(f"CNIC side: {args.side} | OCR language: {args.lang} | PSM: {psm}")
        print("=" * 48)
        if result["error"]:
            print("ERROR:", result["error"])
        else:
            print(result["text"] or "[No text recognized]")

    if args.save:
        output_dir = Path(__file__).resolve().parent / "outputs"
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        destination = output_dir / f"ocr_{args.side}_{timestamp}.json"
        payload = {
            "side": args.side,
            "languages": args.lang,
            "results": results,
        }
        destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved locally: {destination}")
        print("Do not share this file without redacting private CNIC details.")

    return 0 if any(r["text"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

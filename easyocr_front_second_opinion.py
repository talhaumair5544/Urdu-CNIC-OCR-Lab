#!/usr/bin/env python3
"""Windows OFFLINE EasyOCR ENGLISH second opinion for three saved CNIC FRONT crops.

This is an independent research recognizer, NOT a replacement or auto-approval
for PaddleOCR. Recognition is done on operator-saved VALUE-ONLY crops in the
latest valid front_precision session, not on the whole private CNIC photo.

One explicit --prepare-model action may download PUBLIC pretrained EasyOCR
weights. Actual --latest / --session scan uses download_enabled=False and
detector=False (recognition only), so no private images leave the workstation.
No OCR results or photos saved, no external services, no production writes.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import re
import sys
from time import perf_counter

from front_precision_crop_gui import FRONT_FIELDS, PRIVATE_ROOT, front_filename
from front_ppocrv5_english_onnx import parse_cnic

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "easyocr"
NETWORK_DIR = ROOT / "models" / "easyocr_network"


def validate_front_session(folder: Path) -> dict[str, Path]:
    """Fail closed if the three private crop roles or images are missing."""
    folder = Path(folder)
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError("No valid local front precision session directory")
    path = folder / "boxes.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing local session metadata boxes.json")
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError("Unreadable local box metadata") from exc
    if (
        not isinstance(metadata, dict)
        or metadata.get("kind") != "front_three_operator_selected_value_only"
        or metadata.get("box_count") != 3
        or not isinstance(metadata.get("roles"), list)
        or len(metadata["roles"]) != 3
    ):
        raise ValueError("Only completed three-box value-only front sessions are supported")
    found: dict[str, Path] = {}
    for index, (role, _description) in enumerate(FRONT_FIELDS, start=1):
        entry = metadata["roles"][index-1]
        expected = front_filename(index, role)
        if (
            not isinstance(entry, dict)
            or entry.get("serial") != index
            or entry.get("role") != role
            or entry.get("filename") != expected
        ):
            raise ValueError(f"Box {index} role mismatch; do not guess field identity")
        bounds = entry.get("rect")
        if not (
            isinstance(bounds, list) and len(bounds) == 4
            and all(type(n) is int for n in bounds)
            and bounds[2] > bounds[0] and bounds[3] > bounds[1]
        ):
            raise ValueError(f"Box {index} invalid image coordinates")
        image_path = folder / expected
        if (
            not image_path.is_file() or image_path.is_symlink()
            or image_path.stat().st_size < 100
        ):
            raise ValueError(f"Missing or incomplete private crop Box {index}")
        found[role] = image_path
    return found


def latest_front_session(base: Path = PRIVATE_ROOT) -> Path:
    if not base.is_dir():
        raise FileNotFoundError("No front_precision sessions; run front_precision_crop_gui.py first")
    candidates = sorted(
        (folder for folder in base.glob("session_*")
         if folder.is_dir() and not folder.is_symlink()),
        key=lambda folder: (folder.stat().st_mtime_ns, folder.name),
        reverse=True,
    )
    for folder in candidates:
        try:
            validate_front_session(folder)
            return folder
        except (ValueError, OSError):
            continue
    raise FileNotFoundError("No complete 3-box front precision session found")


def masked_ocr(field: str, raw: str, show_text: bool) -> str:
    """NEVER print CNIC number to console; names only by explicit request."""
    if not show_text:
        return "[HIDDEN - use --show-text locally for names only]"
    if field == "cnic":
        return re.sub(r"[0-9]", "X", raw)
    return raw


def result_assessment(field: str, readings: list[str]) -> dict:
    """Shape check is NOT visual verification of any actual ID or name."""
    if field not in {"name", "father", "cnic"} or not readings:
        raise ValueError("Expected named field and at least one OCR reading")
    output = {
        "field": field,
        "distinct_outputs": len(set(readings)),
        "operator_image_review_required": True,
        "approved_for_auto_save": False,
        "can_repair_digits": False,
        "can_correct_name_spelling": False,
    }
    if field == "cnic":
        output["syntax_passes"] = sum(
            parse_cnic(text)["format_5_7_1_or_13_digits"] for text in readings
        )
        output["restricted_and_unrestricted_exact_agreement"] = (
            len(readings) >= 2 and readings[0] == readings[1]
        )
    return output


def recognize_crop(reader, image, *, allowlist: str | None = None) -> tuple[str, float, float | None]:
    """Recognition-only, ONE full-image textline; no EasyOCR text detection."""
    import numpy as np
    rgb = image.convert("RGB")
    matrix = np.asarray(rgb)
    started = perf_counter()
    responses = reader.recognize(
        matrix,
        detail=1,
        decoder="greedy",
        batch_size=1,
        workers=0,
        allowlist=allowlist,
        contrast_ths=0.1,
    )
    elapsed_ms = (perf_counter() - started) * 1000
    if not isinstance(responses, (tuple, list)) or len(responses) != 1:
        return "", elapsed_ms, None
    first = responses[0]
    if not isinstance(first, (list, tuple)) or len(first) < 3:
        raise ValueError("Unexpected EasyOCR recognition-only output")
    raw, confidence = first[1], first[2]
    if not isinstance(raw, str):
        raise ValueError("EasyOCR raw text was not a string")
    confidence = float(confidence) if isinstance(confidence, (int, float)) else None
    return raw, elapsed_ms, confidence


def load_offline_reader(*, prepare: bool, threads: int):
    import torch
    import easyocr
    torch.set_num_threads(threads)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    NETWORK_DIR.mkdir(parents=True, exist_ok=True)
    return easyocr.Reader(
        ["en"],
        gpu=False,
        detector=False,
        recognizer=True,
        download_enabled=prepare,
        model_storage_directory=str(MODEL_DIR),
        user_network_directory=str(NETWORK_DIR),
        verbose=False,
        quantize=True,
    )


def run_scan(*, front: Path, threads: int, show_text: bool) -> int:
    # Validate before importing/initializing the larger independent model.
    crops = validate_front_session(front)
    from PIL import Image

    reader = load_offline_reader(prepare=False, threads=threads)
    print("=== ENGLISH FRONTSIDE CNIC / EASY-OCR INDEPENDENT RECOGNIZER ===")
    print("Private front_precision crops read offline with DETECTOR DISABLED.")
    print("Recognition model downloaded? NO (download_enabled=False).")
    print("This is a second opinion; no auto-correction, save or identity approval.")
    for field, _ in FRONT_FIELDS:
        with Image.open(crops[field]) as im:
            source = im.convert("RGB")
        trials: list[tuple[str, str, float, float | None]] = []
        names = (
            [("unrestricted", None), ("digits-allowlist", "0123456789-")]
            if field == "cnic" else [("unrestricted", None)]
        )
        print(f"[{field.upper()}] {source.width}x{source.height}px")
        for label, allow in names:
            raw, elapsed, score = recognize_crop(reader, source, allowlist=allow)
            trials.append((label, raw, elapsed, score))
            syntax = (
                f" | 13-digit format={parse_cnic(raw)['format_5_7_1_or_13_digits']}"
                if field == "cnic" else ""
            )
            print(
                f"  {label}: {elapsed:.1f} ms, chars={len(raw)}, "
                f"model-score={score if score is not None else 'N/A'}{syntax}"
            )
            print("  OCR TEXT:", masked_ocr(field, raw, show_text))
        assessment = result_assessment(field, [raw for _, raw, _, _ in trials])
        if field == "cnic":
            print(
                f"  ID syntax-only passes={assessment['syntax_passes']}/2; "
                "restricted/unrestricted exact agreement="
                f"{assessment['restricted_and_unrestricted_exact_agreement']}"
            )
            print(
                "  DIGITS-ALLOWLIST CAN FORCE A VALID-LOOKING BUT INCORRECT NUMBER. "
                "Do not infer, combine, or auto-approve digits."
            )
        print("  NOT VERIFIED. Compare with original front photo by eye.")
    print("Finished: no OCR strings written, no picture uploaded, production untouched.")
    return 0


def doctor() -> int:
    packages = ("easyocr", "torch", "torchvision", "numpy", "PIL")
    found = {name: importlib.util.find_spec(name) is not None for name in packages}
    print("=== EASY-OCR SECOND ENGINE ENVIRONMENT DOCTOR ===")
    for name, ok in found.items():
        print(f"{name}: {'INSTALLED' if ok else 'MISSING'}")
    print("Offline model folder:", MODEL_DIR)
    print("No private photos opened. No model download.")
    return 0 if all(found.values()) else 2


def main() -> int:
    p = argparse.ArgumentParser(
        description="Offline EasyOCR English SECOND-OPINION OCR using saved front CNIC crops"
    )
    how = p.add_mutually_exclusive_group(required=True)
    how.add_argument("--doctor", action="store_true", help="Check installed packages only")
    how.add_argument(
        "--prepare-model", action="store_true",
        help="EXPLICIT public English pretrained weight download; no private image accessed",
    )
    how.add_argument("--latest", action="store_true", help="Latest complete front precision session")
    how.add_argument("--session", type=Path, help="Exact complete front precision session directory")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--show-text", action="store_true",
                   help="Show local name/father OCR; always mask all CNIC digit characters")
    args = p.parse_args()
    if not 1 <= args.threads <= 16:
        p.error("--threads must be between 1 and 16")
    try:
        if args.doctor:
            return doctor()
        if args.prepare_model:
            print("Preparing PUBLIC EasyOCR ENGLISH model. May download weights from official source.")
            print("No user's image, OCR text or CNIC is opened in setup.")
            load_offline_reader(prepare=True, threads=args.threads)
            print("PUBLIC WEIGHTS READY. Future OCR uses download_enabled=False.")
            return 0
        front = latest_front_session() if args.latest else args.session
        return run_scan(front=front, threads=args.threads, show_text=args.show_text)
    except Exception as exc:
        print(f"INDEPENDENT OCR DIAGNOSTIC ERROR: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        print("No private data saved or uploaded. Do not treat failed OCR as identity verification.",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

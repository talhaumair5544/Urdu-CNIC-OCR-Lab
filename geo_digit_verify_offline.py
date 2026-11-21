#!/usr/bin/env python3
"""Offline independent Chak-digit OCR verification: UTRNet-Small vs EasyOCR.

Loads models sequentially to limit Android RAM use. A single observed digit
token in each output is COMPARED, never approved or used to overwrite data.
Images, full OCR text and comparisons are not saved, logged or transmitted.
UTRNet model remains research/noncommercial only; EasyOCR Apache-2.0.
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import re
import sys
from time import perf_counter

from easyocr_arabic_config import CHARACTERS
from easyocr_urdu_line import (
    DEFAULT_WEIGHTS as EASYOCR_WEIGHTS,
    weight_is_verified,
    easyocr_input,
    greedy_ctc,
)
from geo_cross_check import address_group
from reference_lookup import normalize
from smart_hybrid_utrnet import infer_one, load_checkpoint
from utrnet_large_infer import (
    DEFAULT_UPSTREAM, SUPPORTED_WIDTHS, glyphs_from_file,
)
from utrnet_small_infer import SMALL_WEIGHTS, prepare_small_options


def observed_numeric_tokens(raw: str) -> list[str]:
    """Return literal OCR-observed numeric tokens; never infer or fix digits."""
    standardized = normalize(raw)
    return re.findall(r"(?<![0-9])[0-9]{1,6}(?![0-9])", standardized)


def assess_pair(small_raw: str, easy_raw: str) -> dict:
    """Only one unambiguous numeric token per engine permits comparison."""
    a = observed_numeric_tokens(small_raw)
    b = observed_numeric_tokens(easy_raw)
    if len(a) != 1 or len(b) != 1:
        state = "UNRESOLVED_MISSING_OR_MULTIPLE_NUMBERS"
    elif a[0] == b[0]:
        state = "INDEPENDENT_ENGINES_AGREE_NOT_VERIFIED"
    else:
        state = "OCR_ENGINES_DISAGREE_MANUAL_IMAGE_REVIEW"
    return {
        "state": state,
        "small_tokens": a,
        "easyocr_tokens": b,
        "approved": False,
        "may_modify_raw_or_save": False,
        "requires_original_image_digit_inspection": True,
    }


def compare_groups(pair_results: dict[str, dict]) -> dict:
    """An address pair may legitimately have different numbers; do not merge."""
    current = pair_results.get("current", {})
    permanent = pair_results.get("permanent", {})
    statuses = {}
    for engine_key, label in (("small_tokens", "utrnet_small"),
                              ("easyocr_tokens", "easyocr")):
        a = current.get(engine_key, [])
        b = permanent.get(engine_key, [])
        if len(a) == 1 and len(b) == 1:
            statuses[label] = "DIFFERENT" if a[0] != b[0] else "SAME_NOT_VERIFIED"
        else:
            statuses[label] = "NOT_COMPARABLE"
    return statuses


def print_result(label: str, report: dict, show_digits: bool = False,
                 output=print) -> None:
    output(f"{label.upper()}: {report['state']}")
    output(f"  Small numeric tokens: {len(report['small_tokens'])}; "
           f"EasyOCR numeric tokens: {len(report['easyocr_tokens'])}")
    if show_digits:
        output("  PRIVATE UTRNet-Small OCR digits:", report["small_tokens"])
        output("  PRIVATE EasyOCR OCR digits:", report["easyocr_tokens"])
    output("  NOT APPROVED. Visually inspect this address's original card image.")


def main() -> int:
    p = argparse.ArgumentParser(
        description="Offline second-engine UTRNet/EasyOCR numeric cross-check; no auto correction"
    )
    p.add_argument("--current-line", type=Path, required=True,
                   help="Current address line showing the Chak number")
    p.add_argument("--permanent-line", type=Path, required=True,
                   help="Permanent address line showing the Chak number")
    p.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM)
    p.add_argument("--small-weights", type=Path, default=SMALL_WEIGHTS)
    p.add_argument("--easyocr-weights", type=Path, default=EASYOCR_WEIGHTS)
    p.add_argument("--img-width", type=int, choices=SUPPORTED_WIDTHS, default=320)
    p.add_argument("--easy-width", type=int, default=640,
                   help="EasyOCR width; 640 is tested on this phone")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--show-digits", action="store_true",
                   help="Print PRIVATE OCR numeric tokens locally; do not upload")
    a = p.parse_args()
    if not 1 <= a.threads <= 16:
        p.error("--threads must be 1..16")
    if not 128 <= a.easy_width <= 2048 or a.easy_width % 32:
        p.error("--easy-width must be 128..2048, divisible by 32")
    if a.current_line.resolve() == a.permanent_line.resolve():
        p.error("Current and permanent crops must be different files")
    if address_group(a.current_line) != "current":
        p.error("--current-line must be named current_2.png or current_<number>.png")
    if address_group(a.permanent_line) != "permanent":
        p.error("--permanent-line must be named permanent_2.png or permanent_<number>.png")
    for path in (a.current_line, a.permanent_line):
        if not path.is_file():
            p.error(f"Missing line image: {path}")
    if not a.upstream.is_dir() or not (a.upstream / "model.py").is_file():
        p.error("UTRNet original author source missing")
    if not a.small_weights.is_file():
        p.error("UTRNet-Small weights missing")
    if not weight_is_verified(a.easyocr_weights):
        p.error("EasyOCR arabic.pth missing or MD5 wrong; see EASYOCR_URDU_SETUP.md")

    try:
        import numpy as np
        import torch
        from PIL import Image
        from easyocr_arabic_puretorch import Model as EasyOCRModel

        torch.set_num_threads(a.threads)
        glyphs = glyphs_from_file(a.upstream / "UrduGlyphs.txt")
        images = {"current": a.current_line, "permanent": a.permanent_line}
        raw_small = {}
        print("OFFLINE 2-ENGINE CHAK NUMERIC CROSS-CHECK (RESEARCH ONLY)")
        print("No uploads, no private text stored, no automatic digit replacement.")
        small = load_checkpoint(
            a.upstream, a.small_weights,
            prepare_small_options(len(glyphs) + 1, a.img_width), torch,
        )
        for label, path in images.items():
            text, seconds = infer_one(
                small, path, a.img_width, glyphs, torch, np, Image
            )
            raw_small[label] = text
            print(f"{label} Small: {len(text)} OCR chars, {seconds*1000:.1f}ms")
        del small
        gc.collect()

        print("UTRNet-Small released; loading separately verified EasyOCR Arabic-g1.")
        easy = EasyOCRModel(input_channel=1, output_channel=512,
                           hidden_size=512, num_class=len(CHARACTERS) + 1).cpu()
        checkpoint = torch.load(a.easyocr_weights, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict):
            raise ValueError("Unexpected EasyOCR checkpoint")
        if isinstance(checkpoint.get("state_dict"), dict):
            checkpoint = checkpoint["state_dict"]
        keys = list(checkpoint)
        if not keys or not all(isinstance(k, str) for k in keys):
            raise ValueError("Unexpected EasyOCR weight keys")
        if all(k.startswith("module.") for k in keys):
            checkpoint = {k[len("module."):]: value for k, value in checkpoint.items()}
        easy.load_state_dict(checkpoint, strict=True)
        del checkpoint
        easy.eval()
        compared = {}
        for label, path in images.items():
            tensor = easyocr_input(path, np, torch, Image, max_width=a.easy_width)
            t0 = perf_counter()
            with torch.inference_mode():
                scores = easy(tensor, None)
                indexes = scores.argmax(dim=2)[0].tolist()
            elapsed = (perf_counter() - t0) * 1000
            easy_raw = greedy_ctc(indexes, CHARACTERS)
            del scores, tensor
            print(f"{label} EasyOCR: {len(easy_raw)} OCR chars, {elapsed:.1f}ms")
            report = assess_pair(raw_small[label], easy_raw)
            compared[label] = report
            print_result(label, report, show_digits=a.show_digits)
        del easy
        gc.collect()
        group = compare_groups(compared)
        print("CURRENT-vs-PERMANENT OCR NUMERIC RELATION:")
        print("  UTRNet-Small:", group["utrnet_small"])
        print("  EasyOCR:", group["easyocr"])
        print("Different current/permanent addresses can be legitimate.")
        print("Even model agreement is NOT a verified digit or address.")
        print("Only operator review of original image can approve a numeric field.")
        return 0
    except Exception as exc:
        print(f"OFFLINE OCR CHECK FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

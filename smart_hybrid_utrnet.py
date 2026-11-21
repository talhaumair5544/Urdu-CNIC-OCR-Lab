#!/usr/bin/env python3
"""Offline UTRNet-Small first, targeted UTRNet-Large confirmation.

Research-only; author UTRNet non-commercial licence applies. Reads ONLY local
one-line crops. Does not save, transmit, silently correct, or confirm addresses.
All OCR spellings and digits remain unapproved until compared with image.
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import re
import sys
from time import perf_counter

from district_review import district_review_suggestions
from prefix5_hints import hint_for_prefix5
from post_office_review import suggested_post_offices
from reference_lookup import normalize, vocabulary
from urdu_admin_label_review import tehsil_label_suggestions
from utrnet_large_infer import (
    DEFAULT_UPSTREAM, DEFAULT_WEIGHTS, SUPPORTED_WIDTHS, build_input,
    ctc_decode, forward_fast_no_dropout, glyphs_from_file, prepare_model_options,
)
from utrnet_small_infer import SMALL_WEIGHTS, prepare_small_options


def visible_numbers(text: str) -> list[str]:
    """Only digits observed in OCR (incl. Urdu/Arabic forms); no predictions."""
    return re.findall(r"\d+", normalize(text))


def district_is_unrecognized(text: str) -> bool:
    """Flag unfamiliar place directly after visible 'ضلع' label.

    This is an alert, not proof the place name is wrong: reference may be
    incomplete or outdated, so never rewrite the name automatically.
    """
    known = {normalize(x["text"]) for x in vocabulary("district")}
    for found in re.finditer(r"ضلع\s+([\u0600-\u06ff]+)", text):
        if normalize(found.group(1)) not in known:
            return True
    return False


def triage_line(text: str, prefix5: str | None = None) -> dict:
    """Rule-based fallback decisions using only actual Small OCR evidence."""
    issues = []
    numbers = visible_numbers(text)
    if numbers:
        issues.append("visible_numeric_field_needs_independent_verification")
    if not text.strip():
        issues.append("empty_ocr")
    if tehsil_label_suggestions(text, prefix5):
        issues.append("possible_admin_label_error")
    if district_is_unrecognized(text):
        issues.append("observed_district_not_in_supplied_reference")
    return {
        "needs_large": bool(issues),
        "issues": issues,
        "numbers_observed": numbers,
        "requires_human_review": True,
    }


def check_disagreements(small_text: str, large_text: str) -> dict:
    """Never choose a digit or spelling just because one model is larger."""
    return {
        "same_full_text": small_text == large_text,
        "small_numbers": visible_numbers(small_text),
        "large_numbers": visible_numbers(large_text),
        "number_disagreement": visible_numbers(small_text) != visible_numbers(large_text),
        "human_review_required": True,
        "text_auto_corrected": False,
    }


def load_checkpoint(upstream: Path, weights: Path, opts, torch):
    sys.path.insert(0, str(upstream))
    from model import Model
    model = Model(opts).to("cpu")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def infer_one(model, image: Path, width: int, vocabulary: str, torch, np, Image):
    tensor = build_input(image, torch, np, Image, width=width)
    np.random.seed(0)
    torch.manual_seed(0)
    start = perf_counter()
    with torch.inference_mode():
        output = forward_fast_no_dropout(model, tensor)
        indices = output.argmax(dim=2)[0].tolist()
    duration = perf_counter() - start
    return ctc_decode(indices, vocabulary), duration


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Local two-stage Small/Large Urdu OCR research; never auto-corrects"
    )
    parser.add_argument("--line", type=Path, action="append", required=True)
    parser.add_argument("--prefix5", help="Optional five digit *registration* hint only")
    parser.add_argument("--small-weights", type=Path, default=SMALL_WEIGHTS)
    parser.add_argument("--large-weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM)
    parser.add_argument("--img-width", type=int, choices=SUPPORTED_WIDTHS, default=320)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--large-all", action="store_true",
                        help="Compare Large on EVERY line, even if triage considers low-risk")
    parser.add_argument("--no-large", action="store_true",
                        help="Only Small and review flags; skip slow model entirely")
    parser.add_argument("--show-text", action="store_true",
                        help="Print PRIVATE OCR locally; never share unredacted output")
    args = parser.parse_args()
    if not 1 <= args.threads <= 16:
        parser.error("CPU threads must be 1 to 16")
    if args.large_all and args.no_large:
        parser.error("--large-all and --no-large cannot be used together")
    if args.prefix5:
        try:
            hint_for_prefix5(args.prefix5)
        except ValueError as exc:
            parser.error(str(exc))
    if not args.upstream.is_dir() or not (args.upstream / "model.py").is_file():
        parser.error("Original UTRNet source is missing; see UTRNET_LARGE_SETUP.md")
    if not args.small_weights.is_file():
        parser.error("UTRNet-Small checkpoint missing; see UTRNET_SMALL_SETUP.md")
    if not args.no_large and not args.large_weights.is_file():
        parser.error("UTRNet-Large checkpoint missing; see UTRNET_LARGE_SETUP.md")
    for image in args.line:
        if not image.is_file():
            parser.error(f"Text-line image not found: {image}")
    try:
        import numpy as np
        import torch
        from PIL import Image
    except ImportError as exc:
        parser.error(f"Missing neural runtime: {exc}")
    torch.set_num_threads(args.threads)
    try:
        glyphs = glyphs_from_file(args.upstream / "UrduGlyphs.txt")
        small = load_checkpoint(
            args.upstream, args.small_weights,
            prepare_small_options(len(glyphs) + 1, args.img_width), torch
        )
        small_results = []
        print(f"Small primary OCR: width={args.img_width}, threads={args.threads}, fast single-pass")
        print("Local-only. No Tesseract, no automatic address corrections.")
        for index, path in enumerate(args.line, 1):
            text, elapsed = infer_one(small, path, args.img_width, glyphs, torch, np, Image)
            review = triage_line(text, args.prefix5)
            print(f"Line {index} Small: {len(text)} chars, {elapsed*1000:.1f} ms")
            print(f"  Large fallback candidate: {review['needs_large']}; reasons={review['issues']}")
            if args.show_text:
                print("  PRIVATE SMALL OCR:", text)
                if args.prefix5:
                    for suggestion in suggested_post_offices(text, args.prefix5):
                        if suggestion["observed_text"] != suggestion["candidate"]:
                            print("  Spelling suggestion (REVIEW):",
                                  suggestion["observed_text"], "->", suggestion["candidate"])
                for suggestion in tehsil_label_suggestions(text, args.prefix5):
                    print("  Label suggestion (REVIEW):",
                          suggestion["observed_label"], "->", suggestion["suggested_label"])
                for suggestion in district_review_suggestions(text):
                    print("  District suggestion (REVIEW):",
                          suggestion["observed_text"], "->",
                          suggestion["suggested_district"],
                          f"(similarity {suggestion['similarity_not_ocr_confidence']:.2f})")
            small_results.append((text, review, elapsed))
        del small
        gc.collect()

        indexes = [] if args.no_large else [
            i for i, (_, item, _) in enumerate(small_results)
            if args.large_all or item["needs_large"]
        ]
        if not indexes:
            print("No Large inference scheduled. All lines still require operator review.")
            return 0

        large = load_checkpoint(
            args.upstream, args.large_weights,
            prepare_model_options(len(glyphs) + 1, args.img_width), torch,
        )
        print(f"Large independently checking {len(indexes)} of {len(args.line)} lines.")
        for index in indexes:
            large_text, elapsed = infer_one(
                large, args.line[index], args.img_width, glyphs, torch, np, Image
            )
            small_text = small_results[index][0]
            difference = check_disagreements(small_text, large_text)
            print(f"Line {index+1} Large: {len(large_text)} chars, {elapsed*1000:.1f} ms")
            print("  Same text:", difference["same_full_text"],
                  "| NUMERIC disagreement:", difference["number_disagreement"])
            if args.show_text:
                print("  PRIVATE LARGE OCR:", large_text)
                if difference["number_disagreement"]:
                    print("  Numbers (Small / Large):",
                          difference["small_numbers"], "/", difference["large_numbers"])
                    print("  IMPORTANT: Confirm digits against the original image.")
        print("RESULT: comparison only; no field auto-filled, overwritten or approved.")
        return 0
    except Exception as exc:
        print("ERROR:", type(exc).__name__, exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

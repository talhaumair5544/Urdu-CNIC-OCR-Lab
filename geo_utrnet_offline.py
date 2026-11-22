#!/usr/bin/env python3
"""PHASE 2: local UTRNet-Small Urdu OCR -> offline SQLite geo review.

No network requests, CNIC prefix inference, raw OCR persistence, or automatic
correction. This is RESEARCH ONLY: UTRNet author's noncommercial licence applies.
Real CNIC data must stay on the user's device and be image-verified.
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import re
import sys
from time import perf_counter

from geo_scan import scan_ocr_text
from geo_cross_check import compare_named_addresses, print_review
from geo_sqlite import DEFAULT_DB, get_stats
from smart_hybrid_utrnet import (
    check_disagreements, infer_one, load_checkpoint, triage_line, visible_numbers,
)
from utrnet_large_infer import (
    DEFAULT_UPSTREAM, DEFAULT_WEIGHTS, SUPPORTED_WIDTHS, build_input,
    ctc_decode, glyphs_from_file, prepare_model_options,
)
from utrnet_small_infer import SMALL_WEIGHTS, prepare_small_options


def run_recognition(model, path: Path, width: int, glyphs: str,
                    torch, np, Image, mode: str) -> tuple[str, float]:
    """Official UTRNet Small path or legacy experimental fast pass.

    Official mode runs the pretrained author's full forward (dropout ensemble)
    at the user-specified width, e.g. the original 400px reference.
    """
    if mode == "fast":
        return infer_one(model, path, width, glyphs, torch, np, Image)
    if mode != "official":
        raise ValueError("OCR mode must be fast or official")
    tensor = build_input(path, torch, np, Image, width=width)
    np.random.seed(0)
    torch.manual_seed(0)
    t0 = perf_counter()
    with torch.inference_mode():
        scores = model(tensor)
        token_indices = scores.argmax(dim=2)[0].tolist()
    return ctc_decode(token_indices, glyphs), perf_counter() - t0


def safe_summary(report: dict) -> list[dict]:
    """Non-private diagnostics: counts/fields only, never actual address text."""
    return [
        {
            "field_type": item["field"],
            "candidate_count": len(item["review_candidates"]),
            "visual_review": item["requires_image_verification"],
            "has_alternative": bool(item["review_candidates"]),
        }
        for item in report["detected_observations"]
    ]


def render_geo_review(report: dict, show_text: bool, output=print) -> None:
    """Expose private addresses ONLY with explicit --show-text local terminal."""
    for item in report["detected_observations"]:
        if item["field"] == "chak_number":
            output("  [GEO] Chak digits observed; original-image verification REQUIRED.")
            if show_text:
                output("    PRIVATE OCR DIGITS:", item["observed_ocr"])
            continue
        candidates = item["review_candidates"]
        output(f"  [GEO] {item['field']}: {len(candidates)} spelling candidates; "
               "requires image review")
        if show_text:
            output("    PRIVATE OCR FIELD:", item["observed_ocr"])
            for suggestion in candidates:
                output(
                    f"    -> {suggestion['candidate']} "
                    f"(string similarity={suggestion['similarity_not_ocr_confidence']:.3f}, "
                    "NOT OCR confidence; unverified reference)"
                )
    if not report["detected_observations"]:
        output("  [GEO] No labelled address fields detected; manual image review required.")


def need_large_confirmation(raw_text: str, report: dict) -> bool:
    """Large is optional; numeric lines & unrecognized/missing candidates escalate."""
    triaged = triage_line(raw_text)
    if triaged["needs_large"]:
        return True
    for observation in report["detected_observations"]:
        if observation["field"] == "chak_number":
            return True
        if not observation["review_candidates"]:
            return True
        if observation["field"] in ("district", "tehsil", "post_office"):
            if observation["review_candidates"][0]["similarity_not_ocr_confidence"] < 0.95:
                return True
    return False


def build_line_reports(texts: list[str], db: Path) -> list[dict]:
    return [scan_ocr_text(text, db=db) if text.strip() else {
        "original_ocr_unchanged": text,
        "detected_observations": [],
        "no_automatic_changes": True,
        "requires_human_image_verification": True,
    } for text in texts]


def main() -> int:
    p = argparse.ArgumentParser(
        description="Offline UTRNet OCR + local SQLite Geo-Mapping suggestions; NEVER auto-saves"
    )
    p.add_argument("--line", type=Path, action="append", required=True,
                   help="One local cropped Urdu text line; repeat for additional lines")
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM)
    p.add_argument("--small-weights", type=Path, default=SMALL_WEIGHTS)
    p.add_argument("--large-weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--img-width", type=int, choices=SUPPORTED_WIDTHS, default=320)
    p.add_argument("--mode", choices=("fast", "official"), default="fast",
                   help="official runs full author dropout ensemble; use width 400 for reference")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--with-large", action="store_true",
                   help="Optionally run slow UTRNet-Large on suspect lines")
    p.add_argument("--large-all", action="store_true",
                   help="With --with-large, check every line")
    p.add_argument("--show-text", action="store_true",
                   help="Reveal private OCR text & suggestions in local terminal")
    args = p.parse_args()
    if not 1 <= args.threads <= 16:
        p.error("CPU threads must be 1..16")
    if args.large_all and not args.with_large:
        p.error("--large-all requires --with-large")
    if len(args.line) > 16:
        p.error("At most 16 individual line crops per run")
    if not args.db.is_file():
        p.error("Offline SQLite missing; run python geo_sqlite.py init")
    if not args.upstream.is_dir() or not (args.upstream / "model.py").is_file():
        p.error("UTRNet author source missing; see UTRNET_SMALL_SETUP.md")
    if not args.small_weights.is_file() or args.small_weights.stat().st_size < 1024 * 1024:
        p.error("UTRNet-Small checkpoint missing; see UTRNET_SMALL_SETUP.md")
    if args.with_large and (
        not args.large_weights.is_file() or args.large_weights.stat().st_size < 1024 * 1024
    ):
        p.error("UTRNet-Large checkpoint missing; see UTRNET_LARGE_SETUP.md")
    for path in args.line:
        if not path.is_file():
            p.error(f"Local line crop not found: {path}")

    # Access the local reference BEFORE loading any expensive neural model.
    try:
        stats = get_stats(args.db)
        if not stats.get("districts") or not stats.get("tehsils"):
            raise ValueError("Empty geo SQLite: run python geo_sqlite.py init")
        import numpy as np
        import torch
        from PIL import Image
        torch.set_num_threads(args.threads)
        alphabet = glyphs_from_file(args.upstream / "UrduGlyphs.txt")
        small = load_checkpoint(
            args.upstream, args.small_weights,
            prepare_small_options(len(alphabet) + 1, args.img_width), torch,
        )
        print("OFFLINE UTRNet-Small + SQLite Geo-Mapping ready.")
        print(f"Model=Small {args.mode.upper()}, width={args.img_width}, threads={args.threads}")
        print("SOURCE DATA: unverified user-provided place names, not NADRA-certified.")
        print("No private files/addresses saved, no network, no automatic corrections.")
        reports = []
        texts = []
        total_ms = 0.0
        for line_no, path in enumerate(args.line, start=1):
            raw_text, inference_seconds = run_recognition(
                small, path, args.img_width, alphabet, torch, np, Image, args.mode
            )
            total_ms += inference_seconds * 1000
            texts.append(raw_text)
            report = build_line_reports([raw_text], args.db)[0]
            reports.append(report)
            print(f"Line {line_no}: {len(raw_text)} OCR chars, "
                  f"{inference_seconds * 1000:.1f} ms CPU inference")
            if args.show_text:
                print("  PRIVATE RAW OCR:", raw_text if raw_text else "[empty]")
            render_geo_review(report, args.show_text)
            print("  NO FIELD APPROVED; original image review required.")
        del small
        gc.collect()

        # Compare automatically by *documented* crop filenames:
        # current_1/current_2 and permanent_1/permanent_2.
        # This is review-only; numbers may legitimately differ between addresses.
        cross_report = compare_named_addresses(args.line, reports, db=args.db)
        print("=== OFFLINE GEO CROSS-ADDRESS REVIEW ===")
        print_review(cross_report, show_text=args.show_text)

        if args.with_large:
            chosen = [
                i for i, report in enumerate(reports)
                if args.large_all or need_large_confirmation(texts[i], report)
            ]
            if chosen:
                large = load_checkpoint(
                    args.upstream, args.large_weights,
                    prepare_model_options(len(alphabet) + 1, args.img_width), torch,
                )
                print(f"Optional Large cross-check: {len(chosen)}/{len(args.line)} lines")
                for i in chosen:
                    large_text, elapsed = infer_one(
                        large, args.line[i], args.img_width, alphabet, torch, np, Image
                    )
                    total_ms += elapsed * 1000
                    comparison = check_disagreements(texts[i], large_text)
                    large_geo = build_line_reports([large_text], args.db)[0]
                    print(f"Line {i+1} Large: {len(large_text)} OCR chars, "
                          f"{elapsed*1000:.1f} ms CPU inference")
                    print(f"  Exact-text agreement: {comparison['same_full_text']}; "
                          f"numeric disagreement: {comparison['number_disagreement']}")
                    if args.show_text:
                        print("  PRIVATE LARGE RAW OCR:", large_text)
                        print("  PRIVATE DIGITS Small vs Large:",
                              comparison["small_numbers"], comparison["large_numbers"])
                    render_geo_review(large_geo, args.show_text)
                    print("  Agreement is NOT ground truth. Image verification mandatory.")
                del large
                gc.collect()
            else:
                print("No lines flagged for optional Large; still require operator review.")

        print(f"COMPLETE. Lines={len(args.line)}; neural inference total={total_ms:.1f} ms.")
        print("Local-only review; NOT verified CNIC text, NOT saved into production.")
        print("Final approval: compare original CNIC image, then python geo_review.py")
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

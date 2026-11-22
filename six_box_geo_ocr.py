#!/usr/bin/env python3
"""Six manually numbered CNIC back crops -> OFFLINE UTRNet + SQLite review.

The user has already visually assigned the six crop roles:
#1 current label, #2 current first line, #3 current second line;
#4 permanent label, #5 permanent first line, #6 permanent second line.
Read headings as reference/labels only; OCR only the FOUR address text crops.
Never reconstruct an identity or auto-approve/save/correct a digit or address.
All private photos stay under git-ignored outputs on the Windows PC.
Author UTRNet research/noncommercial restrictions still apply.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from geo_cross_check import compare_named_addresses, print_review
from geo_sqlite import DEFAULT_DB, get_stats
from geo_utrnet_offline import render_geo_review, run_recognition, build_line_reports
from multi_box_crop_gui import OUTPUT_ROOT, STEPS, step_filename
from smart_hybrid_utrnet import load_checkpoint
from utrnet_large_infer import DEFAULT_UPSTREAM, SUPPORTED_WIDTHS, glyphs_from_file
from utrnet_small_infer import SMALL_WEIGHTS, prepare_small_options

# Only four text-line boxes: the two heading-only boxes are NOT sent to OCR.
OCR_BOXES = (
    (2, "current", 1, Path("current_1.png")),
    (3, "current", 2, Path("current_2.png")),
    (5, "permanent", 1, Path("permanent_1.png")),
    (6, "permanent", 2, Path("permanent_2.png")),
)
HEADING_BOXES = (1, 4)


def validate_session(folder: Path) -> list[Path]:
    """Require six sequential source crops and their original role manifest.

    Never trust filenames or paths supplied inside boxes.json, which might be
    edited or malformed: construct names directly from known user GUI STEPS.
    """
    import json
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError("Session directory does not exist")
    manifest = folder / "boxes.json"
    if not manifest.is_file():
        raise ValueError("Six-box session manifest missing: boxes.json")
    try:
        record = json.loads(manifest.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError("Invalid six-box manifest") from exc
    if not isinstance(record, dict) or record.get("workflow") != (
        "three_current_then_three_permanent_manual_crops"
    ):
        raise ValueError("Unrecognized six-box workflow; refusing to infer box roles")
    metadata = record.get("crop_boxes")
    if (record.get("box_count") != 6 or record.get("required_box_count") != 6
            or not isinstance(metadata, list) or len(metadata) != 6):
        raise ValueError("Exactly 3 current + 3 permanent saved crops are required")
    paths = []
    for index, (area, part) in enumerate(STEPS, 1):
        expected = step_filename(area, part)
        row = metadata[index - 1]
        if not isinstance(row, dict) or (
            row.get("serial") != index
            or row.get("address_type") != area
            or row.get("part") != part
            or row.get("crop_filename") != expected
        ):
            raise ValueError(f"Box #{index} role/filename mismatch; do not guess")
        rect = row.get("rect")
        if (not isinstance(rect, list) or len(rect) != 4
                or not all(isinstance(v, int) for v in rect)
                or rect[0] >= rect[2] or rect[1] >= rect[3]):
            raise ValueError(f"Box #{index} contains invalid pixel coordinates")
        full_path = folder / expected
        if not full_path.is_file() or full_path.stat().st_size < 100:
            raise ValueError(f"Missing/incomplete private crop: Box #{index}")
        paths.append(full_path)
    return paths


def latest_complete_session(root: Path = OUTPUT_ROOT) -> Path:
    """Prefer the newest FULL six-box session, skip abandoned incomplete ones."""
    if not root.is_dir():
        raise FileNotFoundError("No multi-box sessions. Run multi_box_crop_gui.py first")
    candidates = sorted(
        (p for p in root.glob("session_*") if p.is_dir()),
        key=lambda p: (p.stat().st_mtime_ns, p.name),
        reverse=True,
    )
    for folder in candidates:
        try:
            validate_session(folder)
        except (ValueError, OSError):
            continue
        return folder
    raise FileNotFoundError("No complete six-box session found (need all 6 saved crops)")


def scan_plan(paths: list[Path]) -> list[dict]:
    if len(paths) != 6:
        raise ValueError("Exactly six validated numbered crop files required")
    return [
        {
            "box_number": serial,
            "address_type": address,
            "address_line_number": part,
            "image_path": paths[serial - 1],
            "cross_check_label": pseudo,
            "needs_manual_image_approval": True,
        }
        for serial, address, part, pseudo in OCR_BOXES
    ]


def main() -> int:
    p = argparse.ArgumentParser(
        description="Windows offline numbered 3+3 back address OCR + Geo-Mapping review"
    )
    session = p.add_mutually_exclusive_group(required=True)
    session.add_argument("--latest", action="store_true",
                         help="Find newest fully completed 6-box private GUI session")
    session.add_argument("--session", type=Path,
                         help="Read one explicitly selected private GUI session")
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM)
    p.add_argument("--weights", type=Path, default=SMALL_WEIGHTS)
    p.add_argument("--img-width", type=int, choices=SUPPORTED_WIDTHS, default=400)
    p.add_argument("--mode", choices=("fast", "official"), default="official")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--show-text", action="store_true",
                   help="Show sensitive OCR words/digits ONLY on local PC terminal")
    a = p.parse_args()
    if not 1 <= a.threads <= 16:
        p.error("threads must be 1..16")
    try:
        folder = latest_complete_session() if a.latest else a.session
        paths = validate_session(folder)
        if not a.db.is_file() or not get_stats(a.db).get("districts"):
            raise ValueError("Geo SQLite not built: run python geo_sqlite.py init")
        if not (a.upstream / "model.py").is_file():
            raise FileNotFoundError("Original offline UTRNet author code not installed")
        if not a.weights.is_file() or a.weights.stat().st_size < 1024 * 1024:
            raise FileNotFoundError("UTRNet-Small pretrained weights not installed")
        plan = scan_plan(paths)

        import numpy as np
        import torch
        from PIL import Image

        torch.set_num_threads(a.threads)
        glyphs = glyphs_from_file(a.upstream / "UrduGlyphs.txt")
        model = load_checkpoint(
            a.upstream, a.weights,
            prepare_small_options(len(glyphs) + 1, a.img_width), torch,
        )

        print("=== OFFLINE SIX-BOX URDU ADDRESS OCR ===")
        print("Session:", folder)
        print("BOX 1=current heading, BOX 4=permanent heading (visual labels, not OCR)")
        print("OCR only BOXES 2, 3, 5, 6: original unmodified crop images")
        print(f"UTRNet Small={a.mode}, width={a.img_width}, threads={a.threads}")
        print("Geo SQLite=local, user-supplied/unverified; NO automatic corrections.")
        print("No private OCR output stored, no web access, no production integration.")
        reports = []
        pseudo_paths = []
        milliseconds = 0.0
        for item in plan:
            raw, elapsed = run_recognition(
                model, item["image_path"], a.img_width, glyphs,
                torch, np, Image, a.mode,
            )
            milliseconds += elapsed * 1000
            report = build_line_reports([raw], a.db)[0]
            reports.append(report)
            pseudo_paths.append(item["cross_check_label"])
            print(
                f"BOX {item['box_number']} ({item['address_type']} "
                f"line {item['address_line_number']}): "
                f"{len(raw)} OCR chars, {elapsed*1000:.1f} ms CPU inference"
            )
            if a.show_text:
                print("  PRIVATE RAW OCR:", raw or "[empty]")
            render_geo_review(report, show_text=a.show_text)
            print("  NOT APPROVED. Original image review required.")
        print("=== CURRENT VS PERMANENT GEO REVIEW ===")
        cross = compare_named_addresses(pseudo_paths, reports, db=a.db)
        print_review(cross, show_text=a.show_text)
        print(
            f"COMPLETE: 4 actual OCR text crops (2+2), "
            f"two address heading crops preserved, "
            f"total neural inference={milliseconds:.1f}ms."
        )
        print(
            "Nothing saved or modified. Verify EVERY printed number and word "
            "against its OWN original box before accepting anything."
        )
        return 0
    except (ValueError, FileNotFoundError, OSError, ImportError, RuntimeError) as exc:
        print(f"OFFLINE SIX-BOX OCR ERROR: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

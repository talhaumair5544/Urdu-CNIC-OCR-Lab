#!/usr/bin/env python3
"""Offline final manual verification of two back-side Chak numbers.

After six-box + digit-only OCR, show the actual saved line (#3/#6)
and numeric crop together. OCR candidates are NOT trusted. The operator
must TYPE each digit string twice, tick image verification for each, and
explicitly approve a final local save. No autofill from model, geography,
other address or identity number. No API, network, public Git commit,
SecureEntry modification or unattended person-record update.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
from uuid import uuid4

from back_digit_compare_onnx import classify_result
from front_ppocrv5_english_onnx import (
    DEFAULT_MODEL, DEFAULT_YAML, read_characters, run_recognizer,
)
from six_box_digit_enhance import (
    latest_complete_digit_check, proposed_numeric_token,
)
from six_box_digit_verify import number_source_paths
from six_box_geo_ocr import latest_complete_session

LABELS = (("current", 3), ("permanent", 6))


def validate_human_entry(first: str, again: str, checked: bool) -> str:
    """Fail closed on any missing, mismatched, unverified or non-numeric entry."""
    if not checked:
        raise ValueError("Operator must verify the ORIGINAL image, not the OCR candidate")
    first, again = first.strip(), again.strip()
    if not re.fullmatch(r"[0-9]{1,6}", first):
        raise ValueError("Enter 1 to 6 ASCII digits, exactly as printed")
    if first != again:
        raise ValueError("Repeated digit entry does not match; inspect original image")
    return first


def build_verified_record(entered: dict[str, dict]) -> dict:
    """Do not infer that current/permanent numbers MUST be equal."""
    if not isinstance(entered, dict) or set(entered) != {"current", "permanent"}:
        raise ValueError("Both addresses must be independently verified")
    approved = {}
    for area, _serial in LABELS:
        field = entered[area]
        if not isinstance(field, dict):
            raise ValueError(f"{area}: Missing human entry")
        number = validate_human_entry(
            field.get("first", ""), field.get("again", ""),
            field.get("image_checked", False),
        )
        approved[area] = {
            "chak_number": number,
            "human_verified_against_original_image": True,
            "automatic_ocr_approval": False,
        }
    return {
        "verification_method": "human_double_entry_from_original_local_image",
        "status": "locally_verified_operator_input_only",
        "current_address": approved["current"],
        "permanent_address": approved["permanent"],
        "references_used_to_determine_digits": "none",
        "production_record_updated": False,
        "image_or_ocr_uploaded": False,
    }


def save_verified_local(session: Path, record: dict) -> Path:
    """Only after a separate user final-save action; exclusive local file."""
    # Revalidate the digits even when called programmatically.
    for field in ("current_address", "permanent_address"):
        entry = record.get(field, {})
        if not (isinstance(entry, dict) and
                re.fullmatch(r"[0-9]{1,6}", str(entry.get("chak_number", ""))) and
                entry.get("human_verified_against_original_image") is True and
                entry.get("automatic_ocr_approval") is False):
            raise ValueError("Local review record is not human-approved")
    root = Path(session)
    if not root.is_dir():
        raise FileNotFoundError("Saved six-box session directory missing")
    target_dir = root / "manual_digit_reviews"
    target_dir.mkdir(parents=True, exist_ok=True)
    name = (
        "verified_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") +
        "_" + uuid4().hex[:10] + ".json"
    )
    dest = target_dir / name
    data = {**record, "saved_utc": datetime.now(timezone.utc).isoformat()}
    # Do not save raw OCR, source photo, person details or complete addresses.
    fd = os.open(str(dest), os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return dest


def recognize_review_hints(crops: dict[str, Path], model: Path,
                           metadata: Path, threads: int) -> dict[str, dict]:
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    characters = read_characters(metadata)
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    session = ort.InferenceSession(
        str(model), sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    hints = {}
    for area, _ in LABELS:
        raw, ms = run_recognizer(session, characters, crops[area], 960, np, Image)
        hint = proposed_numeric_token(raw)
        hints[area] = {**hint, "inference_ms": round(ms, 1)}
    return hints


def interactive_review(sources: dict[str, Path], crops: dict[str, Path],
                       hints: dict[str, dict], session: Path) -> Path | None:
    import tkinter as tk
    from tkinter import messagebox
    from PIL import Image, ImageTk

    accepted: dict[str, dict] = {}
    saved: dict[str, Path | None] = {"path": None}
    root = tk.Tk()
    root.title("OFFLINE ORIGINAL-IMAGE VERIFICATION | Two Chak Numbers")
    root.geometry("1080x730")
    root.minsize(750, 540)

    heading = tk.Frame(root, padx=18, pady=12)
    heading.pack(fill="x")
    tk.Label(
        heading, text="OFFLINE FINAL DIGIT VERIFICATION",
        font=("Segoe UI", 16, "bold"),
    ).pack(anchor="w")
    tk.Label(
        heading,
        text="The OCR result is only a HINT. Type the printed number TWICE "
             "after inspecting its ORIGINAL LINE and digit crop. "
             "The two addresses may legitimately differ.",
        font=("Segoe UI", 10), wraplength=980, justify="left",
    ).pack(anchor="w", pady=(5, 0))
    step_label = tk.Label(heading, font=("Segoe UI", 12, "bold"))
    step_label.pack(anchor="w", pady=(9, 0))

    line_panel = tk.Frame(root)
    line_panel.pack(fill="both", expand=True, padx=18, pady=5)
    tk.Label(
        line_panel, text="ORIGINAL SAVED ADDRESS LINE (not OCR text)",
        font=("Segoe UI", 10, "bold"),
    ).pack(anchor="w")
    original_label = tk.Label(line_panel, bg="#27303c", fg="white")
    original_label.pack(fill="both", expand=True, pady=5)
    tk.Label(
        line_panel, text="NUMBER-ONLY CROP — magnified for visual verification",
        font=("Segoe UI", 10, "bold"),
    ).pack(anchor="w")
    digit_label = tk.Label(line_panel, bg="#27303c", fg="white")
    digit_label.pack(fill="both", expand=True, pady=5)

    review = tk.Frame(root, padx=18, pady=9)
    review.pack(fill="x")
    hint_label = tk.Label(review, font=("Segoe UI", 10),
                          justify="left", anchor="w")
    hint_label.pack(fill="x")
    entry1 = tk.StringVar()
    entry2 = tk.StringVar()
    checked = tk.BooleanVar(value=False)
    fields = tk.Frame(review)
    fields.pack(anchor="w", pady=6)
    tk.Label(fields, text="Digits seen in original image:").grid(row=0, column=0, sticky="w")
    one = tk.Entry(fields, textvariable=entry1, width=18, font=("Consolas", 12))
    one.grid(row=0, column=1, padx=10, pady=4)
    tk.Label(fields, text="Retype same digits:").grid(row=1, column=0, sticky="w")
    two = tk.Entry(fields, textvariable=entry2, width=18, font=("Consolas", 12))
    two.grid(row=1, column=1, padx=10, pady=4)
    tk.Checkbutton(
        review, variable=checked,
        text="I have inspected the ORIGINAL printed image, not only the OCR suggestion.",
    ).pack(anchor="w", pady=4)
    buttons = tk.Frame(root, padx=18, pady=12)
    buttons.pack(fill="x")

    refs = {"line": None, "number": None}
    index = {"position": 0}

    def scaled_photo(path: Path, max_w: int, max_h: int):
        with Image.open(path) as original:
            rgb = original.convert("RGB")
        factor = min(max_w / rgb.width, max_h / rgb.height, 5.0)
        width = max(1, round(rgb.width * factor))
        height = max(1, round(rgb.height * factor))
        return ImageTk.PhotoImage(rgb.resize((width, height), Image.Resampling.NEAREST))

    def load_step():
        area, box = LABELS[index["position"]]
        step_label.config(
            text=f"STEP {index['position']+1}/2 — BOX #{box} "
                 f"{area.upper()} ADDRESS",
        )
        refs["line"] = scaled_photo(sources[area], 990, 220)
        refs["number"] = scaled_photo(crops[area], 650, 135)
        original_label.config(image=refs["line"])
        digit_label.config(image=refs["number"])
        hint = hints[area]
        hint_label.config(
            text=f"Unverified OCR raw: {hint['raw_private']!r}; "
                 f"possible numeric substring: {hint['possible_digits_private']!r}\n"
                 f"Status: {hint['status']}. NEVER accepted automatically.",
        )
        entry1.set("")
        entry2.set("")
        checked.set(False)
        button_next.config(
            text="Confirm image & Next" if index["position"] == 0
            else "Confirm image & Final Save",
        )
        one.focus_set()

    def confirm_step():
        area, _ = LABELS[index["position"]]
        try:
            validate_human_entry(entry1.get(), entry2.get(), checked.get())
        except ValueError as exc:
            messagebox.showwarning("Not verified — no record saved", str(exc))
            return
        accepted[area] = {
            "first": entry1.get().strip(),
            "again": entry2.get().strip(),
            "image_checked": checked.get(),
        }
        if index["position"] == 0:
            index["position"] = 1
            load_step()
            return
        try:
            record = build_verified_record(accepted)
        except ValueError as exc:
            messagebox.showerror("Approval invalid", str(exc))
            return
        if not messagebox.askyesno(
            "EXPLICIT LOCAL SAVE APPROVAL",
            "Current: " + record["current_address"]["chak_number"] + "\n"
            "Permanent: " + record["permanent_address"]["chak_number"] + "\n\n"
            "Are BOTH copied exactly from their own original images?\n"
            "Only a private local review JSON will be saved. "
            "No SecureEntry database change.",
        ):
            return
        try:
            saved["path"] = save_verified_local(session, record)
        except (ValueError, FileNotFoundError, OSError) as exc:
            messagebox.showerror("Local save FAILED", str(exc))
            return
        root.destroy()

    button_next = tk.Button(
        buttons, text="Confirm image & Next", command=confirm_step,
        padx=18, pady=8,
    )
    button_next.pack(side="left")
    tk.Button(
        buttons, text="Cancel — do NOT save", command=root.destroy,
        padx=18, pady=8,
    ).pack(side="left", padx=12)
    load_step()
    root.mainloop()
    return saved["path"]


def main() -> int:
    p = argparse.ArgumentParser(
        description="Human double-entry verification of existing two Chak numbers"
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--latest", action="store_true")
    group.add_argument("--session", type=Path)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--metadata", type=Path, default=DEFAULT_YAML)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    if not 1 <= a.threads <= 32:
        p.error("Threads must be 1..32")
    try:
        folder = latest_complete_session() if a.latest else a.session
        sources = number_source_paths(folder)
        crops = latest_complete_digit_check(folder)
        if not a.model.is_file() or not a.metadata.is_file():
            raise FileNotFoundError("Installed offline PaddleOCR English ONNX missing")
        hints = recognize_review_hints(crops, a.model, a.metadata, a.threads)
        path = interactive_review(sources, crops, hints, folder)
        if path is None:
            print("OPERATOR CANCELLED. No local approval record saved.")
        else:
            print("EXPLICITLY IMAGE-VERIFIED DIGIT REVIEW SAVED LOCALLY:", path)
            print("Digits NOT sent to SecureEntry; no production person saved.")
        return 0
    except Exception as exc:
        print(f"OFFLINE MANUAL REVIEW FAILED: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

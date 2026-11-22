#!/usr/bin/env python3
"""OFFLINE Windows: reselect ONLY Box 6 Chak digits, reuse verified Box 3 crop.

Reads the existing complete six-box session and latest COMPLETE number-check
pair from ignored outputs/. A zoomable, scrollable GUI displays the original
Box 6 text line so the operator can crop ONLY the printed numeric glyphs.
On explicit crop confirmation, a NEW isolated digit_check pair is created:
a copy of the previous current-digit crop and the newly selected permanent
crop. No six-box recapture, overwrite, network, identity storage or auto-save
of OCR text. ONNX text is UNVERIFIED and never used to edit a person record.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

from PIL import Image, ImageTk

from front_crop_gui import map_rect
from front_ppocrv5_english_onnx import DEFAULT_MODEL, DEFAULT_YAML, read_characters
from six_box_digit_verify import number_source_paths, unique_check_dir
from six_box_digit_enhance import (
    VARIANTS, infer_variant, latest_complete_digit_check,
    proposed_numeric_token, show_variant, summary, variants_for,
)
from six_box_geo_ocr import latest_complete_session


def save_new_pair(session: Path, old_current: Path, permanent_image: Image.Image) -> dict[str, Path]:
    """Only call AFTER the operator explicitly approves the new numeric crop."""
    if not old_current.is_file() or not isinstance(permanent_image, Image.Image):
        raise ValueError("Verified prior current crop and new image crop required")
    if min(permanent_image.size) < 8:
        raise ValueError("Tight crop too small to read")
    target_dir = unique_check_dir(session)
    target_dir.mkdir(parents=True, exist_ok=False)
    current_dest = target_dir / "current.png"
    permanent_dest = target_dir / "permanent.png"
    try:
        shutil.copyfile(old_current, current_dest)
        permanent_image.convert("RGB").save(permanent_dest)
        if min(current_dest.stat().st_size, permanent_dest.stat().st_size) < 100:
            raise ValueError("Incomplete saved number crops")
    except Exception:
        current_dest.unlink(missing_ok=True)
        permanent_dest.unlink(missing_ok=True)
        target_dir.rmdir()
        raise
    return {"current": current_dest, "permanent": permanent_dest}


def select_permanent_digits(original_image: Path) -> Image.Image | None:
    """GUI selects a single tightly bounded ROI from the saved Box #6 line."""
    import tkinter as tk
    from tkinter import messagebox

    if not original_image.is_file():
        raise FileNotFoundError("Saved Box #6 original line missing")
    with Image.open(original_image) as source:
        original = source.convert("RGB")

    root = tk.Tk()
    root.title("OFFLINE BOX #6 | Permanent Chak Digits — Precision Re-Crop")
    root.geometry("1180x670")
    root.minsize(760, 470)

    chosen: dict[str, Image.Image | None] = {"crop": None}
    state = {"display_size": (0, 0), "start": None, "end": None,
             "rectangle": None, "tk_image": None, "zoom": "3x"}

    title = tk.Frame(root, padx=12, pady=12)
    title.pack(fill="x")
    tk.Label(
        title, text="BOX #6 — PERMANENT ADDRESS: SELECT DIGITS ONLY",
        font=("Segoe UI", 15, "bold"),
    ).pack(anchor="w")
    tk.Label(
        title, text="Your six saved address boxes and current digit crop are reused. "
        "Zoom/scroll to the printed number, avoiding adjacent Urdu strokes. "
        "Crop confirmation approves the REGION ONLY, never the OCR digits.",
        font=("Segoe UI", 10), wraplength=1100, justify="left",
    ).pack(anchor="w", pady=(4, 0))

    outer = tk.Frame(root)
    outer.pack(fill="both", expand=True, padx=12, pady=8)
    canvas = tk.Canvas(outer, bg="#202633", highlightthickness=0, cursor="crosshair")
    scrollbar_x = tk.Scrollbar(outer, orient="horizontal", command=canvas.xview)
    scrollbar_y = tk.Scrollbar(outer, orient="vertical", command=canvas.yview)
    canvas.configure(xscrollcommand=scrollbar_x.set, yscrollcommand=scrollbar_y.set)
    outer.columnconfigure(0, weight=1)
    outer.rowconfigure(0, weight=1)
    canvas.grid(row=0, column=0, sticky="nsew")
    scrollbar_y.grid(row=0, column=1, sticky="ns")
    scrollbar_x.grid(row=1, column=0, sticky="ew")

    message = tk.Label(root, text="Use mouse wheel/scrollbars to locate digits.",
                       anchor="w", padx=15, pady=7)
    message.pack(fill="x")

    def clear():
        state["start"] = state["end"] = None
        if state["rectangle"] is not None:
            canvas.delete(state["rectangle"])
            state["rectangle"] = None

    def render():
        clear()
        canvas.update_idletasks()
        viewport_w = max(250, canvas.winfo_width()-10)
        viewport_h = max(120, canvas.winfo_height()-10)
        if state["zoom"] == "Fit":
            scale = min(viewport_w/original.width, viewport_h/original.height)
        else:
            scale = float(state["zoom"].replace("x", ""))
        width = max(1, round(original.width * scale))
        height = max(1, round(original.height * scale))
        resized = original.resize((width, height), Image.Resampling.LANCZOS)
        state["tk_image"] = ImageTk.PhotoImage(resized)
        state["display_size"] = (width, height)
        canvas.delete("all")
        canvas.create_image(0, 0, anchor="nw", image=state["tk_image"])
        canvas.configure(scrollregion=(0, 0, width, height))
        canvas.xview_moveto(0.0)
        canvas.yview_moveto(0.0)
        message.config(text=f"Zoom: {state['zoom']}. Drag tightly around all Chak digits "
                       "and exclude any parts of Urdu words.")

    def set_zoom(value: str):
        state["zoom"] = value
        render()

    def press(evt):
        x, y = canvas.canvasx(evt.x), canvas.canvasy(evt.y)
        width, height = state["display_size"]
        if not (0 <= x <= width and 0 <= y <= height):
            return
        clear()
        state["start"] = (x, y)
        state["end"] = (x, y)
        state["rectangle"] = canvas.create_rectangle(
            x, y, x, y, outline="#00e3a7", width=3,
        )

    def move(evt):
        if state["start"] is None or state["rectangle"] is None:
            return
        width, height = state["display_size"]
        x = max(0, min(width, canvas.canvasx(evt.x)))
        y = max(0, min(height, canvas.canvasy(evt.y)))
        state["end"] = (x, y)
        canvas.coords(state["rectangle"], *state["start"], *state["end"])

    def release(evt):
        if state["start"] is not None:
            width, height = state["display_size"]
            state["end"] = (
                max(0, min(width, canvas.canvasx(evt.x))),
                max(0, min(height, canvas.canvasy(evt.y))),
            )
            message.config(text="Review green box. Click Preview & Save NEW Crop.")

    canvas.bind("<ButtonPress-1>", press)
    canvas.bind("<B1-Motion>", move)
    canvas.bind("<ButtonRelease-1>", release)
    canvas.bind("<MouseWheel>", lambda evt: canvas.yview_scroll(
        -1 if evt.delta > 0 else 1, "units"
    ))

    controls = tk.Frame(root, padx=12, pady=6)
    controls.pack(fill="x")
    for zoom in ("Fit", "2x", "3x", "4x"):
        tk.Button(controls, text=zoom, width=7,
                  command=lambda z=zoom: set_zoom(z)).pack(side="left", padx=3)
    tk.Button(controls, text="Clear", width=10, command=clear).pack(
        side="left", padx=7
    )

    def approve():
        if state["start"] is None or state["end"] is None:
            messagebox.showwarning("No selection", "Drag a box over ONLY digits.")
            return
        try:
            rect = map_rect(
                state["start"], state["end"],
                state["display_size"], original.size,
            )
            crop = original.crop(rect)
            if min(crop.size) < 8:
                raise ValueError("Crop too small")
        except Exception as exc:
            messagebox.showerror("Invalid selection", str(exc))
            return

        confirm = tk.Toplevel(root)
        confirm.title("Check this NUMBER-ONLY crop, not its OCR value")
        confirm.transient(root)
        confirm.grab_set()
        tk.Label(
            confirm,
            text="Does this contain ALL printed number digits and NO neighboring "
            "Urdu characters or stray marks?",
            wraplength=700, font=("Segoe UI", 11, "bold"),
        ).pack(padx=16, pady=12)
        factor = min(8, max(2, int(700 / max(crop.width, 1))))
        zoomed = crop.resize((crop.width*factor, crop.height*factor),
                             Image.Resampling.NEAREST)
        shown = ImageTk.PhotoImage(zoomed)
        picture = tk.Label(confirm, image=shown)
        picture.image = shown
        picture.pack(padx=16, pady=8)
        approved = {"yes": False}

        def save():
            approved["yes"] = True
            confirm.destroy()

        tk.Button(confirm, text="YES — Save THIS REVISED CROP", width=34,
                  command=save).pack(pady=5)
        tk.Button(confirm, text="NO — Select Again", width=34,
                  command=confirm.destroy).pack(pady=(0, 12))
        confirm.protocol("WM_DELETE_WINDOW", confirm.destroy)
        root.wait_window(confirm)
        if approved["yes"]:
            chosen["crop"] = crop
            root.destroy()

    tk.Button(controls, text="Preview & Save NEW Crop", width=28,
              command=approve).pack(side="left", padx=6)
    tk.Button(controls, text="Cancel without changes", width=25,
              command=root.destroy).pack(side="left", padx=6)
    root.after(75, render)
    root.mainloop()
    return chosen["crop"]


def run_offline_variants(crops: dict[str, Path], *, model: Path,
                         metadata: Path, threads: int, show_digits: bool) -> int:
    import numpy as np
    import onnxruntime as ort
    from PIL import ImageOps

    chars = read_characters(metadata)
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    session = ort.InferenceSession(
        str(model), sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    print("=== NEW PERMANENT NUMBER CROP — OFFLINE PADDLEOCR RECHECK ===")
    print("Current crop reused from previous manual selection; Box 6 crop reselected.")
    print("OCR strings only in memory/local console; no auto-correction or identity storage.")
    summary_by_area = {}
    for label, box in (("current", 3), ("permanent", 6)):
        print(f"BOX #{box} ({label.upper()}):")
        with Image.open(crops[label]) as photo:
            samples = variants_for(photo, ImageOps)
        results = []
        for variant in VARIANTS:
            raw, elapsed = infer_variant(
                session, chars, samples[variant], 960, np, Image,
            )
            report = proposed_numeric_token(raw)
            results.append(report)
            show_variant(label, variant, report, elapsed, show_digits)
        verdict = summary(results)
        summary_by_area[label] = verdict
        print(f"  {verdict['status']}  |  "
              f"clean numeric-only: {verdict['clean_variants']}/3")
        if show_digits:
            print("  PRIVATE tentative options, NOT approved:",
                  verdict["tentative_options_private"])
    print("No candidate automatically chosen; each original digit needs visual verification.")
    print("Current/permanent addresses may differ. Production SecureEntry untouched.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Zoomed, single-Box-6 recrop + existing offline PaddleOCR review"
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--latest", action="store_true")
    src.add_argument("--session", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_YAML)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--show-digits", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.threads <= 32:
        parser.error("--threads must be 1..32")
    try:
        session = latest_complete_session() if args.latest else args.session
        previous = latest_complete_digit_check(session)
        source = number_source_paths(session)["permanent"]
        if not args.model.is_file() or not args.metadata.is_file():
            raise FileNotFoundError("Installed PaddleOCR ONNX model/metadata missing")
        print("Reusing previous Box #3 current number and opening original saved Box #6.")
        crop = select_permanent_digits(source)
        if crop is None:
            print("CANCELLED: no new pair created, old crops unchanged.")
            return 0
        new_pair = save_new_pair(session, previous["current"], crop)
        print("NEW PRIVATE CHECK PAIR:", new_pair["permanent"].parent)
        return run_offline_variants(
            new_pair, model=args.model, metadata=args.metadata,
            threads=args.threads, show_digits=args.show_digits,
        )
    except Exception as exc:
        print(f"OFFLINE RECROP FAILED: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

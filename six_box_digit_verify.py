#!/usr/bin/env python3
"""Offline number-only visual cross-check from an existing SIX-BOX session.

Uses the saved Box #3 (current numeric address line) and Box #6
(permanent numeric address line); never asks to repeat six boxes.
Operator manually selects ONLY the printed Chak digits in each crop and
approves an enlarged preview. A single local PaddleOCR English ONNX session
then reads both independently. NO automatic change to Urdu OCR, geo data,
person record, or scanned card. All images stay in ignored outputs.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
from uuid import uuid4

from back_digit_compare_onnx import classify_result, relationship, printable_result
from front_crop_gui import map_rect
from front_ppocrv5_english_onnx import (
    DEFAULT_MODEL, DEFAULT_YAML, read_characters, run_recognizer,
)
from six_box_geo_ocr import latest_complete_session, validate_session

# Serial 3 = current second text line. Serial 6 = permanent second text line.
NUMBER_BOXES = (("current", 3), ("permanent", 6))


def number_source_paths(folder: Path) -> dict[str, Path]:
    paths = validate_session(folder)
    return {area: paths[number - 1] for area, number in NUMBER_BOXES}


def unique_check_dir(folder: Path) -> Path:
    """One new isolated local verification per GUI run, no stale crop mixing."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return folder / "digit_checks" / f"check_{stamp}_{uuid4().hex[:8]}"


def run_gui(sources: dict[str, Path], check_dir: Path) -> dict[str, Path] | None:
    import tkinter as tk
    from tkinter import messagebox
    from PIL import Image, ImageTk

    class DigitGUI:
        def __init__(self):
            self.root = tk.Tk()
            self.root.title("OFFLINE SIX-BOX | Verify Chak Digits in BOX 3 and BOX 6")
            self.root.geometry("1160x720")
            self.root.minsize(710, 470)
            self.step = 0
            self.preview = None
            self.photo = None
            self.image = None
            self.display_size = (0, 0)
            self.start = None
            self.end = None
            self.drag_id = None
            self.saved = {}

            header = tk.Frame(self.root, padx=16, pady=12)
            header.pack(fill="x")
            tk.Label(
                header, text="OFFLINE NUMBER-ONLY VERIFICATION (NO UPLOAD)",
                font=("Segoe UI", 15, "bold"),
            ).pack(anchor="w")
            tk.Label(
                header, text="Your 6 address boxes are already saved. "
                "Select ONLY the printed 3-digit Chak number; NO Urdu words, "
                "labels, other card numbers, QR or background.",
                wraplength=1000,
                font=("Segoe UI", 10),
            ).pack(anchor="w", pady=(5, 0))
            self.step_label = tk.Label(
                header, text="", font=("Segoe UI", 12, "bold"),
            )
            self.step_label.pack(anchor="w", pady=(8, 0))

            self.canvas = tk.Canvas(
                self.root, bg="#202634", cursor="crosshair",
                highlightthickness=0,
            )
            self.canvas.pack(fill="both", expand=True, padx=12, pady=8)
            self.canvas.bind("<ButtonPress-1>", self.press)
            self.canvas.bind("<B1-Motion>", self.drag)
            self.canvas.bind("<ButtonRelease-1>", self.release)
            self.canvas.bind("<Configure>", self.on_resize)

            row = tk.Frame(self.root, padx=12, pady=10)
            row.pack(fill="x")
            tk.Button(row, text="Clear Selection", width=20,
                      command=self.clear).pack(side="left", padx=5)
            tk.Button(row, text="Preview & Save Digits", width=24,
                      command=self.approve).pack(side="left", padx=5)
            tk.Button(row, text="Cancel / Exit", width=19,
                      command=self.cancel).pack(side="left", padx=5)
            self.status = tk.Label(
                self.root, text="", anchor="w", padx=14, pady=8,
            )
            self.status.pack(fill="x")
            self.root.protocol("WM_DELETE_WINDOW", self.cancel)
            self.load_step()

        def label(self):
            area, serial = NUMBER_BOXES[self.step]
            self.step_label.config(
                text=f"STEP {self.step+1}/2 — BOX #{serial}: "
                f"{area.upper()} address number ONLY"
            )

        def load_step(self):
            area, _serial = NUMBER_BOXES[self.step]
            with Image.open(sources[area]) as image:
                self.image = image.convert("RGB")
            self.label()
            self.clear()
            self.root.after(60, self.render)
            self.status.config(
                text="Drag a tight rectangle around the numeric digits, "
                "then inspect the enlarged preview."
            )

        def on_resize(self, event):
            if self.image is not None:
                self.clear()
                if event.width >= 2 and event.height >= 2:
                    self.root.after(50, self.render)

        def render(self):
            if self.image is None:
                return
            self.canvas.update_idletasks()
            space_w = max(180, self.canvas.winfo_width() - 16)
            space_h = max(140, self.canvas.winfo_height() - 16)
            w, h = self.image.size
            # Prefer enlarged line display to make tiny glyphs selectable.
            factor = min(space_w / w, space_h / h, 4.0)
            dw, dh = max(1, round(w * factor)), max(1, round(h * factor))
            self.display_size = (dw, dh)
            self.preview = self.image.resize(
                (dw, dh), Image.Resampling.LANCZOS
            )
            self.photo = ImageTk.PhotoImage(self.preview)
            self.canvas.delete("all")
            self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
            self.start = self.end = None
            self.drag_id = None

        def clear(self):
            self.start = self.end = None
            if self.drag_id is not None:
                self.canvas.delete(self.drag_id)
                self.drag_id = None

        def press(self, event):
            if not (0 <= event.x <= self.display_size[0]
                    and 0 <= event.y <= self.display_size[1]):
                return
            self.clear()
            self.start = (event.x, event.y)
            self.end = self.start
            self.drag_id = self.canvas.create_rectangle(
                *self.start, *self.end, outline="#12daa6", width=3,
            )

        def drag(self, event):
            if self.start is None or self.drag_id is None:
                return
            x = max(0, min(self.display_size[0], event.x))
            y = max(0, min(self.display_size[1], event.y))
            self.end = (x, y)
            self.canvas.coords(self.drag_id, *self.start, *self.end)

        def release(self, event):
            if self.start is not None:
                self.end = (
                    max(0, min(self.display_size[0], event.x)),
                    max(0, min(self.display_size[1], event.y)),
                )

        def approve(self):
            if self.image is None or self.start is None or self.end is None:
                messagebox.showwarning(
                    "Select digits", "Draw a rectangle ONLY over Chak digits."
                )
                return
            try:
                rect = map_rect(
                    self.start, self.end, self.display_size, self.image.size,
                )
                crop = self.image.crop(rect)
                if min(crop.size) < 8:
                    raise ValueError("Number crop too small")
            except Exception as exc:
                messagebox.showerror("Crop not valid", str(exc))
                return
            confirm = tk.Toplevel(self.root)
            confirm.title("Verify numeric crop from original saved text line")
            confirm.transient(self.root)
            confirm.grab_set()
            area, number = NUMBER_BOXES[self.step]
            tk.Label(
                confirm, text=f"BOX #{number} — {area.upper()}: Does this "
                "show ALL and ONLY the numeric glyphs?",
                font=("Segoe UI", 11, "bold"), wraplength=680,
            ).pack(padx=20, pady=12)
            zoom = min(7, max(2, int(640 / max(crop.width, 1))))
            shown = crop.resize(
                (crop.width * zoom, crop.height * zoom),
                Image.Resampling.NEAREST,
            )
            rendered = ImageTk.PhotoImage(shown)
            image_label = tk.Label(confirm, image=rendered)
            image_label.image = rendered
            image_label.pack(padx=14, pady=8)
            approved = {"yes": False}
            def yes():
                approved["yes"] = True
                confirm.destroy()
            tk.Button(confirm, text="YES — Save this number crop",
                      command=yes, width=34).pack(pady=4)
            tk.Button(confirm, text="NO — Select Again",
                      command=confirm.destroy, width=34).pack(pady=(0, 14))
            confirm.protocol("WM_DELETE_WINDOW", confirm.destroy)
            self.root.wait_window(confirm)
            if not approved["yes"]:
                return
            try:
                check_dir.mkdir(parents=True, exist_ok=True)
                destination = check_dir / f"{area}.png"
                crop.save(destination)
                self.saved[area] = destination
            except Exception as exc:
                messagebox.showerror("Local save failed", str(exc))
                return
            if self.step == 0:
                self.step = 1
                self.load_step()
            else:
                self.status.config(
                    text="Both number crops saved locally. Running offline ONNX check next."
                )
                self.root.destroy()

        def cancel(self):
            self.saved = {}
            self.root.destroy()

    gui = DigitGUI()
    gui.root.mainloop()
    if len(gui.saved) != 2:
        return None
    return gui.saved


def compare_offline(crops: dict[str, Path], *, model: Path,
                    metadata: Path, threads: int, show_digits: bool) -> int:
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    chars = read_characters(metadata)
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    session = ort.InferenceSession(
        str(model), sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    print("=== INDEPENDENT OFFLINE PADDLEOCR CHAK DIGIT CHECK ===")
    print("ROI cropped manually from already saved Box 3 and Box 6.")
    print("No private OCR output saved; model is separate from UTRNet.")
    reports = {}
    for area, number in NUMBER_BOXES:
        raw, milliseconds = run_recognizer(
            session, chars, crops[area], 960, np, Image,
        )
        reports[area] = classify_result(raw)
        print(f"BOX #{number}: {milliseconds:.1f} ms model inference")
        printable_result(area, reports[area], show_digits=show_digits)
    print("CURRENT vs PERMANENT:", relationship(
        reports["current"], reports["permanent"]
    ))
    print(
        "Paddle result is UNVERIFIED, even if two digits strings agree. "
        "Only the original image may confirm a numeral."
    )
    print("No changes made to raw Urdu OCR, geography, or production.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Windows offline number-only recheck using stored 6-box session"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--latest", action="store_true",
                       help="Use most recent COMPLETE private six-box GUI session")
    group.add_argument("--session", type=Path,
                       help="Select specific complete private six-box session")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_YAML)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--show-digits", action="store_true",
                        help="Print PRIVATE OCR digits to this PC console only")
    a = parser.parse_args()
    if not 1 <= a.threads <= 32:
        parser.error("--threads must be 1..32")
    try:
        folder = latest_complete_session() if a.latest else a.session
        sources = number_source_paths(folder)
        if not a.model.is_file() or not a.metadata.is_file():
            raise FileNotFoundError("Existing Paddle English ONNX weights/metadata missing")
        check_dir = unique_check_dir(folder)
        crops = run_gui(sources, check_dir)
        if not crops:
            print("Cancelled or incomplete. NO OCR and no automatic corrections.")
            return 0
        return compare_offline(
            crops, model=a.model, metadata=a.metadata,
            threads=a.threads, show_digits=a.show_digits,
        )
    except Exception as exc:
        print(f"OFFLINE SIX-BOX NUMBER CHECK FAILED: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

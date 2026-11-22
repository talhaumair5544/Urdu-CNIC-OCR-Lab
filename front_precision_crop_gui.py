#!/usr/bin/env python3
"""Windows offline CNIC FRONT precision crop + immediate OCR research review.

The prior 297x92 ID crop produced 'Identity Number' text in some OCR
variants, suggesting its printed field label may be inside the selected
region. Let a human redraw exactly THREE VALUE-ONLY regions (Name, Father,
13-digit ID), with zoom, scroll, numbered overlay and per-crop preview.
Save to a NEW ignored private session; never overwrite old front crops.

After explicit Finish, read each new crop with the installed English
PP-OCRv5 ONNX recognizer ONCE, comparing original and 2x horizontal
diagnostic variant. No OCR output written, no identity auto-approval,
network access or SecureEntry production changes.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import sys
from uuid import uuid4

from PIL import Image, ImageTk
from front_crop_gui import map_rect
from front_ppocrv5_english_onnx import (
    DEFAULT_MODEL, DEFAULT_YAML, parse_cnic, read_characters,
)
from front_ocr_geometry_sweep import horizontal_expand
from multi_box_crop_gui import create_numbered_overview
from six_box_digit_enhance import infer_variant

ROOT = Path(__file__).resolve().parent
PRIVATE_ROOT = ROOT / "outputs" / "front_precision"
FRONT_FIELDS = (
    ("name", "NAME VALUE ONLY (exclude Name label)"),
    ("father", "FATHER NAME VALUE ONLY (exclude Father label)"),
    ("cnic", "13-DIGIT ID VALUE ONLY (exclude Identity Number label)"),
)


def front_filename(index: int, role: str) -> str:
    if index not in (1, 2, 3) or role != FRONT_FIELDS[index-1][0]:
        raise ValueError("Unexpected front-side crop role/order")
    return f"{index:02d}_{role}.png"


def new_private_session(root: Path = PRIVATE_ROOT) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    dest = root / (
        f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}_"
        f"{uuid4().hex[:8]}"
    )
    dest.mkdir(parents=True, exist_ok=False)
    return dest


def analyse_readings(field: str, raws: list[str]) -> dict:
    """Report diagnostics only; do not infer any actual person's characters."""
    if field not in {x[0] for x in FRONT_FIELDS} or not raws:
        raise ValueError("Unknown field or missing OCR passes")
    result = {
        "field": field,
        "readings_agree": len(set(raws)) == 1,
        "requires_original_image_verification": True,
        "automatic_approval": False,
        "production_safe_to_autofill": False,
    }
    if field == "cnic":
        result["syntax_passes"] = sum(
            bool(parse_cnic(raw)["format_5_7_1_or_13_digits"])
            for raw in raws
        )
        lowered = " ".join(raws).lower()
        result["possible_field_label_contamination"] = (
            "identity" in lowered or "number" in lowered
        )
        result["has_nondigit_characters"] = any(
            re.search(r"[^0-9\-]", text) for text in raws
        )
    return result


def mask_number_groups(text: str) -> str:
    """Avoid accidentally displaying a complete personal ID in console."""
    return re.sub(r"[0-9]+", lambda match: "X" * len(match.group(0)), text)


def run_offline_ocr(session_dir: Path, threads: int = 4,
                    model: Path = DEFAULT_MODEL,
                    metadata: Path = DEFAULT_YAML,
                    show_text: bool = False) -> int:
    import numpy as np
    import onnxruntime as ort

    if not model.is_file() or not metadata.is_file():
        raise FileNotFoundError("Previously installed offline English PP-OCRv5 model missing")
    inputs = {}
    for idx, (role, _) in enumerate(FRONT_FIELDS, start=1):
        path = session_dir / front_filename(idx, role)
        if not path.is_file():
            raise FileNotFoundError(f"Confirmed local field crop not found: {role}")
        inputs[role] = path
    chars = read_characters(metadata)
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    session = ort.InferenceSession(
        str(model), sess_options=options, providers=["CPUExecutionProvider"],
    )
    print("=== OFFLINE FRONT PRECISION VALUE-ONLY OCR ===")
    print("Three NEW operator-approved crop regions; ONE ONNX model load.")
    print("2x horizontal diagnostic variant does NOT certify text/digits.")
    print("No OCR strings saved/uploaded, no automatic identity updates.")
    for idx, (role, _) in enumerate(FRONT_FIELDS, start=1):
        with Image.open(inputs[role]) as im:
            image = im.convert("RGB")
        results = []
        print(f"BOX {idx} {role.upper()}: crop={image.width}x{image.height}")
        for mult in (1, 2):
            trial = horizontal_expand(image, mult, Image)
            raw, milliseconds = infer_variant(
                session, chars, trial, 960, np, Image,
            )
            results.append(raw)
            if role == "cnic":
                valid = parse_cnic(raw)["format_5_7_1_or_13_digits"]
                print(f"  {mult}x: {milliseconds:.1f}ms; "
                      f"5-7-1-format={valid}; output_len={len(raw)} UNVERIFIED")
            else:
                print(f"  {mult}x: {milliseconds:.1f}ms; "
                      f"chars={len(raw)} UNVERIFIED")
            if show_text:
                # Text for local inspection, digit sequences masked even when requested.
                print("  PRIVATE RAW OCR (NUMBERS MASKED):", mask_number_groups(raw))
        report = analyse_readings(role, results)
        if role == "cnic":
            print("  FIELD-LABEL-CONTAMINATION HINT:",
                  report["possible_field_label_contamination"])
            print("  CNIC-format pass count:", report["syntax_passes"], "/ 2")
            print("  Non-digit OCR characters:", report["has_nondigit_characters"])
        print("  Two OCR readings agree:", report["readings_agree"])
        print("  ORIGINAL CARD IMAGE verification required; NO AUTO SAVE.")
    print("DONE. All photos stay in ignored local outputs/front_precision/.")
    return 0


class FrontPrecisionGUI:
    def __init__(self, root, initial: Path | None):
        import tkinter as tk
        from tkinter import filedialog, messagebox

        self.tk = tk
        self.filedialog = filedialog
        self.messagebox = messagebox
        self.root = root
        self.root.title("Offline CNIC FRONT — Precision Value-Only Boxes")
        self.root.geometry("1310x830")
        self.root.minsize(800, 550)
        self.original = None
        self.session_dir = None
        self.completed = False
        self.saved = []
        self.photo = None
        self.display_size = (0, 0)
        self.zoom = "Fit"
        self.start = None
        self.end = None
        self.drawing = None

        header = tk.Frame(root, padx=12, pady=10)
        header.pack(fill="x")
        tk.Label(header, text="OFFLINE CNIC FRONT | THREE PRECISION BOXES",
                 font=("Segoe UI", 16, "bold")).pack(anchor="w")
        tk.Label(
            header,
            text="Select only VALUE text; exclude Name, Father Name and "
                 "Identity Number LABELS. No real CNIC is sent online.",
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(4, 0))
        self.step = tk.Label(header, font=("Segoe UI", 12, "bold"))
        self.step.pack(anchor="w", pady=(6, 0))

        frame = tk.Frame(root)
        frame.pack(fill="both", expand=True, padx=12, pady=6)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(frame, bg="#1e2430", cursor="crosshair",
                                highlightthickness=0)
        scroll_x = tk.Scrollbar(frame, orient="horizontal",
                                command=self.canvas.xview)
        scroll_y = tk.Scrollbar(frame, orient="vertical",
                                command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=scroll_x.set,
                              yscrollcommand=scroll_y.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        scroll_y.grid(row=0, column=1, sticky="ns")
        scroll_x.grid(row=1, column=0, sticky="ew")
        self.canvas.bind("<Button-1>", self.mouse_start)
        self.canvas.bind("<B1-Motion>", self.mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.mouse_finish)
        self.canvas.bind("<MouseWheel>", lambda e: self.canvas.yview_scroll(
            -1 if e.delta > 0 else 1, "units"
        ))

        buttons = tk.Frame(root, padx=12, pady=8)
        buttons.pack(fill="x")
        tk.Button(buttons, text="Open FRONT Image",
                  command=self.pick_image).pack(side="left", padx=3)
        for zoom in ("Fit", "2x", "3x", "4x"):
            tk.Button(buttons, text=zoom, width=6,
                      command=lambda value=zoom: self.set_zoom(value)
                      ).pack(side="left", padx=2)
        tk.Button(buttons, text="Clear Box", command=self.clear_selection
                  ).pack(side="left", padx=4)
        tk.Button(buttons, text="Preview & Save Box",
                  command=self.save_next).pack(side="left", padx=4)
        tk.Button(buttons, text="Undo Last",
                  command=self.undo).pack(side="left", padx=4)
        tk.Button(buttons, text="Finish & Run Offline OCR",
                  command=self.finish).pack(side="left", padx=4)

        self.status = tk.Label(root, text="Open PRIVATE original front image.",
                               anchor="w", padx=14, pady=8)
        self.status.pack(fill="x")
        self.update_step()
        if initial is not None:
            root.after(100, lambda: self.open_file(initial))
        else:
            root.after(100, self.pick_image)

    def pick_image(self):
        file = self.filedialog.askopenfilename(
            title="Select original CNIC FRONT image, local PC only",
            filetypes=[("Pictures", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff")],
        )
        if file:
            self.open_file(Path(file))

    def open_file(self, path: Path):
        if self.saved and not self.messagebox.askyesno(
            "Separate session", "Start new image? Old saved crops will remain locally."
        ):
            return
        try:
            from PIL import ImageOps
            with Image.open(path) as source:
                self.original = ImageOps.exif_transpose(source).convert("RGB")
            if min(self.original.size) < 90:
                raise ValueError("Original image too small")
            self.session_dir = new_private_session()
            self.saved.clear()
            self.completed = False
            self.update_step()
            self.render()
            self.status.config(text="Loaded locally. Select Box 1: NAME VALUE only.")
        except Exception as exc:
            self.messagebox.showerror("Cannot open image", str(exc))

    def update_step(self):
        if len(self.saved) < len(FRONT_FIELDS):
            label = FRONT_FIELDS[len(self.saved)][1]
            self.step.config(text=f"BOX #{len(self.saved)+1} / 3 — {label}")
        else:
            self.step.config(text="All 3 crops saved — click Finish & Run Offline OCR")

    def clear_selection(self):
        self.start = self.end = None
        if self.drawing is not None:
            self.canvas.delete(self.drawing)
            self.drawing = None

    def set_zoom(self, zoom):
        self.zoom = zoom
        self.render()

    def render(self):
        if self.original is None:
            return
        self.canvas.update_idletasks()
        raw_w, raw_h = self.original.size
        view_w = max(220, self.canvas.winfo_width() - 10)
        view_h = max(180, self.canvas.winfo_height() - 10)
        if self.zoom == "Fit":
            factor = min(view_w / raw_w, view_h / raw_h)
        else:
            factor = float(self.zoom[:-1])
        w, h = max(1, round(raw_w * factor)), max(1, round(raw_h * factor))
        self.display_size = (w, h)
        self.photo = ImageTk.PhotoImage(
            self.original.resize((w, h), Image.Resampling.LANCZOS)
        )
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        self.canvas.configure(scrollregion=(0, 0, w, h))
        self.clear_selection()
        for item in self.saved:
            a, b, c, d = item["rect"]
            x1 = a*w/raw_w
            y1 = b*h/raw_h
            x2 = c*w/raw_w
            y2 = d*h/raw_h
            self.canvas.create_rectangle(x1, y1, x2, y2,
                                         outline="#e11d48", width=3)
            self.canvas.create_rectangle(x1, max(0, y1-24),
                                         x1+34, max(0,y1-24)+24,
                                         fill="#e11d48", outline="#e11d48")
            self.canvas.create_text(x1+17, max(0,y1-24)+12,
                                    text=str(item["serial"]),
                                    fill="white", font=("Segoe UI", 10, "bold"))

    def point(self, event):
        x = max(0, min(self.display_size[0], self.canvas.canvasx(event.x)))
        y = max(0, min(self.display_size[1], self.canvas.canvasy(event.y)))
        return x, y

    def mouse_start(self, event):
        if self.original is None or len(self.saved) >= 3:
            return
        x, y = self.point(event)
        self.clear_selection()
        self.start = self.end = (x, y)
        self.drawing = self.canvas.create_rectangle(x, y, x, y,
                                                     outline="#00e5a2", width=3)

    def mouse_drag(self, event):
        if self.drawing is not None and self.start is not None:
            self.end = self.point(event)
            self.canvas.coords(self.drawing, *self.start, *self.end)

    def mouse_finish(self, event):
        if self.start is not None:
            self.end = self.point(event)
            self.status.config(
                text="Green rectangle selected. Click Preview & Save Box."
            )

    def save_next(self):
        if self.original is None or self.session_dir is None or len(self.saved) >= 3:
            return
        if self.start is None or self.end is None:
            self.messagebox.showwarning("No selection", "Draw a green box over VALUE ONLY.")
            return
        try:
            rect = map_rect(self.start, self.end, self.display_size, self.original.size)
            crop = self.original.crop(rect)
            if min(crop.size) < 12:
                raise ValueError("Crop is too small to recognize reliably")
        except ValueError as exc:
            self.messagebox.showerror("Invalid selection", str(exc))
            return

        number = len(self.saved)+1
        role, description = FRONT_FIELDS[number-1]
        dlg = self.tk.Toplevel(self.root)
        dlg.transient(self.root)
        dlg.grab_set()
        dlg.title(f"Verify Box #{number}: {role.upper()} VALUE")
        self.tk.Label(
            dlg, text=f"Is this ONLY the {role.upper()} VALUE, with all letters/digits "
                      "and NO printed field-label words?",
            wraplength=760, font=("Segoe UI", 11, "bold"),
        ).pack(padx=16, pady=10)
        factor = min(5.0, 800/crop.width, 260/crop.height)
        shown = ImageTk.PhotoImage(crop.resize(
            (max(1,round(crop.width*factor)), max(1,round(crop.height*factor))),
            Image.Resampling.LANCZOS,
        ))
        pic = self.tk.Label(dlg, image=shown)
        pic.image = shown
        pic.pack(padx=16, pady=8)
        approved = {"yes": False}
        def yes():
            approved["yes"] = True
            dlg.destroy()
        self.tk.Button(dlg, text="YES — Save this VALUE-ONLY crop", width=36,
                       command=yes).pack(pady=4)
        self.tk.Button(dlg, text="NO — Reselect", width=36,
                       command=dlg.destroy).pack(pady=(0,12))
        dlg.protocol("WM_DELETE_WINDOW", dlg.destroy)
        self.root.wait_window(dlg)
        if not approved["yes"]:
            return

        filename = front_filename(number, role)
        try:
            crop.save(self.session_dir / filename)
            self.saved.append({"serial":number, "role":role, "rect":list(rect),
                               "filename":filename})
            create_numbered_overview(
                self.original, self.saved,
                self.session_dir / "overview_numbered.png",
            )
        except Exception as exc:
            (self.session_dir / filename).unlink(missing_ok=True)
            if self.saved and self.saved[-1]["serial"] == number:
                self.saved.pop()
            self.messagebox.showerror("Cannot save crop", str(exc))
            return
        self.clear_selection()
        self.update_step()
        self.render()
        self.status.config(
            text=f"Saved Box {number} locally. "
                 + ("Select next field." if number < 3
                    else "All 3 saved; click Finish & Run Offline OCR.")
        )

    def undo(self):
        if not self.saved or self.session_dir is None:
            return
        last = self.saved.pop()
        (self.session_dir / last["filename"]).unlink(missing_ok=True)
        if self.original is not None:
            create_numbered_overview(
                self.original, self.saved,
                self.session_dir / "overview_numbered.png",
            )
        self.update_step()
        self.render()
        self.status.config(text=f"Undid Box {last['serial']}; select again.")

    def finish(self):
        if len(self.saved) != 3 or self.session_dir is None:
            self.messagebox.showwarning(
                "Incomplete", f"Save all 3 value-only boxes first ({len(self.saved)}/3)."
            )
            return
        manifest = {
            "kind": "front_three_operator_selected_value_only",
            "box_count": 3,
            "roles": self.saved,
            "raw_image_size": list(self.original.size),
            "ocr_approved": False,
            "person_record_saved": False,
        }
        (self.session_dir / "boxes.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        if not self.messagebox.askyesno(
            "Run local OCR", "You approved all 3 VALUE-ONLY crops. "
                             "Run offline OCR now? No identity will be saved."
        ):
            return
        self.completed = True
        self.root.destroy()


def main() -> int:
    import tkinter as tk
    p = argparse.ArgumentParser(
        description="Offline front CNIC precision crop workflow, preview/approve and OCR"
    )
    p.add_argument("--image", type=Path,
                   help="LOCAL private front image (or choose via GUI)")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--metadata", type=Path, default=DEFAULT_YAML)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--show-text", action="store_true",
                   help="Print local name/father OCR; mask digits in all raw outputs")
    opts = p.parse_args()
    if not 1 <= opts.threads <= 32:
        p.error("--threads must be 1..32")
    if opts.image is not None and not opts.image.is_file():
        p.error("Local original front image not found")
    root = tk.Tk()
    app = FrontPrecisionGUI(root, opts.image)
    root.mainloop()
    if not app.completed:
        print("CANCELLED or incomplete: no OCR or identity saved.")
        return 0
    try:
        print("PRIVATE NEW SESSION:", app.session_dir)
        return run_offline_ocr(
            app.session_dir, opts.threads, opts.model,
            opts.metadata, opts.show_text,
        )
    except Exception as exc:
        print(f"OFFLINE FRONT PRECISION OCR ERROR: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Windows OFFLINE back-side number-crop reviewer.

Human selects a tiny number ROI for current and permanent addresses from the
original back-side CNIC picture. Only those crops are saved under ignored
outputs/back_digit_crops; no recognition, upload, logging or auto-approval.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from front_crop_gui import map_rect

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs" / "back_digit_crops"
FIELDS = (
    ("current", "CURRENT ADDRESS - select ONLY its Chak digits"),
    ("permanent", "PERMANENT ADDRESS - select ONLY its Chak digits"),
)


def main() -> int:
    p = argparse.ArgumentParser(
        description="Local GUI for cropping ONLY current/permanent Chak number digits"
    )
    p.add_argument("--image", type=Path, help="PRIVATE local CNIC BACK image")
    args = p.parse_args()
    if args.image is not None and not args.image.is_file():
        p.error(f"Local image not found: {args.image}")
    try:
        from PIL import Image, ImageOps, ImageTk
        import tkinter as tk
        from tkinter import filedialog, messagebox
    except ImportError as exc:
        p.error(f"Windows tkinter + Pillow required: {exc}")

    class DigitCropApp:
        def __init__(self, root: tk.Tk, supplied: Path | None):
            self.root = root
            root.title("OFFLINE CNIC BACK | Current & Permanent Chak Numbers")
            root.geometry("1200x840")
            root.minsize(740, 510)
            self.photo = None
            self.preview = None
            self.tk_image = None
            self.original = None
            self.display_size = None
            self.crop_index = 0
            self.start = None
            self.end = None
            self.rect_id = None

            header = tk.Frame(root, padx=12, pady=10)
            header.pack(fill="x")
            tk.Label(
                header, text="OFFLINE BACK-SIDE CHAK NUMBER OCR",
                font=("Segoe UI", 16, "bold"),
            ).pack(anchor="w")
            tk.Label(
                header, text="Drag around ONLY the printed 1-6 digits; "
                "exclude Urdu labels, words, and any CNIC number on the right. "
                "Nothing is uploaded.",
                font=("Segoe UI", 10),
            ).pack(anchor="w")
            self.step = tk.Label(header, font=("Segoe UI", 12, "bold"))
            self.step.pack(anchor="w", pady=(8, 0))
            self.canvas = tk.Canvas(
                root, bg="#1e2430", cursor="crosshair", highlightthickness=0
            )
            self.canvas.pack(fill="both", expand=True, padx=12, pady=6)
            self.canvas.bind("<Button-1>", self.press)
            self.canvas.bind("<B1-Motion>", self.move)
            self.canvas.bind("<ButtonRelease-1>", self.release)

            controls = tk.Frame(root, padx=12, pady=10)
            controls.pack(fill="x")
            tk.Button(
                controls, text="Open BACK image", width=20,
                command=self.choose_image,
            ).pack(side="left", padx=4)
            tk.Button(
                controls, text="Clear rectangle", width=18,
                command=self.clear_rectangle,
            ).pack(side="left", padx=4)
            tk.Button(
                controls, text="Preview, Confirm & Next", width=26,
                command=self.preview_and_save,
            ).pack(side="left", padx=4)
            tk.Button(
                controls, text="Start over", width=13, command=self.restart,
            ).pack(side="left", padx=4)
            self.status = tk.Label(
                root, text="Ready: select PRIVATE local CNIC back image",
                anchor="w", padx=14, pady=8,
            )
            self.status.pack(fill="x")
            self.show_step()
            if supplied is not None:
                self.open_file(supplied)
            else:
                root.after(100, self.choose_image)

        def show_step(self):
            if self.crop_index < len(FIELDS):
                self.step.config(
                    text=f"STEP {self.crop_index+1}/2: {FIELDS[self.crop_index][1]}"
                )
            else:
                self.step.config(text="Both crops saved locally. Close this window.")

        def choose_image(self):
            file = filedialog.askopenfilename(
                title="Select a PRIVATE CNIC BACK image (no upload)",
                filetypes=[("Images", "*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff")],
            )
            if file:
                self.open_file(Path(file))

        def open_file(self, file: Path):
            try:
                with Image.open(file) as im:
                    self.original = ImageOps.exif_transpose(im).convert("RGB")
                self.restart()
                self.root.after(50, self.draw_image)
                self.status.config(
                    text="Image loaded locally. Select ONLY the numeric glyphs."
                )
            except Exception as exc:
                messagebox.showerror("Cannot open local image", str(exc))

        def draw_image(self):
            if self.original is None:
                return
            self.canvas.update_idletasks()
            cw = max(100, self.canvas.winfo_width()-12)
            ch = max(100, self.canvas.winfo_height()-12)
            w, h = self.original.size
            scale = min(cw/w, ch/h)
            display_w = max(1, round(w*scale))
            display_h = max(1, round(h*scale))
            self.display_size = (display_w, display_h)
            self.preview = self.original.resize(
                self.display_size, Image.Resampling.LANCZOS
            )
            self.tk_image = ImageTk.PhotoImage(self.preview)
            self.canvas.delete("all")
            self.canvas.create_image(0, 0, anchor="nw", image=self.tk_image)
            self.clear_rectangle()

        def clear_rectangle(self):
            self.start = None
            self.end = None
            if self.rect_id is not None:
                self.canvas.delete(self.rect_id)
                self.rect_id = None

        def press(self, event):
            if self.original is None or self.crop_index >= len(FIELDS):
                return
            self.clear_rectangle()
            self.start = (event.x, event.y)
            self.end = self.start
            self.rect_id = self.canvas.create_rectangle(
                event.x, event.y, event.x, event.y,
                outline="#22dda8", width=3,
            )

        def move(self, event):
            if self.start is None or self.rect_id is None:
                return
            self.end = (event.x, event.y)
            self.canvas.coords(self.rect_id, *self.start, *self.end)

        def release(self, event):
            if self.start is not None:
                self.end = (event.x, event.y)
                self.status.config(
                    text="Inspect rectangle. Use Preview, Confirm & Next."
                )

        def restart(self):
            self.crop_index = 0
            self.show_step()
            self.clear_rectangle()

        def preview_and_save(self):
            if (self.original is None or self.start is None or
                    self.end is None or self.display_size is None):
                messagebox.showwarning(
                    "Select digits", "First drag a rectangle over ONLY the Chak digits."
                )
                return
            if self.crop_index >= len(FIELDS):
                return
            try:
                box = map_rect(
                    self.start, self.end,
                    self.display_size, self.original.size,
                )
                crop = self.original.crop(box)
                if min(crop.size) < 8:
                    raise ValueError("Digit crop too small")
            except Exception as exc:
                messagebox.showerror("Invalid crop", str(exc))
                return

            # Display an enlarged original-pixel view BEFORE any local save.
            dialog = tk.Toplevel(self.root)
            dialog.title("Confirm numeric crop - no OCR or automatic approval")
            dialog.transient(self.root)
            dialog.grab_set()
            tk.Label(
                dialog, text="Does this crop show ALL and ONLY the chosen "
                "address Chak digits?",
                font=("Segoe UI", 11, "bold"), wraplength=570,
            ).pack(padx=16, pady=10)
            factor = min(6, max(2, int(620 / max(1, crop.width))))
            enlarged = crop.resize(
                (crop.width*factor, crop.height*factor),
                Image.Resampling.NEAREST,
            )
            tk_enlarged = ImageTk.PhotoImage(enlarged)
            preview_label = tk.Label(dialog, image=tk_enlarged)
            preview_label.image = tk_enlarged
            preview_label.pack(padx=16, pady=8)
            state = {"confirmed": False}

            def approve():
                state["confirmed"] = True
                dialog.destroy()

            tk.Button(
                dialog, text="YES - Save this local crop",
                command=approve, width=30,
            ).pack(pady=4)
            tk.Button(
                dialog, text="NO - Select again", command=dialog.destroy,
                width=30,
            ).pack(pady=(0, 12))
            dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
            self.root.wait_window(dialog)
            if not state["confirmed"]:
                return
            field = FIELDS[self.crop_index][0]
            try:
                OUTPUT.mkdir(parents=True, exist_ok=True)
                destination = OUTPUT / f"{field}.png"
                crop.save(destination)
            except Exception as exc:
                messagebox.showerror("Local crop save failed", str(exc))
                return
            self.crop_index += 1
            self.clear_rectangle()
            self.show_step()
            self.status.config(
                text=f"Local crop saved: {destination}. "
                "No OCR result auto-approved."
            )
            if self.crop_index == len(FIELDS):
                messagebox.showinfo(
                    "Two number crops ready",
                    "Both numeric regions saved ONLY under "
                    "outputs/back_digit_crops/.\n"
                    "Run English ONNX on each crop, then compare with original "
                    "source image. Neither crop is an identity verification.",
                )

    root = tk.Tk()
    DigitCropApp(root, args.image)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

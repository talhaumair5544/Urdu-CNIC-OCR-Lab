#!/usr/bin/env python3
"""Private Windows GUI: manually select 3 front-side CNIC OCR field crops.

Runs with Tkinter + Pillow only. Does NOT upload, transmit, OCR, log or print
personal identifiers. Crops saved under git-ignored outputs/front_crops/.
Operator must ensure each region contains exactly the intended label's VALUE.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs" / "front_crops"
FIELDS = (
    ("name", "NAME (English text value, exclude field label)"),
    ("father", "FATHER NAME (English text value, exclude field label)"),
    ("cnic", "CNIC NUMBER (13 digits, include only the number)"),
)


def map_rect(start: tuple[int, int], end: tuple[int, int],
             displayed_size: tuple[int, int],
             original_size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Map a dragged display rectangle to the original picture pixel grid."""
    dw, dh = displayed_size
    iw, ih = original_size
    if min(dw, dh, iw, ih) <= 0:
        raise ValueError("Image dimensions must be positive")
    x0, x1 = sorted((start[0], end[0]))
    y0, y1 = sorted((start[1], end[1]))
    x0, x1 = max(0, x0), min(dw, x1)
    y0, y1 = max(0, y0), min(dh, y1)
    if x1-x0 < 7 or y1-y0 < 5:
        raise ValueError("Drag a larger, clear text field rectangle")
    left = max(0, min(iw, round(x0 * iw / dw)))
    top = max(0, min(ih, round(y0 * ih / dh)))
    right = max(0, min(iw, round(x1 * iw / dw)))
    bottom = max(0, min(ih, round(y1 * ih / dh)))
    if right <= left or bottom <= top:
        raise ValueError("Selected region outside original image")
    return left, top, right, bottom


def run_gui() -> None:
    import tkinter as tk
    from tkinter import filedialog, messagebox
    from PIL import Image, ImageOps, ImageTk

    class CropSelector:
        def __init__(self, root):
            self.root = root
            self.root.title("OFFLINE CNIC FRONT | Name / Father / Number")
            self.root.geometry("1180x810")
            self.root.minsize(680, 500)
            self.original = None
            self.preview = None
            self.tk_img = None
            self.displayed_size = None
            self.index = 0
            self.start = None
            self.end = None
            self.drag_box = None
            header = tk.Frame(root, padx=12, pady=10)
            header.pack(fill="x")
            tk.Label(header, text="PRIVATE OFFLINE CNIC FRONT CROPS",
                     font=("Segoe UI", 15, "bold")).pack(anchor="w")
            tk.Label(header, text="Select ONLY the TEXT VALUE, not the printed label. "
                     "No image or personal information leaves this PC.",
                     font=("Segoe UI", 10)).pack(anchor="w")
            self.current = tk.Label(header, text="", font=("Segoe UI", 12, "bold"))
            self.current.pack(anchor="w", pady=(8, 0))
            self.canvas = tk.Canvas(root, cursor="crosshair", bg="#1e2430",
                                    highlightthickness=0)
            self.canvas.pack(fill="both", expand=True, padx=12, pady=8)
            self.canvas.bind("<ButtonPress-1>", self.on_press)
            self.canvas.bind("<B1-Motion>", self.on_drag)
            self.canvas.bind("<ButtonRelease-1>", self.on_release)
            commands = tk.Frame(root, padx=12, pady=10)
            commands.pack(fill="x")
            tk.Button(commands, text="Open Front Image", width=19,
                      command=self.open_image).pack(side="left", padx=5)
            tk.Button(commands, text="Clear Selection", width=17,
                      command=self.clear_selection).pack(side="left", padx=5)
            tk.Button(commands, text="Save Crop & Next", width=21,
                      command=self.save_next).pack(side="left", padx=5)
            tk.Button(commands, text="Start Over", width=14,
                      command=self.reset).pack(side="left", padx=5)
            self.status = tk.Label(root, text="Open a LOCAL front-side image to begin",
                                   anchor="w", padx=14, pady=8)
            self.status.pack(fill="x")
            self.update_label()
            self.root.after(100, self.open_image)

        def update_label(self):
            if self.index < len(FIELDS):
                self.current.config(text=f"STEP {self.index+1} OF 3: {FIELDS[self.index][1]}")
            else:
                self.current.config(text="THREE CROPS COMPLETE. You can close this window.")

        def open_image(self):
            file = filedialog.askopenfilename(
                title="Choose PRIVATE front CNIC image (never uploaded)",
                filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff")],
            )
            if not file:
                return
            try:
                with Image.open(file) as im:
                    self.original = ImageOps.exif_transpose(im).convert("RGB")
                self.reset()
                self.root.after(50, self.draw_preview)
                self.status.config(text="Image loaded ONLY into PC memory. "
                                   "Drag the bounding box around the indicated field.")
            except Exception as exc:
                messagebox.showerror("Cannot open image", str(exc))

        def draw_preview(self):
            if self.original is None:
                return
            self.canvas.update_idletasks()
            canvas_width = max(250, self.canvas.winfo_width()-10)
            canvas_height = max(200, self.canvas.winfo_height()-10)
            source_w, source_h = self.original.size
            factor = min(canvas_width/source_w, canvas_height/source_h)
            tw = max(1, round(source_w*factor))
            th = max(1, round(source_h*factor))
            self.preview = self.original.resize((tw, th), Image.Resampling.LANCZOS)
            self.displayed_size = (tw, th)
            self.tk_img = ImageTk.PhotoImage(self.preview)
            self.canvas.delete("all")
            self.canvas.configure(scrollregion=(0, 0, tw, th))
            self.canvas.create_image(0, 0, anchor="nw", image=self.tk_img)
            self.clear_selection()

        def clear_selection(self):
            self.start = self.end = None
            if self.drag_box is not None:
                self.canvas.delete(self.drag_box)
                self.drag_box = None

        def on_press(self, evt):
            if self.original is None or self.index >= 3:
                return
            self.clear_selection()
            self.start = (evt.x, evt.y)
            self.end = self.start
            self.drag_box = self.canvas.create_rectangle(
                evt.x, evt.y, evt.x, evt.y, outline="#00ce97", width=3
            )

        def on_drag(self, evt):
            if self.start is None or self.drag_box is None:
                return
            self.end = (evt.x, evt.y)
            self.canvas.coords(self.drag_box, *self.start, *self.end)

        def on_release(self, evt):
            if self.start is None:
                return
            self.end = (evt.x, evt.y)
            self.status.config(text="Crop rectangle selected. Click Save Crop & Next "
                               "only if it encloses the correct text.")

        def reset(self):
            self.index = 0
            self.update_label()
            self.clear_selection()

        def save_next(self):
            if self.original is None or self.start is None or self.end is None:
                messagebox.showwarning("Select text", "Drag a rectangle around the field first.")
                return
            if self.index >= len(FIELDS):
                return
            try:
                rectangle = map_rect(
                    self.start, self.end, self.displayed_size, self.original.size
                )
                name = FIELDS[self.index][0]
                OUTPUT.mkdir(parents=True, exist_ok=True)
                path = OUTPUT / f"{name}.png"
                self.original.crop(rectangle).save(path)
                self.index += 1
                self.clear_selection()
                self.update_label()
                self.status.config(text=f"Saved LOCAL crop: {path}")
                if self.index == len(FIELDS):
                    messagebox.showinfo(
                        "Three local crops ready",
                        "Saved Name, Father and CNIC number in outputs/front_crops/.\n"
                        "Close this GUI and run the offline OCR commands from Windows CMD.\n"
                        "No image or OCR data was uploaded."
                    )
            except Exception as exc:
                messagebox.showerror("Crop failed", str(exc))

    app = tk.Tk()
    CropSelector(app)
    app.mainloop()


if __name__ == "__main__":
    run_gui()

#!/usr/bin/env python3
"""Offline six-box address crop GUI for Windows PC.

Exactly THREE Current Address crops then THREE Permanent Address crops.
One operator-reviewed crop is saved at a time with a numbered overlay.
All images, the numbered overview and box coordinates stay in a PRIVATE,
git-ignored, unique output session. NO OCR, network calls or auto-corrections.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox

ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "outputs" / "multi_box_crops"
# The card image path is supplied ONLY on the user's PC via --image.
# Never commit a person's local Windows username or private image filename.
DEFAULT_IMAGE = None

# Fixed six-step order, so numbered screenshot can be interpreted reliably.
STEPS = tuple(
    (area, number)
    for area in ("current", "permanent")
    for number in (1, 2, 3)
)


def step_filename(area: str, number: int) -> str:
    if area not in ("current", "permanent") or number not in (1, 2, 3):
        raise ValueError("Expected current/permanent, field index 1..3")
    serial = (number if area == "current" else number + 3)
    return f"{serial:02d}_{area}_{number}.png"


def image_crop_rectangle(
    start: tuple[float, float],
    end: tuple[float, float],
    image_origin: tuple[int, int],
    displayed_size: tuple[int, int],
    original_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Convert drag on a CENTERED, scaled canvas picture to original pixels.

    Clamp outside-image drags. Reject tiny selections rather than saving a
    misleading crop, especially near the photo/QR and CNIC number.
    """
    offset_x, offset_y = image_origin
    shown_w, shown_h = displayed_size
    raw_w, raw_h = original_size
    if min(shown_w, shown_h, raw_w, raw_h) <= 0:
        raise ValueError("Image dimensions must be positive")
    x1, x2 = sorted((start[0] - offset_x, end[0] - offset_x))
    y1, y2 = sorted((start[1] - offset_y, end[1] - offset_y))
    x1, x2 = max(0, min(shown_w, x1)), max(0, min(shown_w, x2))
    y1, y2 = max(0, min(shown_h, y1)), max(0, min(shown_h, y2))
    left, right = round(x1 * raw_w / shown_w), round(x2 * raw_w / shown_w)
    top, bottom = round(y1 * raw_h / shown_h), round(y2 * raw_h / shown_h)
    if right - left < 12 or bottom - top < 10:
        raise ValueError("Select a complete, larger text region; box is too small")
    return left, top, right, bottom


def image_to_canvas_rectangle(
    box: tuple[int, int, int, int],
    origin: tuple[int, int],
    shown_size: tuple[int, int],
    raw_size: tuple[int, int],
) -> tuple[float, float, float, float]:
    ox, oy = origin
    sw, sh = shown_size
    rw, rh = raw_size
    x1, y1, x2, y2 = box
    return (
        ox + x1 * sw / rw, oy + y1 * sh / rh,
        ox + x2 * sw / rw, oy + y2 * sh / rh,
    )


def create_numbered_overview(
    original: Image.Image, boxes: list[dict], destination: Path
) -> None:
    """Render only locally; numeric tags match filenames and step ordering."""
    output = original.copy()
    painter = ImageDraw.Draw(output)
    line_size = max(3, output.width // 350)
    font_size = max(17, output.width // 55)
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()
    for item in boxes:
        x1, y1, x2, y2 = item["rect"]
        painter.rectangle((x1, y1, x2, y2), outline="#e11d48", width=line_size)
        number = str(item["serial"])
        # Keep tag INSIDE the image, near the upper-left corner of each box.
        label_box = painter.textbbox((0, 0), number, font=font)
        label_w = max(font_size + 8, label_box[2] - label_box[0] + 16)
        label_h = max(font_size + 8, label_box[3] - label_box[1] + 16)
        tx = max(0, x1)
        ty = max(0, y1 - label_h)
        painter.rectangle(
            (tx, ty, min(output.width, tx + label_w), ty + label_h),
            fill="#e11d48",
        )
        painter.text(
            (tx + 8, ty + max(0, (label_h - font_size) // 3)),
            number, font=font, fill="white",
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.save(destination, format="PNG")


class SixBoxCropApp:
    def __init__(self, root: tk.Tk, image_path: Path | None):
        self.root = root
        root.title("OFFLINE CNIC | 3 Current + 3 Permanent Address Boxes")
        root.geometry("1320x870")
        root.minsize(800, 550)

        self.original: Image.Image | None = None
        self.image_path: Path | None = None
        self.session_folder: Path | None = None
        self.image_tk = None
        self.shown_size = (0, 0)
        self.image_origin = (0, 0)
        self.saved: list[dict] = []
        self.start = None
        self.end = None
        self.drag_rectangle = None
        self.resize_job = None

        heading = tk.Frame(root, padx=14, pady=9)
        heading.pack(fill="x")
        tk.Label(
            heading, text="PRIVATE CNIC BACK | SIX NUMBERED ADDRESS BOXES",
            font=("Segoe UI", 16, "bold"),
        ).pack(anchor="w")
        tk.Label(
            heading, text="Current address: 3 boxes  |  Permanent address: 3 boxes"
            "  |  Drag > Preview > Save > Next. All processing stays on this PC.",
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(3, 0))
        self.step_label = tk.Label(
            heading, font=("Segoe UI", 12, "bold"), anchor="w",
        )
        self.step_label.pack(fill="x", pady=(7, 0))
        self.count_label = tk.Label(
            heading, text="Saved: 0 / 6", font=("Segoe UI", 10, "bold"),
        )
        self.count_label.pack(anchor="w")

        self.canvas = tk.Canvas(
            root, bg="#1e2430", highlightthickness=0, cursor="crosshair",
        )
        self.canvas.pack(fill="both", expand=True, padx=12, pady=7)
        self.canvas.bind("<ButtonPress-1>", self.start_drag)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.stop_drag)
        self.canvas.bind("<Configure>", self.on_resize)

        controls = tk.Frame(root, padx=12, pady=8)
        controls.pack(fill="x")
        buttons = (
            ("Open Image", self.choose_image),
            ("Clear Selection", self.clear_selection),
            ("Preview & Save Box", self.preview_and_save),
            ("Undo Last Box", self.undo),
            ("Finish & Overview", self.finish),
            ("New Session", self.new_session),
        )
        for label, action in buttons:
            tk.Button(controls, text=label, command=action, padx=10,
                      pady=5).pack(side="left", padx=4)

        self.status = tk.Label(
            root, text="Open local back-side CNIC image to begin.",
            anchor="w", padx=14, pady=8,
        )
        self.status.pack(fill="x")
        root.bind("<Escape>", lambda _event: self.clear_selection())
        root.bind("<Control-z>", lambda _event: self.undo())
        self.update_step()
        if image_path is not None:
            root.after(80, lambda: self.open_image(image_path))
        else:
            root.after(80, self.choose_image)

    def update_step(self):
        n = len(self.saved)
        self.count_label.config(text=f"Saved: {n} / 6")
        if n == len(STEPS):
            self.step_label.config(
                text="ALL SIX SAVED  |  Finish & Overview to open numbered screenshot",
                fg="#00875a",
            )
            return
        area, part = STEPS[n]
        name = "CURRENT / موجودہ پتہ" if area == "current" else "PERMANENT / مستقل پتہ"
        self.step_label.config(
            text=f"BOX #{n+1} OF 6 — {name} — Line/Part {part} of 3",
            fg="#172554",
        )

    def create_session(self):
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder = OUTPUT_ROOT / f"session_{stamp}_{uuid4().hex[:6]}"
        folder.mkdir(parents=True, exist_ok=False)
        self.session_folder = folder
        self.saved.clear()
        self.clear_selection()
        self.update_step()

    def choose_image(self):
        if self.saved and not messagebox.askyesno(
            "New image?", "Saved crops will stay in the previous session. "
            "Start a separate session for the newly opened image?",
        ):
            return
        file = filedialog.askopenfilename(
            title="Choose PRIVATE back-side CNIC image (local only)",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff")],
        )
        if file:
            self.open_image(Path(file))

    def open_image(self, path: Path):
        try:
            with Image.open(path) as pic:
                image = ImageOps.exif_transpose(pic).convert("RGB")
            if min(image.size) < 80:
                raise ValueError("Source image too small")
        except Exception as exc:
            messagebox.showerror("Cannot load image", str(exc))
            return
        self.original = image
        self.image_path = path
        self.create_session()
        self.render()
        self.status.config(
            text="Picture opened locally. Select the first CURRENT ADDRESS "
            "line/part with the mouse.",
        )

    def new_session(self):
        if self.original is None:
            self.choose_image()
            return
        if not messagebox.askyesno(
            "New session", "Start again at Box #1? Old local crops will be "
            "kept in their original session folder.",
        ):
            return
        self.create_session()
        self.render()

    def on_resize(self, _event):
        if self.original is None:
            return
        # Drop an unfinished drag if the window changes size; saved boxes persist.
        self.clear_selection()
        if self.resize_job is not None:
            self.root.after_cancel(self.resize_job)
        self.resize_job = self.root.after(90, self.render)

    def render(self):
        if self.original is None:
            return
        self.resize_job = None
        width = max(200, self.canvas.winfo_width() - 16)
        height = max(200, self.canvas.winfo_height() - 16)
        iw, ih = self.original.size
        scale = min(width / iw, height / ih)
        sw, sh = max(1, round(iw * scale)), max(1, round(ih * scale))
        self.shown_size = (sw, sh)
        self.image_origin = (
            max(0, (self.canvas.winfo_width() - sw) // 2),
            max(0, (self.canvas.winfo_height() - sh) // 2),
        )
        scaled = self.original.resize((sw, sh), Image.Resampling.LANCZOS)
        self.image_tk = ImageTk.PhotoImage(scaled)
        self.canvas.delete("all")
        self.canvas.create_image(
            *self.image_origin, image=self.image_tk, anchor="nw",
        )
        for item in self.saved:
            box = image_to_canvas_rectangle(
                item["rect"], self.image_origin, self.shown_size,
                self.original.size,
            )
            x1, y1, x2, y2 = box
            self.canvas.create_rectangle(
                *box, outline="#ef4444", width=3,
            )
            tag_h = 25
            tag_w = 34
            top = max(self.image_origin[1], y1 - tag_h)
            self.canvas.create_rectangle(
                x1, top, x1 + tag_w, top + tag_h,
                fill="#e11d48", outline="#e11d48",
            )
            self.canvas.create_text(
                x1 + tag_w / 2, top + tag_h / 2,
                text=str(item["serial"]), fill="white",
                font=("Segoe UI", 11, "bold"),
            )

    def clear_selection(self):
        self.start = self.end = None
        if self.drag_rectangle is not None:
            self.canvas.delete(self.drag_rectangle)
            self.drag_rectangle = None

    def clamp_canvas(self, x: int, y: int) -> tuple[int, int]:
        ox, oy = self.image_origin
        sw, sh = self.shown_size
        return max(ox, min(ox + sw, x)), max(oy, min(oy + sh, y))

    def start_drag(self, event):
        if self.original is None or len(self.saved) == 6:
            return
        self.clear_selection()
        ox, oy = self.image_origin
        sw, sh = self.shown_size
        if not (ox <= event.x <= ox + sw and oy <= event.y <= oy + sh):
            return
        self.start = self.clamp_canvas(event.x, event.y)
        self.end = self.start
        self.drag_rectangle = self.canvas.create_rectangle(
            *self.start, *self.end, outline="#00e6ad", width=3,
        )

    def drag(self, event):
        if self.start is None or self.drag_rectangle is None:
            return
        self.end = self.clamp_canvas(event.x, event.y)
        self.canvas.coords(self.drag_rectangle, *self.start, *self.end)

    def stop_drag(self, event):
        if self.start is None:
            return
        self.end = self.clamp_canvas(event.x, event.y)
        self.status.config(
            text=f"Box #{len(self.saved)+1}: check green selection, "
            "then click Preview & Save Box.",
        )

    def selected_box(self) -> tuple[int, int, int, int]:
        if self.original is None or self.start is None or self.end is None:
            raise ValueError("First drag a green rectangle on the image")
        return image_crop_rectangle(
            self.start, self.end, self.image_origin,
            self.shown_size, self.original.size,
        )

    def preview_and_save(self):
        if self.original is None or len(self.saved) >= 6:
            return
        try:
            rect = self.selected_box()
            crop = self.original.crop(rect)
        except ValueError as exc:
            messagebox.showwarning("Invalid box", str(exc))
            return
        number = len(self.saved) + 1
        area, part = STEPS[number - 1]

        preview = tk.Toplevel(self.root)
        preview.title(f"VERIFY BOX #{number} before saving")
        preview.transient(self.root)
        preview.grab_set()
        tk.Label(
            preview,
            text=f"BOX #{number}: {area.upper()} ADDRESS part {part}/3. "
            "Does the enlarged crop include the ENTIRE intended line/part?",
            font=("Segoe UI", 11, "bold"), wraplength=800,
        ).pack(padx=18, pady=(14, 8))
        max_w, max_h = 860, 350
        scale = min(4.0, max_w / crop.width, max_h / crop.height)
        sw, sh = max(1, round(crop.width * scale)), max(1, round(crop.height * scale))
        img = ImageTk.PhotoImage(
            crop.resize((sw, sh), Image.Resampling.LANCZOS)
        )
        label = tk.Label(preview, image=img)
        label.image = img
        label.pack(padx=15, pady=6)
        accepted = {"value": False}

        def confirm():
            accepted["value"] = True
            preview.destroy()

        tk.Button(
            preview, text=f"YES — Save Box #{number}",
            command=confirm, width=32,
        ).pack(pady=(6, 4))
        tk.Button(
            preview, text="NO — Select Again",
            command=preview.destroy, width=32,
        ).pack(pady=(0, 14))
        preview.protocol("WM_DELETE_WINDOW", preview.destroy)
        self.root.wait_window(preview)
        if not accepted["value"]:
            return
        if self.session_folder is None:
            messagebox.showerror("No session", "Open a local image first")
            return
        path = self.session_folder / step_filename(area, part)
        try:
            # Files are unique to the active session; do not overwrite prior sessions.
            crop.save(path)
            self.saved.append({
                "serial": number, "address_type": area, "part": part,
                "rect": rect, "crop_filename": path.name,
            })
            self.write_overview()
        except Exception as exc:
            # Leave operator in the same step if crop/overview creation fails.
            if self.saved and self.saved[-1]["serial"] == number:
                self.saved.pop()
            path.unlink(missing_ok=True)
            messagebox.showerror("Unable to save", str(exc))
            return
        self.clear_selection()
        self.update_step()
        self.render()
        self.status.config(
            text=f"Saved BOX #{number} locally. "
            + ("Select next region." if number < 6 else
               "All six done; click Finish & Overview."),
        )

    def write_overview(self):
        if self.original is None or self.session_folder is None:
            return
        create_numbered_overview(
            self.original, self.saved,
            self.session_folder / "overview_numbered.png",
        )
        metadata = {
            "workflow": "three_current_then_three_permanent_manual_crops",
            "box_count": len(self.saved),
            "required_box_count": 6,
            "original_image_width_height": list(self.original.size),
            "crop_boxes": self.saved,
            "no_ocr_or_digit_auto_correction": True,
        }
        (self.session_folder / "boxes.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def undo(self):
        if not self.saved or self.session_folder is None:
            return
        last = self.saved.pop()
        path = self.session_folder / last["crop_filename"]
        path.unlink(missing_ok=True)
        self.clear_selection()
        self.write_overview()
        self.update_step()
        self.render()
        self.status.config(
            text=f"Box #{last['serial']} undone. "
            "That same box may be reselected and saved.",
        )

    def finish(self):
        if self.session_folder is None or self.original is None:
            messagebox.showwarning("No photo", "Open a CNIC back-side image first")
            return
        if len(self.saved) != 6:
            messagebox.showwarning(
                "Six boxes required",
                f"Only {len(self.saved)} of 6 saved. "
                "Please save all 3 current and 3 permanent boxes first.",
            )
            return
        self.write_overview()
        overview = self.session_folder / "overview_numbered.png"
        messagebox.showinfo(
            "All six boxes saved",
            "Exactly 3 CURRENT and 3 PERMANENT boxes saved locally.\n\n"
            f"Folder:\n{self.session_folder}\n\n"
            "File: overview_numbered.png\n"
            "Send a REDACTED screenshot of the six numbered regions, "
            "not the original unmasked CNIC card.",
        )
        self.status.config(
            text=f"COMPLETE: numbered overview saved: {overview}",
        )
        try:
            import os
            os.startfile(str(overview))
        except (AttributeError, OSError):
            pass


def main() -> int:
    p = argparse.ArgumentParser(
        description="Windows 6-box CNIC back-side GUI: current 3, permanent 3"
    )
    p.add_argument(
        "--image", type=Path, default=None,
        help="Local CNIC back-side image. Defaults to prior user's back-image path if found.",
    )
    args = p.parse_args()
    candidate = args.image if args.image is not None else DEFAULT_IMAGE
    if args.image is not None and not candidate.is_file():
        p.error(f"Image missing on this PC: {candidate}")
    start_file = candidate if candidate is not None and candidate.is_file() else None
    root = tk.Tk()
    SixBoxCropApp(root, start_file)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

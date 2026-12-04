#!/usr/bin/env python3
"""
tape_detector_ui.py
====================

Desktop GUI that runs the trained YOLO26n-seg "tape" model over images you pick
from the native file explorer.

It answers a single question per image:

    "Does this image contain ANY pixel that belongs to a tape?"

Workflow
--------
  1. Click **Select Images**  -> the native Windows file-explorer dialog opens.
     Pick one or more images (hold Ctrl / Shift to multi-select).
  2. Click **Run Detection**  -> every selected image is passed through the
     model on the GPU (falls back to CPU if no GPU is present).
  3. The table shows, per image: the verdict (TAPE / none), the best confidence,
     and the number of tape pixels (the mask area). Selecting a row shows the
     image with the predicted mask drawn over it on the right.

Run it
------
    python tape_detector_ui.py

Dependencies: ultralytics, torch, pillow, numpy (all already installed for the
training step). The window itself uses tkinter, which ships with Python.
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageTk
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent                      # WallM repo root
# The v2 model (trained on the new tape colour) - see NN Training/runs_v2/.
DEFAULT_MODEL = BASE_DIR / "NN Training" / "runs_v2" / "train" / "weights" / "best.pt"

CONF_THRESH = 0.25     # ignore detections below this confidence
PREVIEW_SIZE = 640     # preview images are scaled so their long side is ~this

IMAGE_TYPES = [
    ("Image files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"),
    ("All files", "*.*"),
]


# ---------------------------------------------------------------------------
# Core detection logic (kept separate so it is easy to test / reuse)
# ---------------------------------------------------------------------------
def polygon_to_mask(poly_xy, width: int, height: int) -> np.ndarray:
    """
    Rasterise a polygon contour (N x 2, in *pixel* coordinates) into a binary
    H x W uint8 mask. Used for both the predicted masks and the ground truth.
    """
    mask = Image.new("L", (width, height), 0)
    pts = [(float(x), float(y)) for x, y in np.asarray(poly_xy, dtype=float)]
    if len(pts) >= 3:
        ImageDraw.Draw(mask).polygon(pts, fill=255)
    return (np.asarray(mask) > 0).astype(np.uint8)


def detect_tape(model: YOLO, image_path: Path, conf_thresh: float = CONF_THRESH,
                tape_name: str = "tape") -> dict:
    """
    Run the model on a single image and report the tape result.

    Returns a dict with:
      has_tape       : bool   - True if at least one tape pixel is detected
      num_detections : int    - number of tape instances above the threshold
      best_conf      : float  - highest tape confidence (None if none found)
      tape_pixels    : int    - total number of tape mask pixels
      tape_fraction  : float  - tape_pixels / (image width * height)
      annotated      : PIL.Image - the image with masks/boxes drawn on it
    """
    device = 0 if torch.cuda.is_available() else "cpu"

    # verbose=False keeps the console clean; one image -> one Result.
    results = model.predict(source=str(image_path), conf=conf_thresh,
                            device=device, verbose=False)
    res = results[0]

    # Which class ids mean "tape"? (the dataset is single-class, but we look it
    # up by name rather than assuming id 0).
    tape_ids = {i for i, name in model.names.items()
                if str(name).lower() == tape_name.lower()} or {0}

    has_tape = False
    num_detections = 0
    best_conf: float | None = None
    tape_pixels = 0

    height, width = res.orig_shape
    combined = np.zeros((height, width), dtype=np.uint8)   # union of all tape masks
    if res.boxes is not None and len(res.boxes) > 0 and res.masks is not None:
        classes = res.boxes.cls.cpu().numpy().astype(int)
        confs = res.boxes.conf.cpu().numpy()
        # ``res.masks.xy`` are contours in ORIGINAL pixel coords (``res.masks.data``
        # lives at a different resolution), so we rasterise those instead.
        polys = res.masks.xy

        for i, cls in enumerate(classes):
            if cls not in tape_ids or float(confs[i]) < conf_thresh:
                continue
            num_detections += 1
            best_conf = float(confs[i]) if best_conf is None else max(best_conf, float(confs[i]))
            binmask = polygon_to_mask(polys[i], width, height)
            combined = np.maximum(combined, binmask)
            tape_pixels += int(binmask.sum())

    has_tape = tape_pixels > 0

    # Draw the predictions (boxes + masks + labels) over the image for display.
    try:
        annotated = Image.fromarray(res.plot()[:, :, ::-1])   # BGR -> RGB
    except Exception:
        annotated = Image.fromarray(res.orig_img[:, :, ::-1])

    return {
        "has_tape": has_tape,
        "num_detections": num_detections,
        "best_conf": best_conf,
        "tape_pixels": tape_pixels,
        "tape_fraction": tape_pixels / (width * height) if width * height else 0.0,
        "mask": combined,          # binary HxW numpy mask (1 = predicted tape pixel)
        "annotated": annotated,
    }


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
class TapeDetectorApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.model: YOLO | None = None
        self.model_path: Path | None = None

        self.images: list[Path] = []          # selected image paths, in order
        self.info: dict[Path, dict] = {}      # path -> detect_tape() result dict
        self._preview_tk = None               # keep a ref so the PhotoImage isn't GC'd

        self._build_ui()
        self._set_status("Loading model ...")
        # Load the trained model up-front (a couple of seconds).
        self.root.after(100, self._auto_load_model)

    # -- UI construction ----------------------------------------------------
    def _build_ui(self) -> None:
        self.root.title("Tape Detector - YOLO26n-seg")
        self.root.geometry("1080x640")
        self.root.minsize(860, 480)

        # --- top button bar -------------------------------------------------
        toolbar = ttk.Frame(self.root, padding=(8, 8))
        toolbar.pack(side="top", fill="x")

        ttk.Button(toolbar, text="Select Images", command=self.select_images).pack(side="left")
        ttk.Button(toolbar, text="Run Detection", command=self.run_detection).pack(side="left", padx=(8, 0))
        ttk.Button(toolbar, text="Load Model...", command=self.load_model_dialog).pack(side="left", padx=(8, 0))
        ttk.Button(toolbar, text="Clear", command=self.clear).pack(side="left", padx=(8, 0))

        # --- main area: table (left) + preview (right) ----------------------
        body = ttk.PanedWindow(self.root, orient="horizontal")
        body.pack(side="top", fill="both", expand=True, padx=8, pady=(0, 8))

        # Table of images + results.
        table_frame = ttk.Frame(body)
        body.add(table_frame, weight=3)

        columns = ("idx", "file", "result", "conf", "pixels")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", selectmode="browse")
        self.tree.heading("idx", text="#")
        self.tree.heading("file", text="File")
        self.tree.heading("result", text="Result")
        self.tree.heading("conf", text="Confidence")
        self.tree.heading("pixels", text="Tape pixels")
        self.tree.column("idx", width=40, anchor="center", stretch=False)
        self.tree.column("file", width=220, anchor="w")
        self.tree.column("result", width=80, anchor="center", stretch=False)
        self.tree.column("conf", width=90, anchor="center", stretch=False)
        self.tree.column("pixels", width=110, anchor="center", stretch=False)

        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        # Colours for the verdict.
        self.tree.tag_configure("tape", foreground="#0a7d1f", font=("Segoe UI", 9, "bold"))
        self.tree.tag_configure("none", foreground="#999999")

        self.tree.bind("<<TreeviewSelect>>", self._on_select_row)

        # Preview image.
        preview_frame = ttk.Frame(body)
        body.add(preview_frame, weight=2)
        self.preview_label = ttk.Label(preview_frame, text="No image selected",
                                       anchor="center", relief="sunken")
        self.preview_label.pack(fill="both", expand=True)

        # --- status bar -----------------------------------------------------
        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(self.root, textvariable=self.status_var, anchor="w",
                  padding=(8, 4)).pack(side="bottom", fill="x")

    # -- model loading ------------------------------------------------------
    def _auto_load_model(self) -> None:
        if DEFAULT_MODEL.exists():
            self._load_model(DEFAULT_MODEL)
        else:
            self._set_status("Model not found at the default path - click 'Load Model...'")
            messagebox.showwarning(
                "Model not found",
                f"The default model was not found:\n{DEFAULT_MODEL}\n\n"
                "Click 'Load Model...' and select a best.pt file.")

    def load_model_dialog(self) -> None:
        path = filedialog.askopenfilename(
            title="Select the trained model (.pt)",
            filetypes=[("PyTorch weights", "*.pt"), ("All files", "*.*")])
        if path:
            self._load_model(Path(path))

    def _load_model(self, path: Path) -> None:
        try:
            self._set_status(f"Loading model {path.name} ...")
            self.root.update_idletasks()
            self.model = YOLO(str(path))
            self.model_path = path
            device = "CUDA (GPU)" if torch.cuda.is_available() else "CPU"
            self._set_status(f"Model loaded: {path.name}  |  {device}")
        except Exception as e:                                   # pragma: no cover
            self._set_status("Failed to load model")
            messagebox.showerror("Error", f"Could not load model:\n{e}")

    # -- file selection -----------------------------------------------------
    def select_images(self) -> None:
        paths = filedialog.askopenfilenames(title="Select images", filetypes=IMAGE_TYPES)
        for p in paths:
            path = Path(p)
            if path not in self.images:
                self.images.append(path)
        self._refresh_table()
        self._set_status(f"{len(self.images)} image(s) selected - click 'Run Detection'.")

    def clear(self) -> None:
        self.images.clear()
        self.info.clear()
        self._refresh_table()
        self._show_preview(None)
        self._set_status("Ready.")

    # -- detection ----------------------------------------------------------
    def run_detection(self) -> None:
        if self.model is None:
            messagebox.showwarning("No model", "Load a model first (click 'Load Model...').")
            return
        if not self.images:
            messagebox.showinfo("No images", "Select at least one image first.")
            return

        self.info.clear()
        for n, path in enumerate(self.images, start=1):
            self._set_status(f"Detecting ... {n}/{len(self.images)}  {path.name}")
            self.root.update_idletasks()
            try:
                self.info[path] = detect_tape(self.model, path, CONF_THRESH)
            except Exception as e:
                messagebox.showerror("Error", f"Failed on {path.name}:\n{e}")
                self.info[path] = {
                    "has_tape": False, "num_detections": 0, "best_conf": None,
                    "tape_pixels": 0, "tape_fraction": 0.0,
                    "annotated": Image.open(path).convert("RGB"),
                }

        self._refresh_table()
        n_tape = sum(1 for d in self.info.values() if d["has_tape"])
        self._set_status(f"Done: {n_tape} / {len(self.images)} image(s) contain tape.")
        self._show_preview(self.images[0] if self.images else None)

    # -- table / preview helpers -------------------------------------------
    def _refresh_table(self) -> None:
        self.tree.delete(*self.tree.get_children())
        for n, path in enumerate(self.images, start=1):
            d = self.info.get(path)
            if d is None:
                row = (n, path.name, "-", "-", "-")
                tag = ""
            elif d["has_tape"]:
                conf = f"{d['best_conf']:.3f}" if d["best_conf"] is not None else "-"
                row = (n, path.name, "TAPE", conf, f"{d['tape_pixels']:,}")
                tag = "tape"
            else:
                row = (n, path.name, "none", "-", "0")
                tag = "none"
            self.tree.insert("", "end", iid=str(n - 1), values=row, tags=(tag,) if tag else ())

    def _on_select_row(self, _event=None) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        if 0 <= idx < len(self.images):
            self._show_preview(self.images[idx])

    def _show_preview(self, path: Path | None) -> None:
        if path is None:
            self.preview_label.configure(image="", text="No image selected")
            self._preview_tk = None
            return
        d = self.info.get(path)
        img = d["annotated"] if (d and "annotated" in d) else Image.open(path).convert("RGB")
        self._preview_tk = self._fit_preview(img)
        self.preview_label.configure(image=self._preview_tk, text="")

    @staticmethod
    def _fit_preview(img: Image.Image, target: int = PREVIEW_SIZE) -> ImageTk.PhotoImage:
        """Scale an image so its long side is ~`target` px, then wrap for tkinter."""
        w, h = img.size
        scale = target / max(w, h)
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        return ImageTk.PhotoImage(img.resize(new_size, Image.LANCZOS))

    def _set_status(self, text: str) -> None:
        self.status_var.set(text)


def main() -> None:
    root = tk.Tk()
    TapeDetectorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

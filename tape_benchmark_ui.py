#!/usr/bin/env python3
"""
tape_benchmark_ui.py
====================

Benchmark GUI for the trained tape-detection model.

Click "Select Images" to choose the 12 photos you want to benchmark, then click
"Run Benchmark". It will:
  1.  Run the model on each selected photo, measuring the response time per image.
  2.  Compare each predicted tape mask against the MANUAL annotation (the same
      ground-truth polygons the model was trained on) and report the PERCENT
      ERROR.
  3.  Render a collage of all 12 photos (3 rows x 4 columns) after recognition,
      displayed on the right and saved to disk.

HOW THE ERROR IS MEASURED
-------------------------
The model is trained/evaluated on mask overlap, so the error is a *pixel-level
segmentation* error, not a simple "right/wrong" label check:

    For each image we rasterise the annotation polygon(s) into a binary
    ground-truth mask, and take the model's predicted tape mask (union of all
    predicted instances, thresholded at 0.5). Then:

        IoU  = |GT ∩ PRED| / |GT ∪ PRED|      (Intersection over Union)

    Per-image error  = 1 - IoU
    Percent error    = 100 * (1 - mean IoU)    (mean over the 12 images)

    Edge case: if both the annotation and the prediction say "no tape"
    (empty masks), IoU is defined as 1.0 -> 0% error (they agree perfectly).

    So 0% error = the predicted mask exactly matches the hand annotation
    everywhere; 100% error = no overlap at all. This is the same IoU idea that
    mAP (the training evaluation metric) is built on.
"""

from __future__ import annotations

import math
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

sys.path.insert(0, str(Path(__file__).resolve().parent))  # repo root (for import below)

import matplotlib
matplotlib.use("Agg")                                    # headless backend (no window)
import matplotlib.pyplot as plt

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageTk
from ultralytics import YOLO

# Reuse the exact same detection logic + model as the detector UI.
from tape_detector_ui import CONF_THRESH, DEFAULT_MODEL, detect_tape

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent                      # WallM repo root
TRAIN_IMAGES = BASE_DIR / "NN Training" / "dataset_v2" / "images" / "train"
TRAIN_LABELS = BASE_DIR / "NN Training" / "dataset_v2" / "labels" / "train"
OUTPUT_DIR = BASE_DIR / "NN Training" / "runs_v2" / "benchmark"

N_SAMPLES = 12          # how many photos to benchmark (the collage is 3 x 4)
COLLAGE_ROWS = 3        # 3 rows x 4 columns = 12 cells
COLLAGE_COLS = 4

IMAGE_TYPES = [
    ("Image files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"),
    ("All files", "*.*"),
]


# ---------------------------------------------------------------------------
# Ground-truth helpers
# ---------------------------------------------------------------------------
def read_gt_present(label_path: Path) -> bool:
    """True if the annotation contains at least one tape polygon."""
    if not label_path.exists():
        return False
    return bool(label_path.read_text(encoding="utf-8").strip())


def rasterize_gt(label_path: Path, width: int, height: int) -> np.ndarray:
    """
    Rasterise the YOLO polygon annotation into a binary mask (H x W, uint8).

    Label line format: ``class x1 y1 x2 y2 ...`` with normalised coordinates,
    so we multiply x by the width and y by the height to get pixel positions.
    """
    mask = Image.new("L", (width, height), 0)
    if label_path.exists():
        draw = ImageDraw.Draw(mask)
        for line in label_path.read_text(encoding="utf-8").strip().splitlines():
            toks = line.split()
            if len(toks) < 7:            # need class + at least 3 (x, y) pairs
                continue
            pts = [(float(toks[i]) * width, float(toks[i + 1]) * height)
                   for i in range(1, len(toks), 2)]
            if len(pts) >= 3:
                draw.polygon(pts, fill=255)
    return (np.asarray(mask) > 0).astype(np.uint8)


def compute_iou(gt: np.ndarray, pred: np.ndarray) -> float:
    """Intersection-over-Union between two binary masks; 1.0 if both are empty."""
    gt = gt.astype(bool)
    pred = pred.astype(bool)
    inter = int(np.logical_and(gt, pred).sum())
    union = int(np.logical_or(gt, pred).sum())
    if union == 0:
        return 1.0                     # both agree there is no tape
    return inter / union


# ---------------------------------------------------------------------------
# Collage
# ---------------------------------------------------------------------------
def build_collage(rows: list[dict], out_path: Path) -> None:
    """Draw the 12 annotated photos into a 3 x 4 grid and save as a PNG."""
    n = len(rows)
    nrows = COLLAGE_ROWS
    ncols = COLLAGE_COLS
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.9, nrows * 2.5))
    fig.suptitle(f"Tape detector benchmark - {n} selected images", fontsize=12)
    axes = axes.ravel()

    for i, d in enumerate(rows):
        ax = axes[i]
        ax.imshow(d["annotated"])
        colour = "green" if d["iou"] >= 0.5 else "red"
        conf = f"{d['conf']:.2f}" if d["conf"] is not None else "-"
        title = (f"{d['name']}\nGT:{'tape' if d['gt'] else 'none'}   "
                 f"PRED:{'tape' if d['pred'] else 'none'}   conf={conf}\n"
                 f"IoU={d['iou']:.3f}   err={d['error'] * 100:.1f}%")
        ax.set_title(title, fontsize=6.5, color=colour)
        ax.axis("off")

    for j in range(n, nrows * ncols):          # blank out unused cells
        axes[j].axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Core benchmark (testable without the GUI)
# ---------------------------------------------------------------------------
def run_benchmark(model: YOLO, image_paths: list[Path]) -> dict:
    """
    Time the model on each of `image_paths` and compare the predicted mask to
    the manual annotation (IoU -> percent error).

    Returns ``rows``, ``avg_ms``, ``mean_iou``, ``percent_error`` (0..1) and
    ``collage_path``.
    """
    imgs = list(image_paths)

    # Warm-up: the first forward pass includes CUDA kernel init.
    detect_tape(model, imgs[0], CONF_THRESH)

    rows, times = [], []
    for img_path in imgs:
        stem = img_path.stem
        label_path = TRAIN_LABELS / f"{stem}.txt"
        gt_present = read_gt_present(label_path)

        t0 = time.perf_counter()
        r = detect_tape(model, img_path, CONF_THRESH)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        # r["mask"] is H x W at the image's native resolution.
        height, width = r["mask"].shape
        gt_mask = rasterize_gt(label_path, width, height)
        iou = compute_iou(gt_mask, r["mask"])

        times.append(dt_ms)
        rows.append({
            "name": stem,
            "gt": gt_present,
            "pred": r["has_tape"],
            "conf": r["best_conf"],
            "dt_ms": dt_ms,
            "iou": iou,
            "error": 1.0 - iou,
            "annotated": r["annotated"],
        })

    avg_ms = sum(times) / len(times)
    mean_iou = sum(d["iou"] for d in rows) / len(rows)
    percent_error = 1.0 - mean_iou

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    collage_path = OUTPUT_DIR / "benchmark_collage.png"
    build_collage(rows, collage_path)

    return {"rows": rows, "avg_ms": avg_ms, "mean_iou": mean_iou,
            "percent_error": percent_error, "collage_path": collage_path}


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
class BenchmarkApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.model: YOLO | None = None
        self.images: list[Path] = []   # user-selected image paths, in order
        self._preview_tk = None
        self._build_ui()
        self.root.after(100, self._auto_load_model)

    # -- UI ----------------------------------------------------------------
    def _build_ui(self) -> None:
        self.root.title("Tape Detector - Benchmark (train set)")
        self.root.geometry("1220x800")
        self.root.minsize(900, 560)

        toolbar = ttk.Frame(self.root, padding=(8, 8))
        toolbar.pack(side="top", fill="x")
        ttk.Button(toolbar, text="Select Images", command=self.select_images).pack(side="left")
        ttk.Button(toolbar, text="Run Benchmark", command=self.run).pack(side="left", padx=(8, 0))
        ttk.Button(toolbar, text="Load Model...", command=self.load_model_dialog).pack(side="left", padx=(8, 0))
        ttk.Button(toolbar, text="Clear", command=self.clear).pack(side="left", padx=(8, 0))

        body = ttk.PanedWindow(self.root, orient="horizontal")
        body.pack(side="top", fill="both", expand=True, padx=8, pady=(0, 8))

        # --- left: summary + per-image table ------------------------------
        left = ttk.Frame(body)
        body.add(left, weight=2)

        self.summary_var = tk.StringVar(value="Select 12 images, then click 'Run Benchmark'.")
        ttk.Label(left, textvariable=self.summary_var, font=("Segoe UI", 10, "bold"),
                  anchor="w", padding=(0, 4), wraplength=520).pack(fill="x")

        cols = ("idx", "file", "gt", "pred", "iou", "err", "time")
        self.tree = ttk.Treeview(left, columns=cols, show="headings", selectmode="browse")
        for c, text, w in [("idx", "#", 40), ("file", "File", 150), ("gt", "GT", 65),
                           ("pred", "Pred", 65), ("iou", "IoU", 65),
                           ("err", "Error %", 70), ("time", "Time (ms)", 85)]:
            self.tree.heading(c, text=text)
            self.tree.column(c, width=w, anchor="center" if c != "file" else "w",
                             stretch=(c == "file"))
        vsb = ttk.Scrollbar(left, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        self.tree.tag_configure("ok", foreground="#0a7d1f")
        self.tree.tag_configure("bad", foreground="#c00000")

        # --- right: collage preview (all 12 in a 3 x 4 grid) ---------------
        right = ttk.Frame(body)
        body.add(right, weight=3)
        self.preview_label = ttk.Label(right, text="Collage (3 x 4) will appear here",
                                       anchor="center", relief="sunken")
        self.preview_label.pack(fill="both", expand=True)

        # --- status bar ----------------------------------------------------
        self.status_var = tk.StringVar(value="Loading model ...")
        ttk.Label(self.root, textvariable=self.status_var, anchor="w",
                  padding=(8, 4)).pack(side="bottom", fill="x")

    # -- model loading -----------------------------------------------------
    def _auto_load_model(self) -> None:
        if DEFAULT_MODEL.exists():
            self._load_model(DEFAULT_MODEL)
        else:
            self._set_status("Model not found - click 'Load Model...'")

    def load_model_dialog(self) -> None:
        path = filedialog.askopenfilename(title="Select model (.pt)",
                                          filetypes=[("PyTorch weights", "*.pt"), ("All files", "*.*")])
        if path:
            self._load_model(Path(path))

    def _load_model(self, path: Path) -> None:
        try:
            self._set_status(f"Loading {path.name} ...")
            self.root.update_idletasks()
            self.model = YOLO(str(path))
            dev = "CUDA (GPU)" if torch.cuda.is_available() else "CPU"
            self._set_status(f"Model loaded: {path.name} | {dev}")
        except Exception as e:
            self._set_status("Failed to load model")
            messagebox.showerror("Error", f"Could not load model:\n{e}")

    # -- file selection -----------------------------------------------------
    def select_images(self) -> None:
        initial = str(TRAIN_IMAGES) if TRAIN_IMAGES.exists() else str(BASE_DIR)
        paths = filedialog.askopenfilenames(
            title=f"Select {N_SAMPLES} images to benchmark",
            initialdir=initial,
            filetypes=IMAGE_TYPES)
        for p in paths:
            path = Path(p)
            if path not in self.images:
                self.images.append(path)
        self._set_status(f"{len(self.images)} image(s) selected - select "
                         f"{N_SAMPLES} total, then click 'Run Benchmark'.")

    def clear(self) -> None:
        self.images.clear()
        self.tree.delete(*self.tree.get_children())
        self.preview_label.configure(image="", text="Collage (3 x 4) will appear here")
        self._preview_tk = None
        self.summary_var.set("Select 12 images, then click 'Run Benchmark'.")
        self._set_status("Cleared.")

    # -- benchmark ---------------------------------------------------------
    def run(self) -> None:
        if self.model is None:
            messagebox.showwarning("No model", "Load a model first.")
            return
        if len(self.images) != N_SAMPLES:
            messagebox.showwarning(
                "Select images",
                f"Please select exactly {N_SAMPLES} images "
                f"(currently {len(self.images)}).")
            return

        self._set_status("Running benchmark ...")
        self.root.update_idletasks()
        try:
            res = run_benchmark(self.model, self.images)
        except Exception as e:
            self._set_status("Benchmark failed")
            messagebox.showerror("Error", str(e))
            return

        self.summary_var.set(
            f"Mean mask IoU: {res['mean_iou']:.3f}    |    "
            f"Percent error: {res['percent_error'] * 100:.2f}%    |    "
            f"Avg response time: {res['avg_ms']:.1f} ms/image"
        )

        self.tree.delete(*self.tree.get_children())
        for i, d in enumerate(res["rows"], start=1):
            conf = f"{d['conf']:.3f}" if d["conf"] is not None else "-"
            self.tree.insert("", "end", iid=str(i - 1), values=(
                i, d["name"], "tape" if d["gt"] else "none",
                "tape" if d["pred"] else "none", f"{d['iou']:.3f}",
                f"{d['error'] * 100:.1f}", f"{d['dt_ms']:.1f}"),
                tags=("ok",) if d["iou"] >= 0.5 else ("bad",))

        self._show_collage(res["collage_path"])
        self._set_status(f"Done. Collage saved to {res['collage_path']}")

    def _show_collage(self, path: Path) -> None:
        img = Image.open(path)
        img.thumbnail((900, 900), Image.LANCZOS)
        self._preview_tk = ImageTk.PhotoImage(img)
        self.preview_label.configure(image=self._preview_tk, text="")

    def _set_status(self, text: str) -> None:
        self.status_var.set(text)


def main() -> None:
    root = tk.Tk()
    BenchmarkApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

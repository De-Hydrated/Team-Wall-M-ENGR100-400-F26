#!/usr/bin/env python3
"""
Train a YOLO26n-seg instance-segmentation model on the "tape" dataset.

================================================================================
WHAT THIS SCRIPT DOES (step by step)
================================================================================
  1.  Reads the CVAT annotation archive (``Annotation v1.zip``) and converts
      every polygon into the YOLO *segmentation* text-label format
      (``class x1 y1 x2 y2 ...`` with coordinates normalised to 0..1).
  2.  Builds a self-contained YOLO dataset folder under ``NN Training/dataset``:
          dataset/images/<split>/Saved_frame_XX.jpg
          dataset/labels/<split>/Saved_frame_XX.txt
  3.  Randomly holds out ~10% of the images as a TEST set.  Those images are
      placed in ``images/test`` and are *never* seen during training.  The
      remaining ~90% is split again into TRAIN (~81%) and VAL (~9%).
  4.  Writes ``dataset/data.yaml`` describing the splits and the class list.
  5.  Downloads the ``yolo26n-seg.pt`` pretrained weights (first run only) and
      fine-tunes it on the training set using the NVIDIA GPU.
  6.  Produces graphic evaluation output:
        - Ultralytics auto-plots  (results.png, confusion_matrix.png,
          PR_curve.png, val_batch*.jpg, ...) in the run directory.
        - A custom ``training_summary.png`` (loss curves, mAP/precision/recall
          curves, split distribution, key numbers).
        - A gallery of predicted segmentation masks over the held-out TEST set.

HOW TO RUN
================================================================================
    # From the project root (the folder containing "NN Training"):
    python "NN Training/train_yolo26n_seg.py"

    # Only prepare the dataset + split, then STOP (no training) -- useful to
    # sanity-check the conversion before spending time on a training run:
    python "NN Training/train_yolo26n_seg.py" --prepare-only

    # Override the number of epochs:
    python "NN Training/train_yolo26n_seg.py" --epochs 200

The random split is reproducible:  with a fixed --seed the same test images are
chosen every run.  Pass ``--seed none`` to get a *fresh* random test split each
time the script runs.
================================================================================
"""

from __future__ import annotations

import argparse
import random
import shutil
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
# All paths are derived from this file's location so the script can be launched
# from anywhere (it never relies on the current working directory).
BASE_DIR = Path(__file__).resolve().parent          # .../Team-.../NN Training
PROJECT_ROOT = BASE_DIR.parent                       # .../Team-.../ (project root)
FRAMES_DIR = PROJECT_ROOT / "saved_frames"           # where the source JPEGs live
ANNOTATION_ZIP = BASE_DIR / "Annotation v1.zip"      # CVAT export we convert from

DATASET_DIR = BASE_DIR / "dataset"                   # built YOLO dataset (images/labels)
RUNS_DIR = BASE_DIR / "runs"                         # Ultralytics training/eval output

MODEL_NAME = "yolo26n-seg.pt"     # pretrained nano segmentation weights to fine-tune

SEED = 42                         # default seed -> reproducible split. See --seed.
TEST_FRAC = 0.10                  # ~10% of ALL images -> held-out test set
VAL_FRAC = 0.10                   # of the REMAINING images -> 10% validation

EPOCHS = 100                      # training epochs (override with --epochs)
IMGSZ = 320                       # square input size (source frames are 320x240)
BATCH = 16                        # batch size (fits easily in 8 GB VRAM at imgsz 320)
WORKERS = 4                       # DataLoader workers; modest value is Windows-friendly

CONF_THRESH = 0.25                # confidence threshold for the test prediction gallery


# ---------------------------------------------------------------------------
# STEP 1 -- Parse the CVAT XML and convert polygons to normalised coordinates
# ---------------------------------------------------------------------------
def parse_cvat_annotations(zip_path: Path) -> tuple[dict[str, list], dict[str, int]]:
    """
    Read ``annotations.xml`` out of the zip and return:

      * ``annotations`` : dict mapping image filename -> list of polygons.
          Each polygon is ``(class_id, [(x_norm, y_norm), ...])``.
      * ``label_map``   : dict mapping label name -> integer class id.

    CVAT stores a polygon as ``points="x1,y1;x2,y2;..."`` in *pixel* units.
    YOLO-seg wants them normalised to [0, 1] relative to the image width/height,
    so we divide every coordinate by the image size (clamping tiny overflows
    that sit exactly on the 320/240 border back inside the canvas).
    """
    with zipfile.ZipFile(zip_path) as zf:
        xml_bytes = zf.read("annotations.xml")

    root = ET.fromstring(xml_bytes)

    # Build the label->id map from the declared <label> entries under meta/job.
    label_map: dict[str, int] = {}
    labels_el = root.find("./meta/job/labels")
    if labels_el is not None:
        for idx, label in enumerate(labels_el.findall("label")):
            label_map[label.findtext("name")] = idx
    else:
        # Fallback: derive ids from the labels actually used on polygons.
        used = sorted({p.get("label") for im in root.findall("image")
                       for p in im.findall("polygon")})
        label_map = {name: i for i, name in enumerate(used)}

    annotations: dict[str, list] = {}
    for image in root.findall("image"):
        name = image.get("name")
        width = float(image.get("width"))
        height = float(image.get("height"))
        polys: list = []

        for poly in image.findall("polygon"):
            class_id = label_map[poly.get("label")]
            coords: list[tuple[float, float]] = []
            for pt in poly.get("points").split(";"):
                x, y = (float(v) for v in pt.split(","))
                # Clamp to the canvas, then normalise to 0..1.
                x = min(max(x, 0.0), width) / width
                y = min(max(y, 0.0), height) / height
                coords.append((x, y))
            # Skip degenerate polygons (fewer than 3 points = not a valid shape).
            if len(coords) >= 3:
                polys.append((class_id, coords))

        annotations[name] = polys

    return annotations, label_map


# ---------------------------------------------------------------------------
# STEP 2 -- Write one YOLO-seg label file
# ---------------------------------------------------------------------------
def write_yolo_label(txt_path: Path, polygons: list) -> None:
    """
    Write polygons to a YOLO segmentation ``.txt`` label.

    Line format (single class id, then normalised x,y pairs):
        <class_id> <x1> <y1> <x2> <y2> ... <xn> <yn>

    An image with *no* tape gets an empty file, which YOLO treats as a
    "background" (negative) sample -- that is intentional for the 19 empty frames.
    """
    lines: list[str] = []
    for class_id, coords in polygons:
        flat = [f"{x:.6f}" for xy in coords for x in xy]
        lines.append(f"{class_id} " + " ".join(flat))
    txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


# ---------------------------------------------------------------------------
# STEP 3 -- Random train / val / test split (test is held out of training)
# ---------------------------------------------------------------------------
def split_images(names: list[str], seed: int | None) -> dict[str, list[str]]:
    """
    Randomly partition the image list into ``train`` / ``val`` / ``test``.

    * ~TEST_FRAC of the total goes to ``test`` and is **excluded from training**.
    * The rest is split ``train`` / ``val`` (VAL_FRAC of the remainder to val).

    With a numeric ``seed`` the result is deterministic (same test set every
    run).  With ``seed=None`` the RNG is seeded from system entropy, so every
    run draws a *new* random test set.
    """
    shuffled = sorted(names)                 # fixed order so the seed is meaningful
    rng = random.Random(seed)                # None => seeded from OS randomness
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_test = max(1, round(n_total * TEST_FRAC))          # ~10% held out
    n_val = max(1, round((n_total - n_test) * VAL_FRAC))  # ~9% of the rest

    return {
        "test": shuffled[:n_test],
        "val": shuffled[n_test:n_test + n_val],
        "train": shuffled[n_test + n_val:],
    }


# ---------------------------------------------------------------------------
# STEP 4 -- Build the on-disk dataset (copy images + write labels)
# ---------------------------------------------------------------------------
def build_dataset(annotations: dict[str, list], split: dict[str, list[str]]) -> None:
    """(Re)create ``dataset/images/<split>`` and ``dataset/labels/<split>``."""
    # Start clean so a re-run never mixes stale files from an old split.
    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)

    frame_files = {p.name for p in FRAMES_DIR.glob("*.jpg")}

    for split_name, names in split.items():
        (DATASET_DIR / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split_name).mkdir(parents=True, exist_ok=True)

        for name in names:
            src = FRAMES_DIR / name
            if not src.exists():
                # Safety check: never silently drop a frame the annotation expects.
                raise FileNotFoundError(
                    f"Frame {name} is referenced by the annotations but is "
                    f"missing from {FRAMES_DIR}."
                )
            shutil.copy2(src, DATASET_DIR / "images" / split_name / name)

            label_stem = Path(name).stem + ".txt"
            write_yolo_label(DATASET_DIR / "labels" / split_name / label_stem,
                             annotations.get(name, []))

    # Warn (don't fail) if there are extra frames with no annotation entry.
    unannotated = sorted(frame_files - set(annotations))
    if unannotated:
        print(f"[warn] {len(unannotated)} frames in saved_frames have no annotation "
              f"and were ignored: {unannotated[:5]} ...")


# ---------------------------------------------------------------------------
# STEP 5 -- Write data.yaml
# ---------------------------------------------------------------------------
def write_data_yaml(label_map: dict[str, int]) -> Path:
    """
    Write the dataset descriptor Ultralytics reads to find the splits.

    We emit the YAML by hand (rather than through PyYAML's default dumper) so the
    absolute Windows path -- which contains a space ("NN Training") -- is written
    as a single-quoted scalar.  Forward slashes are used because Windows accepts
    them and they cannot be confused with YAML escape sequences.
    """
    # Single-quoted YAML scalar; forward slashes + a literal space are safe here.
    path_str = str(DATASET_DIR.resolve()).replace("\\", "/")

    names_block = "\n".join(
        f"  {class_id}: {name}" for name, class_id in sorted(
            label_map.items(), key=lambda kv: kv[1])
    )

    content = (
        f"path: '{path_str}'\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"    # held-out; only used by val(split="test")
        "names:\n"
        f"{names_block}\n"
    )

    yaml_path = DATASET_DIR / "data.yaml"
    yaml_path.write_text(content, encoding="utf-8")
    return yaml_path


# ---------------------------------------------------------------------------
# STEP 6 -- Custom evaluation summary figure
# ---------------------------------------------------------------------------
def plot_summary(results_csv: Path, split: dict[str, list[str]],
                 annotations: dict[str, list], out_png: Path) -> None:
    """
    Build ``training_summary.png``:
      top-left  : box + segmentation loss curves (train vs val)
      top-right : mAP50 / mAP50-95 / precision / recall curves
      bottom-left: bar chart of image & instance counts per split
      bottom-right: text readout of the final metrics
    """
    import matplotlib
    matplotlib.use("Agg")               # headless backend (no GUI window)
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.read_csv(results_csv)

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle("YOLO26n-seg -- tape segmentation training summary", fontsize=13)

    # --- loss curves -------------------------------------------------------
    ax = axes[0, 0]
    for col, label in [("train/box_loss", "train box"),
                       ("train/seg_loss", "train seg"),
                       ("val/box_loss", "val box"),
                       ("val/seg_loss", "val seg")]:
        if col in df.columns:
            ax.plot(df["epoch"], df[col], label=label)
    ax.set_title("Loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # --- metric curves -----------------------------------------------------
    ax = axes[0, 1]
    for col, label in [("metrics/mAP50(B)", "mAP50"),
                       ("metrics/mAP50-95(B)", "mAP50-95"),
                       ("metrics/precision(B)", "precision"),
                       ("metrics/recall(B)", "recall")]:
        if col in df.columns:
            ax.plot(df["epoch"], df[col], label=label)
    ax.set_title("Validation metrics (best on val set)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("value")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # --- split distribution ------------------------------------------------
    ax = axes[1, 0]
    order = ["train", "val", "test"]
    img_counts = [len(split[s]) for s in order]
    inst_counts = [sum(len(annotations.get(n, [])) for n in split[s]) for s in order]
    x = range(len(order))
    ax.bar([i - 0.2 for i in x], img_counts, width=0.4, label="images", color="#4C72B0")
    ax.bar([i + 0.2 for i in x], inst_counts, width=0.4, label="tape instances", color="#DD8452")
    for i, (ic, tc) in enumerate(zip(img_counts, inst_counts)):
        ax.text(i, ic + 1, str(ic), ha="center", fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(order)
    ax.set_title("Dataset split (test is held out of training)")
    ax.set_ylabel("count")
    ax.legend(fontsize=9)

    # --- final numbers -----------------------------------------------------
    ax = axes[1, 1]
    ax.axis("off")
    rows = []
    if "metrics/mAP50-95(B)" in df.columns:
        best_i = df["metrics/mAP50-95(B)"].idxmax()
        rows.append(f"Best mAP50-95 : {df.loc[best_i, 'metrics/mAP50-95(B)']:.4f}")
        rows.append(f"Best mAP50    : {df.loc[best_i, 'metrics/mAP50(B)']:.4f}")
        rows.append(f"Best precision: {df.loc[best_i, 'metrics/precision(B)']:.4f}")
        rows.append(f"Best recall   : {df.loc[best_i, 'metrics/recall(B)']:.4f}")
        rows.append(f"Best epoch    : {int(df.loc[best_i, 'epoch'])}")
    rows.append("")
    rows.append(f"train images : {img_counts[0]}  ({inst_counts[0]} instances)")
    rows.append(f"val   images : {img_counts[1]}  ({inst_counts[1]} instances)")
    rows.append(f"test  images : {img_counts[2]}  ({inst_counts[2]} instances)")
    ax.text(0.02, 0.9, "\n".join(rows), va="top", ha="left", fontsize=11,
            family="monospace")

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    print(f"[done] summary figure -> {out_png}")


# ---------------------------------------------------------------------------
# STEP 7 -- Training + evaluation
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO26n-seg on the tape dataset.")
    parser.add_argument("--epochs", type=int, default=EPOCHS,
                        help=f"number of training epochs (default {EPOCHS})")
    parser.add_argument("--seed", type=str, default=str(SEED),
                        help=f"random split seed, or 'none' for a fresh split each run "
                             f"(default {SEED})")
    parser.add_argument("--prepare-only", action="store_true",
                        help="build the dataset + split + data.yaml, then stop (no training)")
    parser.add_argument("--eval-only", action="store_true",
                        help="skip training and just evaluate an existing best.pt "
                             "(handy for re-generating the evaluation graphics)")
    args = parser.parse_args()

    seed: int | None = None if args.seed.lower() == "none" else int(args.seed)

    # ---- device selection (prefer the NVIDIA GPU, fall back to CPU) --------
    import torch
    device = 0 if torch.cuda.is_available() else "cpu"
    if device == 0:
        print(f"[gpu] using {torch.cuda.get_device_name(0)}")
    else:
        print("[gpu] CUDA not available -- falling back to CPU (training will be slow)")

    # ---- STEP 1: convert annotations -------------------------------------
    print("[1/6] Parsing CVAT annotations ...")
    annotations, label_map = parse_cvat_annotations(ANNOTATION_ZIP)
    print(f"      {len(annotations)} images, labels {label_map}")

    # ---- STEP 3: split ----------------------------------------------------
    print(f"[2/6] Splitting images (seed={seed}) ...")
    split = split_images(list(annotations.keys()), seed)
    for s, names in split.items():
        print(f"      {s:6s}: {len(names)} images")

    # ---- STEP 4: build dataset -------------------------------------------
    print("[3/6] Building dataset folders (copying images, writing labels) ...")
    build_dataset(annotations, split)

    # ---- STEP 5: data.yaml ------------------------------------------------
    print("[4/6] Writing data.yaml ...")
    data_yaml_path = write_data_yaml(label_map)
    print(f"      {data_yaml_path}")

    if args.prepare_only:
        print("[done] --prepare-only: dataset is ready, stopping before training.")
        return

    # ---- STEP 6: train (skipped with --eval-only) --------------------------
    from ultralytics import YOLO

    model = None
    if args.eval_only:
        print("[5/6] --eval-only: skipping training, reusing existing weights ...")
    else:
        print(f"[5/6] Training {MODEL_NAME} (epochs={args.epochs}, imgsz={IMGSZ}, "
              f"batch={BATCH}) ...")
        model = YOLO(MODEL_NAME)                 # downloads pretrained weights on first run
        model.train(
            data=str(data_yaml_path),
            epochs=args.epochs,
            imgsz=IMGSZ,
            batch=BATCH,
            device=device,
            workers=WORKERS,
            seed=seed if seed is not None else 0,   # training-RNG seed (augmentation, init)
            project=str(RUNS_DIR),
            name="train",
            exist_ok=True,                           # overwrite the previous run's folder
            verbose=True,
        )

    # Ultralytics 8.x writes the run to ``<project>/<name>`` (no task subfolder).
    # ``model.trainer.save_dir`` is authoritative; otherwise fall back to
    # ``<project>/train``.
    if model is not None and getattr(model, "trainer", None) is not None:
        train_dir = Path(model.trainer.save_dir)
    else:
        train_dir = RUNS_DIR / "train"
    best_pt = train_dir / "weights" / "best.pt"

    if not best_pt.exists():
        raise FileNotFoundError(
            f"Could not find {best_pt}. Run without --eval-only to train first, "
            "or check the run directory."
        )

    # ---- STEP 7: evaluate on the held-out test set -------------------------
    print("[6/6] Evaluating best weights on the held-out TEST set ...")
    best_model = YOLO(str(best_pt))
    test_metrics = best_model.val(
        data=str(data_yaml_path),
        split="test",               # <-- the ~10% of images never seen in training
        imgsz=IMGSZ,
        device=device,
        project=str(RUNS_DIR),
        name="test_eval",
        exist_ok=True,
    )

    # Segmentation metrics live under ``.seg``.
    try:
        seg = test_metrics.seg
        print("TEST-SET SEGMENTATION RESULTS:")
        print(f"  mAP50     : {seg.map50:.4f}")
        print(f"  mAP50-95  : {seg.map:.4f}")
    except Exception as e:                       # pragma: no cover - defensive
        print(f"[warn] could not read seg metrics: {e}")

    # ---- graphic output: custom summary + test-set prediction gallery ------
    results_csv = train_dir / "results.csv"
    if results_csv.exists():
        plot_summary(results_csv, split, annotations, RUNS_DIR / "training_summary.png")
    else:
        print("[warn] results.csv not found -- skipping summary figure")

    print("[6/6] Rendering predictions on the test set ...")
    best_model.predict(
        source=str(DATASET_DIR / "images" / "test"),
        imgsz=IMGSZ,
        conf=CONF_THRESH,
        device=device,
        save=True,                 # save annotated images (masks drawn over the frame)
        save_txt=False,
        project=str(RUNS_DIR),
        name="test_predictions",
        exist_ok=True,
    )

    print("\nALL DONE.")
    print(f"  best weights      : {best_pt}")
    print(f"  training plots    : {train_dir}  (results.png, confusion_matrix.png, PR_curve.png)")
    print(f"  test eval output  : {RUNS_DIR / 'test_eval'}")
    print(f"  test predictions  : {RUNS_DIR / 'test_predictions'}")
    print(f"  summary figure    : {RUNS_DIR / 'training_summary.png'}")


if __name__ == "__main__":
    main()

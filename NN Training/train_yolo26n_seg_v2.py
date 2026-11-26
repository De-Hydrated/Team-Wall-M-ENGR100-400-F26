#!/usr/bin/env python3
"""
train_yolo26n_seg_v2.py
=======================

Retrain the YOLO26n-seg "tape" segmentation model on **Dataset_v2.zip**
(the new tape colour).

``Dataset_v2.zip`` already ships in YOLO-seg format:
    images/train/Saved_frame_*.jpg         (293 JPEGs)
    labels/train/Saved_frame_*.txt         (284 polygon labels, class 0 = "tape")
    data.yaml / train.txt                  (single train split, 9 background images)

WHAT THIS SCRIPT DOES
----------------------
  1.  Extracts ``Dataset_v2.zip``.
  2.  Randomly splits the 293 images into TRAIN / VAL / TEST, holding out
      ~10% as a TEST set that is **never seen during training** (seeded, so the
      split is reproducible; ``--seed none`` gives a fresh random split).
  3.  Writes a ``data.yaml`` describing the splits.
  4.  Fine-tunes the pretrained ``yolo26n-seg.pt`` on the new data (we start
      from the pretrained weights, *not* the old-colour model, so no bias from
      the old tape colour carries over).
  5.  Evaluates on the held-out test set and writes graphics:
        - Ultralytics auto-plots (results.png, confusion matrix, PR curves, ...)
        - ``training_summary.png`` (loss/metric curves, split distribution)
        - a gallery of predicted masks over the test images

The old (v1) images are NOT used anywhere in this script.

HOW TO RUN
----------
    python "NN Training/train_yolo26n_seg_v2.py"                 # full retrain
    python "NN Training/train_yolo26n_seg_v2.py" --prepare-only  # build dataset only
    python "NN Training/train_yolo26n_seg_v2.py" --seed none     # fresh random split
"""

from __future__ import annotations

import argparse
import random
import shutil
import zipfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent            # .../NN Training
V2_ZIP = BASE_DIR / "Dataset_v2.zip"                  # the new dataset archive
DATASET_DIR = BASE_DIR / "dataset_v2"                 # extracted + split dataset
RUNS_DIR = BASE_DIR / "runs_v2"                       # v2 training/eval output

MODEL_NAME = "yolo26n-seg.pt"     # pretrained nano segmentation weights

SEED = 42                         # reproducible split (see --seed)
TEST_FRAC = 0.10                  # ~10% of images -> held-out test
VAL_FRAC = 0.10                   # of the remaining images -> validation

EPOCHS = 100
IMGSZ = 320                       # source frames are 320x240
BATCH = 16
WORKERS = 4

CONF_THRESH = 0.25                # confidence for the test prediction gallery


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------
def split_images(names: list[str], seed: int | None) -> dict[str, list[str]]:
    """Randomly partition image stems into train / val / test (test held out)."""
    shuffled = sorted(names)
    rng = random.Random(seed)                     # None => OS-seeded (fresh each run)
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_test = max(1, round(n_total * TEST_FRAC))
    n_val = max(1, round((n_total - n_test) * VAL_FRAC))

    return {
        "test": shuffled[:n_test],
        "val": shuffled[n_test:n_test + n_val],
        "train": shuffled[n_test + n_val:],
    }


# ---------------------------------------------------------------------------
# Extract + split the zip into a YOLO dataset folder
# ---------------------------------------------------------------------------
def extract_and_split(zip_path: Path, dataset_dir: Path,
                      seed: int | None) -> tuple[dict[str, list[str]], dict[str, int]]:
    """
    Extract ``images/train/*`` and ``labels/train/*`` from the zip and write them
    into ``dataset_dir/{images,labels}/{train,val,test}``.

    Returns the split (split -> stems) and ``instances`` (stem -> #tape instances).
    """
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()

        # stem -> (entry name, original filename) for images; stem -> entry for labels
        img_entries: dict[str, tuple[str, str]] = {}
        lbl_entries: dict[str, str] = {}
        for n in names:
            if n.endswith("/"):
                continue
            fn = n.split("/")[-1]
            stem = fn.rsplit(".", 1)[0]
            if n.startswith("images/"):
                img_entries[stem] = (n, fn)
            elif n.startswith("labels/"):
                lbl_entries[stem] = n

        split = split_images(sorted(img_entries), seed)

        # Start clean so a re-run never mixes stale files from an old split.
        if dataset_dir.exists():
            shutil.rmtree(dataset_dir)

        instances: dict[str, int] = {}
        for s, stems in split.items():
            (dataset_dir / "images" / s).mkdir(parents=True, exist_ok=True)
            (dataset_dir / "labels" / s).mkdir(parents=True, exist_ok=True)

            for stem in stems:
                entry, fn = img_entries[stem]
                (dataset_dir / "images" / s / fn).write_bytes(zf.read(entry))

                if stem in lbl_entries:
                    label_bytes = zf.read(lbl_entries[stem])
                    n_lines = len([l for l in label_bytes.decode("utf-8").splitlines() if l.strip()])
                else:
                    label_bytes = b""              # background image (no tape)
                    n_lines = 0
                (dataset_dir / "labels" / s / f"{stem}.txt").write_bytes(label_bytes)
                instances[stem] = n_lines

        return split, instances


# ---------------------------------------------------------------------------
# data.yaml
# ---------------------------------------------------------------------------
def write_data_yaml(dataset_dir: Path, class_names: dict[int, str]) -> Path:
    """Write the YOLO dataset descriptor (quoted path, forward slashes)."""
    path_str = str(dataset_dir.resolve()).replace("\\", "/")
    names_block = "\n".join(f"  {i}: {name}" for i, name in sorted(class_names.items()))
    content = (
        f"path: '{path_str}'\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        f"{names_block}\n"
    )
    yaml_path = dataset_dir / "data.yaml"
    yaml_path.write_text(content, encoding="utf-8")
    return yaml_path


# ---------------------------------------------------------------------------
# Custom summary figure
# ---------------------------------------------------------------------------
def plot_summary(results_csv: Path, split: dict[str, list[str]],
                 instances: dict[str, int], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.read_csv(results_csv)
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle("YOLO26n-seg v2 (new tape colour) -- training summary", fontsize=13)

    ax = axes[0, 0]
    for col, label in [("train/box_loss", "train box"), ("train/seg_loss", "train seg"),
                       ("val/box_loss", "val box"), ("val/seg_loss", "val seg")]:
        if col in df.columns:
            ax.plot(df["epoch"], df[col], label=label)
    ax.set_title("Loss"); ax.set_xlabel("epoch"); ax.set_ylabel("loss")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[0, 1]
    for col, label in [("metrics/mAP50(B)", "mAP50"), ("metrics/mAP50-95(B)", "mAP50-95"),
                       ("metrics/precision(B)", "precision"), ("metrics/recall(B)", "recall")]:
        if col in df.columns:
            ax.plot(df["epoch"], df[col], label=label)
    ax.set_title("Validation metrics"); ax.set_xlabel("epoch"); ax.set_ylabel("value")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1, 0]
    order = ["train", "val", "test"]
    img_counts = [len(split[s]) for s in order]
    inst_counts = [sum(instances.get(n, 0) for n in split[s]) for s in order]
    x = range(len(order))
    ax.bar([i - 0.2 for i in x], img_counts, width=0.4, label="images", color="#4C72B0")
    ax.bar([i + 0.2 for i in x], inst_counts, width=0.4, label="tape instances", color="#DD8452")
    for i, ic in enumerate(img_counts):
        ax.text(i, ic + 1, str(ic), ha="center", fontsize=9)
    ax.set_xticks(list(x)); ax.set_xticklabels(order)
    ax.set_title("Dataset split (test held out of training)"); ax.set_ylabel("count")
    ax.legend(fontsize=9)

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
    ax.text(0.02, 0.9, "\n".join(rows), va="top", ha="left", fontsize=11, family="monospace")

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    print(f"[done] summary figure -> {out_png}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Retrain YOLO26n-seg on Dataset_v2.zip.")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seed", type=str, default=str(SEED),
                        help="split seed, or 'none' for a fresh random split each run")
    parser.add_argument("--prepare-only", action="store_true",
                        help="extract + split + data.yaml, then stop")
    parser.add_argument("--eval-only", action="store_true",
                        help="skip training, re-evaluate an existing best.pt")
    args = parser.parse_args()

    seed: int | None = None if args.seed.lower() == "none" else int(args.seed)

    import torch
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"[gpu] {'using ' + torch.cuda.get_device_name(0) if device == 0 else 'CUDA not available - CPU'}")

    # 1. extract + split
    print("[1/5] Extracting and splitting Dataset_v2.zip ...")
    split, instances = extract_and_split(V2_ZIP, DATASET_DIR, seed)
    for s, names in split.items():
        print(f"      {s:6s}: {len(names)} images")

    # 2. data.yaml
    print("[2/5] Writing data.yaml ...")
    data_yaml = write_data_yaml(DATASET_DIR, {0: "tape"})
    print(f"      {data_yaml}")

    if args.prepare_only:
        print("[done] --prepare-only: dataset ready, stopping before training.")
        return

    # 3. train (or skip with --eval-only)
    from ultralytics import YOLO

    model = None
    if args.eval_only:
        print("[3/5] --eval-only: skipping training.")
    else:
        print(f"[3/5] Training {MODEL_NAME} (epochs={args.epochs}, imgsz={IMGSZ}, batch={BATCH}) ...")
        model = YOLO(MODEL_NAME)
        model.train(
            data=str(data_yaml),
            epochs=args.epochs,
            imgsz=IMGSZ,
            batch=BATCH,
            device=device,
            workers=WORKERS,
            seed=seed if seed is not None else 0,
            project=str(RUNS_DIR),
            name="train",
            exist_ok=True,
            verbose=True,
        )

    if model is not None and getattr(model, "trainer", None) is not None:
        train_dir = Path(model.trainer.save_dir)
    else:
        train_dir = RUNS_DIR / "train"
    best_pt = train_dir / "weights" / "best.pt"

    if not best_pt.exists():
        raise FileNotFoundError(f"Could not find {best_pt}. Train first (drop --eval-only).")

    # 4. evaluate on the held-out test set
    print("[4/5] Evaluating best weights on the held-out TEST set ...")
    best_model = YOLO(str(best_pt))
    test_metrics = best_model.val(
        data=str(data_yaml), split="test", imgsz=IMGSZ, device=device,
        project=str(RUNS_DIR), name="test_eval", exist_ok=True,
    )
    try:
        seg = test_metrics.seg
        print("TEST-SET SEGMENTATION RESULTS:")
        print(f"  mAP50     : {seg.map50:.4f}")
        print(f"  mAP50-95  : {seg.map:.4f}")
    except Exception as e:
        print(f"[warn] could not read seg metrics: {e}")

    # 5. graphics
    results_csv = train_dir / "results.csv"
    if results_csv.exists():
        plot_summary(results_csv, split, instances, RUNS_DIR / "training_summary.png")

    print("[5/5] Rendering predictions on the test set ...")
    best_model.predict(
        source=str(DATASET_DIR / "images" / "test"),
        imgsz=IMGSZ, conf=CONF_THRESH, device=device,
        save=True, save_txt=False,
        project=str(RUNS_DIR), name="test_predictions", exist_ok=True,
    )

    print("\nALL DONE.")
    print(f"  best weights     : {best_pt}")
    print(f"  training plots   : {train_dir}")
    print(f"  test eval output : {RUNS_DIR / 'test_eval'}")
    print(f"  test predictions : {RUNS_DIR / 'test_predictions'}")
    print(f"  summary figure   : {RUNS_DIR / 'training_summary.png'}")


if __name__ == "__main__":
    main()

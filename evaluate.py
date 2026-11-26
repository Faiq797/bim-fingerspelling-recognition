"""
Evaluate the trained model on the held-out test set.

Reports the two groups of measures from the proposal:
  1. Recognition quality: accuracy, precision, recall, macro-F1, confusion matrix
  2. Deployment feasibility: model size (MB), inference latency (ms), FPS (CPU)

Run (must match how you trained):
    python evaluate.py                 # ASL prototype, random split
    python evaluate.py --bim           # your own images (data/bim_raw)
    python evaluate.py --bim --signer  # BIM data, signer-independent split
"""
import argparse
import json
import time

import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

from config import MODELS_DIR, OUTPUTS_DIR
from data import load_datasets

FINAL_MODEL = MODELS_DIR / "bim_model.keras"


def _plot_confusion(cm, classes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=90, fontsize=7)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion matrix (test set)")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out = OUTPUTS_DIR / "confusion_matrix.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"Saved confusion matrix -> {out}")


def _efficiency(model):
    size_mb = FINAL_MODEL.stat().st_size / (1024 * 1024)
    dummy = np.zeros((1, model.input_shape[1], model.input_shape[2], 3), np.float32)
    for _ in range(5):                       # warm-up
        model.predict(dummy, verbose=0)
    N = 50
    t0 = time.perf_counter()
    for _ in range(N):
        model.predict(dummy, verbose=0)
    latency_ms = (time.perf_counter() - t0) / N * 1000
    fps = 1000.0 / latency_ms
    return size_mb, latency_ms, fps


def main(signer_independent: bool, bim: bool = False):
    _, _, test_ds, classes = load_datasets(signer_independent, bim)
    model = tf.keras.models.load_model(FINAL_MODEL)

    y_true, y_pred = [], []
    for xb, yb in test_ds:
        p = model.predict(xb, verbose=0)
        y_pred.extend(np.argmax(p, axis=1))
        y_true.extend(np.argmax(yb.numpy(), axis=1))
    y_true, y_pred = np.array(y_true), np.array(y_pred)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    print("\n=== Recognition quality (test set) ===")
    print(f"Accuracy       : {acc:.4f}")
    print(f"Macro precision: {prec:.4f}")
    print(f"Macro recall   : {rec:.4f}")
    print(f"Macro F1       : {macro_f1:.4f}")
    print("\nPer-class report:")
    print(classification_report(y_true, y_pred, target_names=classes,
                                zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    _plot_confusion(cm, classes)

    size_mb, latency_ms, fps = _efficiency(model)
    print("\n=== Deployment feasibility (model only, this machine) ===")
    print(f"Model size      : {size_mb:.2f} MB")
    print(f"Inference latency: {latency_ms:.2f} ms/frame")
    print(f"Throughput      : {fps:.1f} FPS")

    metrics = dict(accuracy=acc, macro_precision=prec, macro_recall=rec,
                   macro_f1=macro_f1, model_size_mb=size_mb,
                   latency_ms=latency_ms, fps=fps)
    (OUTPUTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved metrics -> {OUTPUTS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--signer", action="store_true")
    ap.add_argument("--bim", action="store_true",
                    help="evaluate on data/bim_raw/ (match how you trained)")
    args = ap.parse_args()
    main(args.signer, args.bim)

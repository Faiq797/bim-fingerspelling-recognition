"""
Full result set for the CP2 report, from the model already on disk.

Rebuilds the SAME train/val/test split used for training (seed 42, file-level,
from config.py), scores models/bim_model.keras on the held-out test split and
writes everything the report needs:

    outputs/per_class_metrics.csv   precision / recall / F1 / support per letter
    outputs/confusion_matrix.png    annotated, non-zero cells labelled
    outputs/final_metrics.json      headline numbers, efficiency, dataset summary

Nothing is trained and no model file is written.

Run:
    python report_metrics.py                 # data/bim_raw, random split
    python report_metrics.py --asl           # the ASL prototype set instead
    python report_metrics.py --model models/compare/resnet50.keras
"""
import argparse
import csv
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

from config import (ROOT, MODELS_DIR, OUTPUTS_DIR, RAW_DIR, BIM_RAW_DIR,
                    IMG_SIZE, BATCH_SIZE, SEED, VAL_SPLIT, TEST_SPLIT)
from data import load_datasets

DEFAULT_MODEL = MODELS_DIR / "bim_model.keras"
LATENCY_RUNS = 50
WARMUP_RUNS = 10


def _path(s):
    p = Path(s)
    return p if p.is_absolute() else ROOT / p


def dataset_summary(source):
    """Images per letter and the total, straight from disk."""
    counts = {}
    for d in sorted(p for p in source.iterdir() if p.is_dir()):
        counts[d.name] = len(list(d.glob("*.jpg"))) + len(list(d.glob("*.png")))
    return counts, sum(counts.values())


def measure_latency(model):
    """Average single-frame CPU latency, measured two ways.

    direct call  - model(x) is the fast path and the fair figure for the model
    predict API  - model.predict(x) adds Keras dispatch overhead per call
    """
    x = tf.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=tf.float32)

    for _ in range(WARMUP_RUNS):
        model(x, training=False)
    t0 = time.perf_counter()
    for _ in range(LATENCY_RUNS):
        model(x, training=False)
    direct_ms = (time.perf_counter() - t0) / LATENCY_RUNS * 1000

    for _ in range(3):
        model.predict(x, verbose=0)
    t0 = time.perf_counter()
    for _ in range(20):
        model.predict(x, verbose=0)
    predict_ms = (time.perf_counter() - t0) / 20 * 1000

    return direct_ms, predict_ms


def measure_mediapipe(source, n=20):
    """Average MediaPipe hand-localisation cost per frame, on real images."""
    try:
        import cv2
        from mediapipe_utils import HandCropper
    except Exception:
        return None
    frames = []
    for d in sorted(p for p in source.iterdir() if p.is_dir()):
        for f in sorted(d.glob("*.jpg"))[:2]:
            img = cv2.imread(str(f))
            if img is not None:
                frames.append(img)
        if len(frames) >= n:
            break
    if not frames:
        return None
    cropper = HandCropper(max_hands=1, static_image_mode=True)
    try:
        cropper.process(frames[0])                      # warm-up
        t0 = time.perf_counter()
        for img in frames[:n]:
            cropper.process(img)
        return (time.perf_counter() - t0) / len(frames[:n]) * 1000
    finally:
        cropper.close()


def plot_confusion(cm, classes, dest, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, fontsize=8)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(title)
    vmax = cm.max() if cm.size else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm[i, j]
            if v:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=6.5,
                        color="white" if v > vmax * 0.55 else "#17202b")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(dest, dpi=160)
    plt.close(fig)


def main(model_path, bim, signer):
    source = BIM_RAW_DIR if bim else RAW_DIR
    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}")
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    counts, total_images = dataset_summary(source)
    print(f"\n=== Dataset ({source.relative_to(ROOT)}) ===")
    per_line = "  ".join(f"{k}:{v}" for k, v in counts.items())
    print(per_line)
    print(f"letters: {len(counts)}   TOTAL images: {total_images}")

    train_ds, val_ds, test_ds, classes = load_datasets(signer, bim)
    model = tf.keras.models.load_model(model_path)
    saved = datetime.fromtimestamp(model_path.stat().st_mtime)
    print(f"\nModel: {model_path.relative_to(ROOT)}  (saved {saved:%Y-%m-%d %H:%M})")

    y_true, y_pred = [], []
    for xb, yb in test_ds:
        p = model(xb, training=False).numpy()
        y_pred.extend(np.argmax(p, axis=1))
        y_true.extend(np.argmax(yb.numpy(), axis=1))
    y_true, y_pred = np.array(y_true), np.array(y_pred)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    w_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print("\n=== Recognition quality (held-out test split) ===")
    print(f"Test images    : {len(y_true)}")
    print(f"Accuracy       : {acc:.4f}")
    print(f"Macro precision: {prec:.4f}")
    print(f"Macro recall   : {rec:.4f}")
    print(f"Macro F1       : {f1:.4f}")
    print(f"Weighted F1    : {w_f1:.4f}")

    report = classification_report(y_true, y_pred, target_names=classes,
                                   output_dict=True, zero_division=0)
    csv_path = OUTPUTS_DIR / "per_class_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["letter", "precision", "recall", "f1_score", "support"])
        for c in classes:
            r = report[c]
            w.writerow([c, f"{r['precision']:.4f}", f"{r['recall']:.4f}",
                        f"{r['f1-score']:.4f}", int(r["support"])])
        for key, label in (("macro avg", "MACRO_AVG"),
                           ("weighted avg", "WEIGHTED_AVG")):
            r = report[key]
            w.writerow([label, f"{r['precision']:.4f}", f"{r['recall']:.4f}",
                        f"{r['f1-score']:.4f}", int(r["support"])])
    print(f"\nPer-class table -> {csv_path.relative_to(ROOT)}")
    print(classification_report(y_true, y_pred, target_names=classes,
                                zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    cm_path = OUTPUTS_DIR / "confusion_matrix.png"
    plot_confusion(cm, classes, cm_path, "Confusion matrix — test set")
    print(f"Confusion matrix -> {cm_path.relative_to(ROOT)}")

    off = [(classes[i], classes[j], int(cm[i, j]))
           for i in range(len(classes)) for j in range(len(classes))
           if i != j and cm[i, j]]
    if off:
        print("Misclassifications: " +
              ", ".join(f"{t}->{p} ({n})" for t, p, n in off))
    else:
        print("Misclassifications: none")

    size_mb = model_path.stat().st_size / (1024 * 1024)
    params = int(model.count_params())
    direct_ms, predict_ms = measure_latency(model)
    mp_ms = measure_mediapipe(source)

    print("\n=== CPU inference efficiency ===")
    print(f"Model size       : {size_mb:.2f} MB")
    print(f"Parameters       : {params:,}")
    print(f"Latency          : {direct_ms:.2f} ms/frame   ({1000/direct_ms:.1f} FPS)")
    print(f"  via predict API: {predict_ms:.2f} ms/frame   ({1000/predict_ms:.1f} FPS)")
    if mp_ms:
        e2e = mp_ms + direct_ms
        print(f"MediaPipe crop   : {mp_ms:.2f} ms/frame")
        print(f"End-to-end       : {e2e:.2f} ms/frame   ({1000/e2e:.1f} FPS)")

    metrics = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "model": {
            "path": str(model_path.relative_to(ROOT)),
            "saved": saved.isoformat(timespec="seconds"),
            "size_mb": round(size_mb, 3),
            "parameters": params,
        },
        "dataset": {
            "source": str(source.relative_to(ROOT)),
            "images_per_letter": counts,
            "total_images": total_images,
            "classes": classes,
            "num_classes": len(classes),
        },
        "split": {
            "seed": SEED, "train": round(1 - VAL_SPLIT - TEST_SPLIT, 2),
            "val": VAL_SPLIT, "test": TEST_SPLIT,
            "signer_independent": signer, "batch_size": BATCH_SIZE,
            "test_images": int(len(y_true)),
        },
        "recognition": {
            "accuracy": float(acc), "macro_precision": float(prec),
            "macro_recall": float(rec), "macro_f1": float(f1),
            "weighted_f1": float(w_f1),
            "misclassifications": [{"true": t, "predicted": p, "count": n}
                                   for t, p, n in off],
        },
        "efficiency_cpu": {
            "device": platform.processor() or platform.machine(),
            "latency_ms": round(direct_ms, 3),
            "fps": round(1000 / direct_ms, 2),
            "latency_ms_predict_api": round(predict_ms, 3),
            "mediapipe_ms": round(mp_ms, 3) if mp_ms else None,
            "end_to_end_ms": round(mp_ms + direct_ms, 3) if mp_ms else None,
            "end_to_end_fps": round(1000 / (mp_ms + direct_ms), 2) if mp_ms else None,
        },
    }
    json_path = OUTPUTS_DIR / "final_metrics.json"
    json_path.write_text(json.dumps(metrics, indent=2))
    print(f"\nHeadline numbers -> {json_path.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=_path, default=DEFAULT_MODEL,
                    help="model file to score (default models/bim_model.keras)")
    ap.add_argument("--asl", action="store_true",
                    help="use data/raw instead of data/bim_raw")
    ap.add_argument("--signer", action="store_true",
                    help="signer-independent split (must match how you trained)")
    a = ap.parse_args()
    main(a.model, bim=not a.asl, signer=a.signer)

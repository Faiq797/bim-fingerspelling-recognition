"""
Backbone comparison for the CP2 report.

Trains several backbones as FEATURE EXTRACTORS on the same dataset, the same
seed-42 split and the same head, so the only variable is the backbone:

    <backbone, frozen, ImageNet> -> GlobalAveragePooling -> Dropout -> Dense(N, softmax)

Each backbone gets its OWN ImageNet preprocessing (MobileNetV2 scales to [-1,1],
ResNet50 uses caffe-style BGR mean subtraction, EfficientNet expects raw 0-255).
That is what makes the comparison fair: every net sees the images the way its
pretrained weights expect. Everything else - images, split, augmentation, head,
optimiser, epochs, early stopping - is identical.

Writes per model:
    models/compare/<name>.keras          trained weights (bim_model.keras untouched)
    outputs/confusion_matrix_<name>.png  test-set confusion matrix
and one table:
    outputs/model_comparison.csv         accuracy, macro-F1, params, size, latency

Run:
    python compare_models.py                                  # all four
    python compare_models.py --models mobilenetv2 resnet50
    python compare_models.py --epochs 10 --skip-existing
"""
import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import (mobilenet_v2, efficientnet, resnet50)
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from config import (ROOT, MODELS_DIR, OUTPUTS_DIR, IMG_SIZE, CHANNELS, DROPOUT,
                    HEAD_LR, SEED)
from data import load_datasets
from report_metrics import plot_confusion, measure_latency

tf.keras.utils.set_random_seed(SEED)

COMPARE_DIR = MODELS_DIR / "compare"
CSV_PATH = OUTPUTS_DIR / "model_comparison.csv"

# name -> (builder, preprocessing, pretty label)
BACKBONES = {
    "mobilenetv2": (tf.keras.applications.MobileNetV2,
                    mobilenet_v2.preprocess_input, "MobileNetV2"),
    "efficientnetb0": (tf.keras.applications.EfficientNetB0,
                       efficientnet.preprocess_input, "EfficientNetB0"),
    "resnet50": (tf.keras.applications.ResNet50,
                 resnet50.preprocess_input, "ResNet50"),
    "smallcnn": (None, mobilenet_v2.preprocess_input, "Small CNN (scratch)"),
}
DEFAULT_ORDER = ["mobilenetv2", "efficientnetb0", "resnet50", "smallcnn"]


def build_small_cnn(num_classes):
    """Four conv blocks, same head. The from-scratch baseline."""
    m = models.Sequential(name="small_cnn")
    m.add(layers.Input(shape=(IMG_SIZE, IMG_SIZE, CHANNELS)))
    for filters in (32, 64, 128, 128):
        m.add(layers.Conv2D(filters, 3, padding="same", use_bias=False))
        m.add(layers.BatchNormalization())
        m.add(layers.ReLU())
        m.add(layers.MaxPooling2D())
    m.add(layers.GlobalAveragePooling2D())
    m.add(layers.Dropout(DROPOUT))
    m.add(layers.Dense(num_classes, activation="softmax"))
    return m


def build(name, num_classes):
    """Same head on every backbone; pretrained weights frozen."""
    builder, _, _ = BACKBONES[name]
    if builder is None:
        return build_small_cnn(num_classes)

    base = builder(input_shape=(IMG_SIZE, IMG_SIZE, CHANNELS),
                   include_top=False, weights="imagenet")
    base.trainable = False                       # feature extraction only
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, CHANNELS))
    x = base(inputs, training=False)             # keep BatchNorm in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(DROPOUT)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs, outputs, name=f"bim_{name}")


def run_one(name, epochs, patience, bim, signer, skip_existing):
    _, preprocess, label = BACKBONES[name]
    ckpt = COMPARE_DIR / f"{name}.keras"
    print(f"\n{'=' * 64}\n{label}\n{'=' * 64}")

    train_ds, val_ds, test_ds, classes = load_datasets(signer, bim, preprocess)
    model = build(name, len(classes))

    trained_s, epochs_run = 0.0, 0
    if skip_existing and ckpt.exists():
        print(f"skip-existing: reusing {ckpt.relative_to(ROOT)}")
        model = tf.keras.models.load_model(ckpt)
    else:
        model.compile(optimizer=tf.keras.optimizers.Adam(HEAD_LR),
                      loss="categorical_crossentropy", metrics=["accuracy"])
        cbs = [
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                             restore_best_weights=True),
            tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss",
                                               save_best_only=True),
        ]
        t0 = time.perf_counter()
        hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                         callbacks=cbs)
        trained_s = time.perf_counter() - t0
        epochs_run = len(hist.history["loss"])
        # EarlyStopping only restores best weights when it fires; take the
        # checkpoint so every model is scored at its best epoch.
        if ckpt.exists():
            model = tf.keras.models.load_model(ckpt)
        print(f"trained {epochs_run} epoch(s) in {trained_s/60:.1f} min")

    y_true, y_pred = [], []
    t0 = time.perf_counter()
    for xb, yb in test_ds:
        p = model(xb, training=False).numpy()
        y_pred.extend(np.argmax(p, axis=1))
        y_true.extend(np.argmax(yb.numpy(), axis=1))
    eval_s = time.perf_counter() - t0
    y_true, y_pred = np.array(y_true), np.array(y_pred)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    cm_path = OUTPUTS_DIR / f"confusion_matrix_{name}.png"
    plot_confusion(cm, classes, cm_path, f"Confusion matrix — {label} (test set)")

    size_mb = ckpt.stat().st_size / (1024 * 1024) if ckpt.exists() else float("nan")
    latency_ms, _ = measure_latency(model)
    row = {
        "model": label,
        "key": name,
        "test_accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "parameters_total": int(model.count_params()),
        "parameters_trainable": int(sum(
            np.prod(w.shape) for w in model.trainable_weights)),
        "size_mb": round(size_mb, 2),
        "latency_ms": round(latency_ms, 2),
        "fps": round(1000 / latency_ms, 1),
        "epochs_run": epochs_run,
        "train_minutes": round(trained_s / 60, 1),
        "eval_seconds": round(eval_s, 1),
    }
    print(f"accuracy {acc:.4f} | macro-F1 {macro_f1:.4f} | "
          f"{row['parameters_total']:,} params | {size_mb:.1f} MB | "
          f"{latency_ms:.1f} ms ({row['fps']} FPS)")
    print(f"confusion matrix -> {cm_path.relative_to(ROOT)}")
    return row


def write_csv(rows):
    fields = ["model", "key", "test_accuracy", "macro_f1", "parameters_total",
              "parameters_trainable", "size_mb", "latency_ms", "fps",
              "epochs_run", "train_minutes", "eval_seconds"]
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def print_table(rows):
    hdr = ("Model", "Acc", "MacroF1", "Params", "MB", "ms", "FPS", "Epochs", "Min")
    widths = (20, 7, 8, 12, 7, 8, 7, 7, 6)
    line = "  ".join(h.ljust(w) for h, w in zip(hdr, widths))
    print("\n" + line)
    print("-" * len(line))
    for r in rows:
        cells = (r["model"], f"{r['test_accuracy']:.4f}", f"{r['macro_f1']:.4f}",
                 f"{r['parameters_total']:,}", f"{r['size_mb']:.1f}",
                 f"{r['latency_ms']:.1f}", f"{r['fps']:.1f}",
                 str(r["epochs_run"]), f"{r['train_minutes']:.1f}")
        print("  ".join(str(c).ljust(w) for c, w in zip(cells, widths)))


def main(names, epochs, patience, bim, signer, skip_existing):
    COMPARE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Comparing {len(names)} model(s): {', '.join(names)}")
    print(f"epochs={epochs}  early-stop patience={patience}  "
          f"frozen backbones, head LR={HEAD_LR}")

    rows, started = [], time.perf_counter()
    for name in names:
        rows.append(run_one(name, epochs, patience, bim, signer, skip_existing))
        write_csv(rows)                       # checkpoint after every model
        print(f"table -> {CSV_PATH.relative_to(ROOT)}")

    print_table(rows)
    best_acc = max(rows, key=lambda r: r["test_accuracy"])
    smallest = min(rows, key=lambda r: r["size_mb"])
    fastest = min(rows, key=lambda r: r["latency_ms"])
    print(f"\nhighest accuracy : {best_acc['model']} ({best_acc['test_accuracy']:.4f})")
    print(f"smallest file    : {smallest['model']} ({smallest['size_mb']:.1f} MB)")
    print(f"fastest on CPU   : {fastest['model']} ({fastest['latency_ms']:.1f} ms)")
    print(f"\ntotal wall time  : {(time.perf_counter()-started)/60:.1f} min")
    print(f"finished         : {datetime.now():%Y-%m-%d %H:%M}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT_ORDER,
                    choices=list(BACKBONES), metavar="NAME",
                    help=f"which to run (default: {' '.join(DEFAULT_ORDER)})")
    ap.add_argument("--epochs", type=int, default=8,
                    help="max epochs per model (default 8)")
    ap.add_argument("--patience", type=int, default=3,
                    help="early-stopping patience (default 3)")
    ap.add_argument("--asl", action="store_true",
                    help="use data/raw instead of data/bim_raw")
    ap.add_argument("--signer", action="store_true",
                    help="signer-independent split")
    ap.add_argument("--skip-existing", action="store_true",
                    help="reuse any model already in models/compare/")
    a = ap.parse_args()
    main(a.models, a.epochs, a.patience, not a.asl, a.signer, a.skip_existing)

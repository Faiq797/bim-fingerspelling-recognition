"""
Dataset loading, splitting and preprocessing.

Reads images from data/raw/<class_name>/*.{jpg,jpeg,png}. Class names are taken
from the sub-folder names, sorted alphabetically, and saved to
models/classes.json so training, evaluation and the live demo all agree on the
label order.

Splitting is done at the FILE level with a fixed seed into train / val / test.

  IMPORTANT for BIM later: your proposal commits to SIGNER-INDEPENDENT testing.
  When you self-collect BIM data, name files so the signer is identifiable
  (e.g. data/raw/A/signer03_012.jpg) and switch to the signer-level split
  helper (see split_by_signer below) so no signer appears in more than one set.
  For the ASL prototype a random split is fine.
"""
import json
import random
from collections import defaultdict
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from config import (RAW_DIR, MODELS_DIR, IMG_SIZE, BATCH_SIZE, SEED,
                    VAL_SPLIT, TEST_SPLIT, MAX_PER_CLASS, AUG)

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
CLASSES_JSON = MODELS_DIR / "classes.json"


# ---------------------------------------------------------------------------
# File discovery + splitting
# ---------------------------------------------------------------------------
def _list_by_class():
    classes = sorted([d.name for d in RAW_DIR.iterdir() if d.is_dir()])
    if not classes:
        raise RuntimeError(
            f"No class folders found in {RAW_DIR}. Expected data/raw/<class>/*.jpg")
    files_by_class = {}
    for c in classes:
        files = [p for p in (RAW_DIR / c).iterdir() if p.suffix.lower() in IMG_EXTS]
        files.sort()
        if MAX_PER_CLASS:
            random.Random(SEED).shuffle(files)
            files = files[:MAX_PER_CLASS]
        files_by_class[c] = files
    return classes, files_by_class


def _random_split():
    classes, files_by_class = _list_by_class()
    rng = random.Random(SEED)
    train, val, test = [], [], []
    for ci, c in enumerate(classes):
        files = files_by_class[c][:]
        rng.shuffle(files)
        n = len(files)
        n_test = int(n * TEST_SPLIT)
        n_val = int(n * VAL_SPLIT)
        test += [(f, ci) for f in files[:n_test]]
        val += [(f, ci) for f in files[n_test:n_test + n_val]]
        train += [(f, ci) for f in files[n_test + n_val:]]
    rng.shuffle(train)
    return classes, train, val, test


def split_by_signer():
    """Signer-independent split for BIM. Assumes filenames start with a signer
    id like 'signer03_...'. Whole signers are assigned to one split only."""
    classes, files_by_class = _list_by_class()
    signers = set()
    for files in files_by_class.values():
        for f in files:
            signers.add(f.stem.split("_")[0])
    signers = sorted(signers)
    rng = random.Random(SEED)
    rng.shuffle(signers)
    n = len(signers)
    n_test = max(1, int(n * TEST_SPLIT))
    n_val = max(1, int(n * VAL_SPLIT))
    test_s = set(signers[:n_test])
    val_s = set(signers[n_test:n_test + n_val])
    train, val, test = [], [], []
    for ci, c in enumerate(classes):
        for f in files_by_class[c]:
            s = f.stem.split("_")[0]
            item = (f, ci)
            (test if s in test_s else val if s in val_s else train).append(item)
    rng.shuffle(train)
    return classes, train, val, test


# ---------------------------------------------------------------------------
# tf.data pipeline
# ---------------------------------------------------------------------------
def _augmenter():
    aug_layers = [
        tf.keras.layers.RandomRotation(AUG["rotation"]),
        tf.keras.layers.RandomZoom(AUG["zoom"]),
        tf.keras.layers.RandomTranslation(AUG["translation"], AUG["translation"]),
        tf.keras.layers.RandomBrightness(AUG["brightness"], value_range=(0, 255)),
    ]
    if AUG.get("horizontal_flip"):
        aug_layers.insert(0, tf.keras.layers.RandomFlip("horizontal"))
    return tf.keras.Sequential(aug_layers, name="augment")


def _decode(path, label):
    img = tf.io.read_file(path)
    img = tf.io.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    img = tf.cast(img, tf.float32)
    return img, label


def _make_ds(items, training, num_classes):
    paths = [str(f) for f, _ in items]
    labels = [l for _, l in items]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(items), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(_decode, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        aug = _augmenter()
        ds = ds.map(lambda x, y: (aug(x, training=True), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    # MobileNetV2 preprocessing (scales pixels to the range the backbone expects)
    ds = ds.map(lambda x, y: (preprocess_input(x),
                              tf.one_hot(y, num_classes)),
                num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


def load_datasets(signer_independent: bool = False):
    """Return (train_ds, val_ds, test_ds, classes) and persist the class list."""
    classes, train, val, test = (split_by_signer() if signer_independent
                                 else _random_split())
    CLASSES_JSON.write_text(json.dumps(classes, indent=2))
    n = len(classes)
    print(f"Classes ({n}): {classes}")
    print(f"Train/Val/Test sizes: {len(train)} / {len(val)} / {len(test)}")
    return (_make_ds(train, True, n),
            _make_ds(val, False, n),
            _make_ds(test, False, n),
            classes)


def load_classes():
    return json.loads(CLASSES_JSON.read_text())

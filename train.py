"""
Two-stage transfer-learning training (matches the proposal):

  Stage 1  freeze the MobileNetV2 backbone, train only the new head
  Stage 2  unfreeze the top layers and fine-tune with a small learning rate

Uses categorical cross-entropy + Adam, early stopping on val loss, and
checkpointing of the best-validation weights.

Run:
    python train.py                 # random split (ASL prototype)
    python train.py --signer        # signer-independent split (BIM)
"""
import argparse
import json

import tensorflow as tf

from config import (MODELS_DIR, OUTPUTS_DIR, HEAD_EPOCHS, HEAD_LR,
                    FINETUNE_EPOCHS, FINETUNE_LR, FINETUNE_AT,
                    EARLY_STOP_PATIENCE, SEED)
from data import load_datasets
from model import build_model

tf.keras.utils.set_random_seed(SEED)

BEST_CKPT = MODELS_DIR / "best.keras"
FINAL_MODEL = MODELS_DIR / "bim_model.keras"


def _callbacks():
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=EARLY_STOP_PATIENCE,
            restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(
            str(BEST_CKPT), monitor="val_loss", save_best_only=True),
    ]


def main(signer_independent: bool):
    train_ds, val_ds, test_ds, classes = load_datasets(signer_independent)
    num_classes = len(classes)
    model, base = build_model(num_classes)

    # ---- Stage 1: train the head (backbone frozen) ----
    print("\n=== Stage 1: training classification head (backbone frozen) ===")
    model.compile(optimizer=tf.keras.optimizers.Adam(HEAD_LR),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    h1 = model.fit(train_ds, validation_data=val_ds,
                   epochs=HEAD_EPOCHS, callbacks=_callbacks())

    # ---- Stage 2: fine-tune top of backbone ----
    print("\n=== Stage 2: fine-tuning top layers ===")
    base.trainable = True
    for layer in base.layers[:FINETUNE_AT]:
        layer.trainable = False  # keep early (generic) layers frozen
    model.compile(optimizer=tf.keras.optimizers.Adam(FINETUNE_LR),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    h2 = model.fit(train_ds, validation_data=val_ds,
                   epochs=FINETUNE_EPOCHS, callbacks=_callbacks())

    model.save(FINAL_MODEL)
    print(f"\nSaved final model -> {FINAL_MODEL}")

    # save the training history so you can plot learning curves for the report
    history = {k: h1.history.get(k, []) + h2.history.get(k, [])
               for k in ("accuracy", "val_accuracy", "loss", "val_loss")}
    (OUTPUTS_DIR / "history.json").write_text(json.dumps(history, indent=2))
    print(f"Saved training history -> {OUTPUTS_DIR / 'history.json'}")
    print("\nNext: python evaluate.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--signer", action="store_true",
                    help="use signer-independent split (for BIM data)")
    args = ap.parse_args()
    main(args.signer)

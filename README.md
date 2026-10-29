# BIM Fingerspelling Recognition — Development

Vision-based recognition of 24 selected static BIM fingerspelling letters using
MediaPipe (hand localisation) + MobileNetV2 (transfer-learning classifier).

The code is **dataset-agnostic**: it trains on whatever class folders live in
`data/raw/`. You will prototype the whole pipeline on a public **ASL** dataset,
then swap in your **self-collected, BIM-verified** images and rerun the same
scripts. ASL is only a smoke-test — BIM is the real deliverable, so keep the two
clearly separate and do not report ASL results as BIM.

## Pipeline

    camera / image -> MediaPipe hand crop -> 224x224 RGB -> MobileNetV2
                   -> Global Average Pooling -> Dropout -> Dense(N, softmax) -> letter

## Setup

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate     macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

## Data layout

Put images in per-class folders (folder name = label):

    data/raw/A/img001.jpg
    data/raw/B/img001.jpg
    ...

**Prototype (now):** download a public ASL alphabet dataset (e.g. the Kaggle
"ASL Alphabet" set) and keep only the 24 **static** letters (A–Y, excluding
J and Z, which need motion). Drop them into `data/raw/`.

**BIM (later):** use `collect.py` (coming next) to record your own hand images
per BIM letter. Name files `signerNN_xxx.jpg` so signer-independent testing
works. Verify each letter against a proper BIM reference (e.g. MFD) before you
trust the labels — do not assume ASL and BIM handshapes are identical.

## Run order

```bash
python train.py            # trains (random split) -> models/bim_model.keras
python evaluate.py         # metrics + confusion matrix + size/latency/FPS

# once you have BIM data with signerNN_ filenames:
python train.py --signer
python evaluate.py --signer
```

Outputs (metrics.json, confusion_matrix.png, history.json) land in `outputs/`.

## Files

| file          | purpose                                                        |
|---------------|----------------------------------------------------------------|
| `config.py`   | all paths and hyperparameters (tune here)                      |
| `data.py`     | loads/splits images, augmentation, MobileNetV2 preprocessing   |
| `model.py`    | the MobileNetV2 + GAP + Dropout + Dense architecture           |
| `train.py`    | two-stage transfer learning (freeze head -> fine-tune)         |
| `evaluate.py` | test-set metrics, confusion matrix, efficiency measures        |
| `collect.py`  | webcam capture tool for building the BIM dataset (next)        |
| `app.py`      | real-time Tkinter demo (next)                                  |

## Notes tied to your proposal

- Horizontal flip augmentation is **off** — mirroring a hand can change a
  fingerspelling handshape.
- Augmentation is applied to the **training set only** (no leakage into
  val/test).
- Evaluation reports **macro** precision/recall/F1 so every letter counts
  equally, plus deployment measures (size / latency / FPS).
- Numeric hyperparameters in `config.py` are starting points — tune them and
  report the final values you actually used.

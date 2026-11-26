"""
Central configuration for the BIM fingerspelling recognition project.

Everything downstream (data loading, training, evaluation, the live demo)
reads from here, so you only change settings in one place.

The pipeline is dataset-agnostic: it reads whatever class folders live under
data/raw/. During prototyping that folder holds ASL images; later you point it
at your self-collected, BIM-verified images and rerun the exact same code.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"          # ASL prototype images: data/raw/<class>/*.jpg
BIM_RAW_DIR = DATA_DIR / "bim_raw"  # self-collected BIM images (collect.py)
MODELS_DIR = ROOT / "models"        # saved models + best checkpoint
OUTPUTS_DIR = ROOT / "outputs"      # metrics, confusion matrix, training curves

for _d in (RAW_DIR, BIM_RAW_DIR, MODELS_DIR, OUTPUTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Image / model
# ---------------------------------------------------------------------------
IMG_SIZE = 224          # MobileNetV2 input size (224 x 224 x 3), per the proposal
CHANNELS = 3

# ---------------------------------------------------------------------------
# Data splitting
# ---------------------------------------------------------------------------
SEED = 42
VAL_SPLIT = 0.15        # fraction of data for validation
TEST_SPLIT = 0.15       # fraction of data for the held-out test set
# Prototype speed control: cap images per class for a fast ASL smoke-test.
# Set to None to use every image (do this for the real BIM run).
MAX_PER_CLASS = 400

# ---------------------------------------------------------------------------
# Training hyperparameters
# These are sensible STARTING points. Tune them during experiments and report
# the FINAL chosen values in your report (as your methodology promises).
# ---------------------------------------------------------------------------
BATCH_SIZE = 32

# Stage 1: train the new classification head with the backbone frozen
HEAD_EPOCHS = 15
HEAD_LR = 1e-3

# Stage 2: fine-tune the top of the backbone with a much smaller learning rate
FINETUNE_EPOCHS = 15
FINETUNE_LR = 1e-5
FINETUNE_AT = 100       # unfreeze MobileNetV2 layers from this index onward

DROPOUT = 0.3
EARLY_STOP_PATIENCE = 5 # stop if val loss doesn't improve for this many epochs

# ---------------------------------------------------------------------------
# Data augmentation (applied to the TRAINING set only)
# NOTE: horizontal_flip is OFF on purpose. Mirroring a hand can change the
# meaning of a fingerspelling handshape, so we do not flip (per the proposal).
# ---------------------------------------------------------------------------
AUG = dict(
    rotation=0.05,          # +/- 18 degrees (fraction of a full turn: 0.05 * 360)
    zoom=0.15,              # +/- 15% scale: hand distance from the camera varies
    translation=0.12,       # +/- 12% shift: MediaPipe centres the hand, so small
    brightness=0.25,        # +/- 25%: lighting differs most between rooms/sessions
    horizontal_flip=False,
)

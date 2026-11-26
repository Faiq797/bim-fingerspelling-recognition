"""
Augmentation example figures for the report.

Takes one sample image per letter and builds a labelled side-by-side grid:

    original | rotation | zoom | brightness | shift

The variants are produced with the SAME Keras layers and the SAME ranges that
data.py uses during training (both read AUG from config.py), so the figure shows
what the model actually sees rather than a separate illustration. Horizontal flip
is deliberately absent: mirroring a hand can change which letter it is.

Each figure is written to outputs/augmentation_examples/<LETTER>_augmentation.png
at report resolution. Nothing is trained and no source image is modified.

Run:
    python augment_demo.py                          # A, L, U, V from data/bim_raw
    python augment_demo.py --letters A C M N
    python augment_demo.py --source data/raw        # the ASL prototype set
    python augment_demo.py --panel 260 --seed 7
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont

from config import ROOT, BIM_RAW_DIR, OUTPUTS_DIR, IMG_SIZE, SEED, AUG

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
OUT_DIR = OUTPUTS_DIR / "augmentation_examples"
DEFAULT_LETTERS = ["A", "L", "U", "V"]

# figure styling (white ground so the PNG drops straight into a document)
BG = (255, 255, 255)
INK = (16, 21, 28)
SUBTLE = (110, 120, 132)
RULE = (214, 220, 228)
GAP = 14
PAD = 18
LABEL_H = 30
TITLE_H = 40


def _path(s):
    """A bare path is read relative to the project root."""
    p = Path(s)
    return p if p.is_absolute() else ROOT / p


def _font(size, bold=False):
    """Segoe UI where available, otherwise PIL's default bitmap font."""
    for name in (("segoeuib.ttf", "arialbd.ttf") if bold else
                 ("segoeui.ttf", "arial.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def pick_sample(folder, rng):
    """Deterministically choose one readable image from a letter folder."""
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not files:
        return None
    return rng.choice(files)


def variants(img_u8, seed):
    """Return [(label, image), ...]: the original plus one of each transform.

    Each transform is applied on its own so the figure isolates its effect.
    Ranges and layer types mirror data.py's _augmenter().
    """
    x = tf.convert_to_tensor(img_u8, dtype=tf.float32)[tf.newaxis, ...]

    deg = AUG["rotation"] * 360.0
    steps = [
        (f"Rotation  ±{deg:.0f}°",
         tf.keras.layers.RandomRotation(AUG["rotation"], seed=seed)),
        (f"Zoom  ±{AUG['zoom'] * 100:.0f}%",
         tf.keras.layers.RandomZoom(AUG["zoom"], seed=seed + 1)),
        (f"Brightness  ±{AUG['brightness'] * 100:.0f}%",
         tf.keras.layers.RandomBrightness(AUG["brightness"],
                                          value_range=(0, 255), seed=seed + 2)),
        (f"Shift  ±{AUG['translation'] * 100:.0f}%",
         tf.keras.layers.RandomTranslation(AUG["translation"],
                                           AUG["translation"], seed=seed + 3)),
    ]

    out = [("Original", img_u8)]
    for label, layer in steps:
        y = layer(x, training=True)
        y = tf.clip_by_value(y, 0.0, 255.0)
        out.append((label, np.asarray(y[0], dtype=np.uint8)))
    return out


def build_figure(letter, src_name, panels, panel_px, scale):
    """Compose one labelled row of panels into a single PNG."""
    n = len(panels)
    w = PAD * 2 + panel_px * n + GAP * (n - 1)
    h = PAD * 2 + TITLE_H + panel_px + LABEL_H
    fig = Image.new("RGB", (w * scale, h * scale), BG)
    d = ImageDraw.Draw(fig)

    f_title = _font(19 * scale, bold=True)
    f_sub = _font(12 * scale)
    f_label = _font(13 * scale, bold=True)

    d.text((PAD * scale, PAD * scale), f"Letter {letter}", font=f_title, fill=INK)
    d.text((PAD * scale, (PAD + 23) * scale),
           f"source: {src_name}   ·   training augmentation, horizontal flip off",
           font=f_sub, fill=SUBTLE)

    top = (PAD + TITLE_H) * scale
    for i, (label, arr) in enumerate(panels):
        x = (PAD + i * (panel_px + GAP)) * scale
        tile = Image.fromarray(arr).resize((panel_px * scale, panel_px * scale),
                                           Image.LANCZOS)
        fig.paste(tile, (x, top))
        d.rectangle([x, top, x + panel_px * scale - 1, top + panel_px * scale - 1],
                    outline=RULE, width=max(1, scale))
        d.text((x, top + (panel_px + 8) * scale), label,
               font=f_label, fill=INK if i else SUBTLE)
    return fig


def main(source, out_dir, letters, panel_px, scale, seed):
    if not source.exists():
        sys.exit(f"Source folder not found: {source}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    written, missing = [], []
    for letter in letters:
        folder = source / letter
        if not folder.is_dir():
            print(f"{letter}: NO FOLDER at {folder}")
            missing.append(letter)
            continue

        src = pick_sample(folder, rng)
        if src is None:
            print(f"{letter}: no images in {folder}")
            missing.append(letter)
            continue

        with Image.open(src) as im:
            img = np.asarray(im.convert("RGB").resize((IMG_SIZE, IMG_SIZE),
                                                      Image.LANCZOS))

        panels = variants(img, seed=seed + 11 * len(written))
        fig = build_figure(letter, src.name, panels, panel_px, scale)
        dest = out_dir / f"{letter}_augmentation.png"
        fig.save(dest)
        written.append(dest)
        print(f"{letter}: {src.name}  ->  {dest.relative_to(ROOT)}  "
              f"({fig.width}x{fig.height})")

    print(f"\nCreated {len(written)} figure(s) in {out_dir}")
    for p in written:
        print(f"  {p.relative_to(ROOT)}")
    if missing:
        print(f"NOT BUILT (folder or images missing): {', '.join(missing)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=_path, default=BIM_RAW_DIR,
                    help="folder holding the per-letter sub-folders (default data/bim_raw)")
    ap.add_argument("--out", type=_path, default=OUT_DIR,
                    help="where to write the figures (default outputs/augmentation_examples)")
    ap.add_argument("--letters", nargs="+", metavar="L", default=DEFAULT_LETTERS,
                    help="letters to illustrate (default: A L U V)")
    ap.add_argument("--panel", type=int, default=224,
                    help="panel size in pixels before scaling (default 224)")
    ap.add_argument("--scale", type=int, default=2,
                    help="resolution multiplier for print (default 2)")
    ap.add_argument("--seed", type=int, default=SEED,
                    help=f"random seed for sample choice and transforms (default {SEED})")
    a = ap.parse_args()
    main(a.source, a.out, [L.upper() for L in a.letters], a.panel, a.scale, a.seed)

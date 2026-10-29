"""
Build the Letter Reference images used by the app's "Letter Reference" mode.

For each letter folder under the source directory (default data/raw/<LETTER>/):
    1. sample up to --sample images (deterministic, fixed seed)
    2. run each through MediaPipe (HandCropper) and, where a hand is found,
       score the crop's sharpness as the variance of its Laplacian
    3. save the sharpest hand crop to reference/<LETTER>.png at --size px
       (fallback: the sharpest RAW image if no hand is found in the sample)

Re-runnable: it only writes reference/<LETTER>.png, never touches the source
images, and the same inputs always pick the same picture. Point --source at your
own BIM folders later to regenerate the whole set.

Run:
    python build_reference.py                      # from data/raw
    python build_reference.py --source data/bim_raw
    python build_reference.py --letters A B C      # rebuild a few only
    python build_reference.py --skip-existing      # leave finished letters alone
"""
import argparse
import random
import sys
from pathlib import Path

import cv2

from config import ROOT, RAW_DIR, SEED
from mediapipe_utils import HandCropper

LETTERS = list("ABCDEFGHIKLMNOPQRSTUVWXY")   # 24 static letters, no J/Z
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
REF_DIR = ROOT / "reference"


def _path(s):
    """A bare path is read relative to the project root."""
    p = Path(s)
    return p if p.is_absolute() else ROOT / p


def sharpness(bgr):
    """Variance of the Laplacian — higher means crisper edges."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def pick_best(folder, cropper, sample_size):
    """Return (image, source_path, used_hand) for the sharpest usable picture."""
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not files:
        return None, None, False
    if len(files) > sample_size:
        files = random.Random(SEED).sample(files, sample_size)

    best_hand = best_raw = None          # (score, path, image)
    for path in files:
        img = cv2.imread(str(path))
        if img is None:
            continue
        raw_score = sharpness(img)
        if best_raw is None or raw_score > best_raw[0]:
            best_raw = (raw_score, path, img)
        crop, _ = cropper.crop(img)
        if crop is not None:
            crop_score = sharpness(crop)
            if best_hand is None or crop_score > best_hand[0]:
                best_hand = (crop_score, path, crop)

    if best_hand is not None:
        return best_hand[2], best_hand[1], True
    if best_raw is not None:
        return best_raw[2], best_raw[1], False
    return None, None, False


def main(source, out_dir, letters, sample_size, out_size, skip_existing):
    if not source.exists():
        sys.exit(f"Source folder not found: {source}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # static_image_mode=True: these are unrelated stills, not video frames
    cropper = HandCropper(max_hands=1, static_image_mode=True)
    no_hand, missing, written = [], [], 0

    try:
        for letter in letters:
            dest = out_dir / f"{letter}.png"
            if skip_existing and dest.exists():
                print(f"{letter}: skipped (already have {dest.name})")
                continue

            folder = source / letter
            if not folder.is_dir():
                print(f"{letter}: NO FOLDER at {folder}")
                missing.append(letter)
                continue

            img, src, used_hand = pick_best(folder, cropper, sample_size)
            if img is None:
                print(f"{letter}: no readable images in {folder}")
                missing.append(letter)
                continue

            out = cv2.resize(img, (out_size, out_size),
                             interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(dest), out)
            written += 1
            tag = "hand crop" if used_hand else "RAW IMAGE (no hand found)"
            print(f"{letter}: {src.name}  ->  {dest.name}   [{tag}]")
            if not used_hand:
                no_hand.append(letter)
    finally:
        cropper.close()

    print(f"\nWrote {written} reference image(s) to {out_dir}")
    if no_hand:
        print(f"NO HAND DETECTED (uncropped fallback used): {', '.join(no_hand)}")
        print("  -> check these by eye; re-run with a larger --sample to retry")
    if missing:
        print(f"NOT BUILT (folder or images missing): {', '.join(missing)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=_path, default=RAW_DIR,
                    help="folder holding the per-letter sub-folders (default data/raw)")
    ap.add_argument("--out", type=_path, default=REF_DIR,
                    help="where to write <LETTER>.png (default reference/)")
    ap.add_argument("--letters", nargs="+", metavar="L", default=LETTERS,
                    help="only build these letters (default: all 24)")
    ap.add_argument("--sample", type=int, default=80,
                    help="how many images to sample per letter (default 80)")
    ap.add_argument("--size", type=int, default=400,
                    help="output size in pixels, square (default 400)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="leave letters that already have a reference image")
    a = ap.parse_args()
    main(a.source, a.out, [L.upper() for L in a.letters], a.sample, a.size,
         a.skip_existing)

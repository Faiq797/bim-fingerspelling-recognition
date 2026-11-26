"""
BIM dataset capture tool.

Opens the webcam, uses MediaPipe to find your hand, and saves the cropped
224x224 hand image into data/bim_raw/<LETTER>/. Saved crops are ready to train
directly — the same cropping the model will see.

Your BIM captures stay in their OWN folder, separate from the ASL prototype
images in data/raw/. Train on them with:  python train.py --bim

Files are named  signerNN_000123.jpg  so the signer-independent split in data.py
works later. Collect each signer under a DIFFERENT --signer number.

Run:
    python collect.py --signer 1
Then, in the window:
    - type a LETTER key (a-y, no j/z) to pick the current class
    - hold SPACE to capture continuously, or press '=' to grab one frame
    - the green box shows the detected hand; "No hand" means move into view
    - press Z to quit (Z is not one of the 24 captured letters)
"""
import argparse
import cv2

from config import BIM_RAW_DIR
from mediapipe_utils import HandCropper

VALID = list("ABCDEFGHIKLMNOPQRSTUVWXY")  # 24 static letters, no J/Z


def count_existing(letter):
    d = BIM_RAW_DIR / letter
    if not d.exists():
        return 0
    return len(list(d.glob("*.jpg")))


def main(signer: int):
    cropper = HandCropper(max_hands=1)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: could not open the webcam (is another app using it?)")
        return

    current = "A"
    saved = {L: count_existing(L) for L in VALID}
    print("Keys: letter=select class | SPACE=hold to capture | '='=one shot | Z=quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror for natural movement
        crop, bbox = cropper.crop(frame)

        # overlay
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            status, colour = "Hand detected", (0, 255, 0)
        else:
            status, colour = "No hand", (0, 0, 255)
        cv2.putText(frame, f"Class: {current}   Saved: {saved[current]}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.putText(frame, status, (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
        cv2.putText(frame, f"signer {signer}  [letter]=class SPACE=capture Z=quit",
                    (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (200, 200, 200), 1)
        cv2.imshow("BIM data collection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("z"), ord("Z")):   # Z quits: it is not a captured letter
            break
        ch = chr(key).upper() if 32 < key < 127 else ""
        if ch in VALID:
            current = ch
        elif key == ord(" ") or key == ord("="):   # capture: SPACE=burst, '='=one shot
            if crop is not None:
                (BIM_RAW_DIR / current).mkdir(parents=True, exist_ok=True)
                idx = saved[current]
                fname = BIM_RAW_DIR / current / f"signer{signer:02d}_{idx:06d}.jpg"
                cv2.imwrite(str(fname), crop)
                saved[current] += 1

    cap.release()
    cropper.close()
    cv2.destroyAllWindows()
    print("\nSaved per class:")
    for L in VALID:
        print(f"  {L}: {saved[L]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--signer", type=int, required=True,
                    help="signer id number (use a different one per person)")
    main(ap.parse_args().signer)

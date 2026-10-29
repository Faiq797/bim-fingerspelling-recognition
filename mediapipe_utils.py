"""
Shared hand-localisation helper (MediaPipe).

Both collect.py (dataset capture) and app.py (live demo) use this so the hand is
found and cropped the SAME way the model saw during training. This mirrors the
proposal pipeline: MediaPipe locates and crops the hand, then MobileNetV2
classifies the cropped RGB image. MediaPipe does NOT decide the letter.

It can also DRAW the 21 hand landmarks (dots + connections) on a frame. That
drawing is visual feedback only — the classifier still works from the cropped
RGB image, not from the landmark coordinates.
"""
import cv2
import mediapipe as mp

from config import IMG_SIZE

_mp_hands = mp.solutions.hands
_mp_draw = mp.solutions.drawing_utils
_mp_styles = mp.solutions.drawing_styles


class HandResult:
    """What MediaPipe found in one frame."""
    def __init__(self, landmarks=None, bbox=None, crop=None):
        self.landmarks = landmarks   # raw MediaPipe landmark list, or None
        self.bbox = bbox             # (x1, y1, x2, y2) pixels, or None
        self.crop = crop             # 224x224 BGR hand image, or None

    @property
    def found(self):
        return self.landmarks is not None


class HandCropper:
    def __init__(self, max_hands=1, detection_conf=0.6, tracking_conf=0.5,
                 padding=0.12, static_image_mode=False):
        # static_image_mode=True for unrelated still images (no frame-to-frame
        # tracking); keep False for webcam video.
        self.hands = _mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_hands,
            min_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf,
        )
        self.padding = padding

    def process(self, frame_bgr):
        """Run MediaPipe once; return a HandResult (landmarks + bbox + crop)."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.hands.process(rgb)
        if not res.multi_hand_landmarks:
            return HandResult()
        hand_lms = res.multi_hand_landmarks[0]
        lm = hand_lms.landmark
        xs = [p.x for p in lm]
        ys = [p.y for p in lm]
        x1, x2 = min(xs) * w, max(xs) * w
        y1, y2 = min(ys) * h, max(ys) * h
        # pad a little around the hand, then make a MODEST square using the
        # SMALLER side as the base so the box stays tight on the hand and does
        # not balloon vertically into the face / background.
        bw, bh = x2 - x1, y2 - y1
        x1 -= bw * self.padding; x2 += bw * self.padding
        y1 -= bh * self.padding; y2 += bh * self.padding
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        # square side = average of the two padded dimensions (keeps it compact)
        side = ((x2 - x1) + (y2 - y1)) / 2
        x1, x2 = cx - side / 2, cx + side / 2
        y1, y2 = cy - side / 2, cy + side / 2
        # clamp to frame
        x1 = int(max(0, x1)); y1 = int(max(0, y1))
        x2 = int(min(w, x2)); y2 = int(min(h, y2))
        if x2 - x1 < 10 or y2 - y1 < 10:
            return HandResult(landmarks=hand_lms)  # found, but crop too small
        hand = frame_bgr[y1:y2, x1:x2]
        if hand.size == 0:
            return HandResult(landmarks=hand_lms)
        crop = cv2.resize(hand, (IMG_SIZE, IMG_SIZE))
        return HandResult(landmarks=hand_lms, bbox=(x1, y1, x2, y2), crop=crop)

    def draw_landmarks(self, frame_bgr, result, color_bgr=None):
        """Draw the 21 landmark dots + connections on the frame (visual only).

        color_bgr paints every dot and bone a single colour; None keeps
        MediaPipe's default multi-colour styling.
        """
        if result.landmarks is None:
            return
        if color_bgr is None:
            lm_spec = _mp_styles.get_default_hand_landmarks_style()
            conn_spec = _mp_styles.get_default_hand_connections_style()
        else:
            lm_spec = _mp_draw.DrawingSpec(color=color_bgr, thickness=-1,
                                           circle_radius=3)
            conn_spec = _mp_draw.DrawingSpec(color=color_bgr, thickness=2)
        _mp_draw.draw_landmarks(
            frame_bgr,
            result.landmarks,
            _mp_hands.HAND_CONNECTIONS,
            lm_spec,
            conn_spec,
        )

    # kept so collect.py keeps working unchanged
    def crop(self, frame_bgr):
        r = self.process(frame_bgr)
        return r.crop, r.bbox

    def close(self):
        self.hands.close()

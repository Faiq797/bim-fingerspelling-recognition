"""
Real-time BIM fingerspelling demonstration interface (CustomTkinter, dark theme).

Two modes, switched from the header:

  LIVE RECOGNITION   webcam -> MediaPipe hand crop -> MobileNetV2 -> letter
  LETTER REFERENCE   pick a letter (chip or a-y key) and see its handshape
                     picture from reference/<LETTER>.png; the webcam is paused

The live feed shows the 21 MediaPipe hand landmarks (dots + connections) drawn
over the hand in a single accent colour. This is VISUAL FEEDBACK ONLY — the
prediction is produced by MobileNetV2 from the cropped RGB hand image, not from
the landmark coordinates.

Letters are added MANUALLY, under the user's control:
    1. hold a handshape steady; the app shows the live prediction
    2. once it has been stable for ~1 second it becomes "Ready"
    3. press ENTER (or '=') to add that letter to the word
Nothing is ever added automatically. Each frame is still classified
independently, so the system stays a STATIC recogniser (per Section 2.3), and
building a word is just concatenation of confirmed letters, NOT translation.

Keys:
    ENTER or '='  add the current Ready letter
    BACKSPACE     delete the last character
    SPACE-bar     add a space            (the on-screen buttons do the same)
    ESC           clear the word
    a-y           show that letter's reference picture (no j/z)

Run:  python app.py           (reference pictures: python build_reference.py)
"""
import json
import time
from collections import deque, Counter
from datetime import datetime

import cv2
import numpy as np
import tkinter as tk
import customtkinter as ctk
import tensorflow as tf
from PIL import Image, ImageDraw, ImageTk
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from config import MODELS_DIR, ROOT
from mediapipe_utils import HandCropper

MODEL_PATH = MODELS_DIR / "bim_model.keras"
CLASSES_JSON = MODELS_DIR / "classes.json"
REF_DIR = ROOT / "reference"

# --- tunables (adjust during testing) ---
CONF_THRESHOLD = 0.50   # a prediction below this is treated as uncertain
HOLD_SECONDS = 1.0      # how long a letter must stay stable before it is "Ready"
SMOOTH_FRAMES = 5       # majority-vote prediction over this many recent frames
MIN_AGREE = 3           # ...and this many of them must agree before it counts
SHOW_LANDMARKS = True   # draw the hand skeleton (visual only)

# --- theme ---
BG = "#0E1117"          # window background (near-black)
PANEL = "#161B22"       # cards / panels
SUNKEN = "#21262D"      # progress-bar track, secondary buttons, idle chips
HOVER = "#30363D"
BORDER = "#30363D"      # idle card border
ACCENT = "#3B82F6"      # accent blue
ACCENT_HOVER = "#2563EB"
GREEN = "#22C55E"       # Ready state / high confidence
AMBER = "#F59E0B"       # holding state / medium confidence
RED = "#EF4444"         # low confidence
TEXT = "#E6EDF3"
MUTED = "#8B949E"
ACCENT_BGR = (246, 130, 59)   # ACCENT expressed as OpenCV BGR
FONT = "Segoe UI"

VIDEO_W, VIDEO_H = 800, 600   # on-screen size of the webcam card (display only)
REF_SIZE = 460                # on-screen size of a reference picture
PULSE = ("#22C55E", "#1CA54D", "#166534", "#1CA54D")   # LIVE dot pulse cycle

MODE_LIVE = "Live Recognition"
MODE_REF = "Letter Reference"


def _track(text):
    """Fake letter-spacing for uppercase section labels (Tk has no tracking)."""
    return " ".join(text)


def _rounded(pil_img, size, radius=12):
    """Round an image's corners against the panel colour."""
    pil_img = pil_img.resize((size, size), Image.LANCZOS)
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, size - 1, size - 1),
                                           radius=radius, fill=255)
    canvas = Image.new("RGB", (size, size), PANEL)
    canvas.paste(pil_img, (0, 0), mask)
    return canvas


class App:
    def __init__(self, root):
        self.root = root
        root.title("BIM Fingerspelling Recognition")
        root.geometry("1240x900")
        root.resizable(False, False)
        root.configure(fg_color=BG)

        self.model = tf.keras.models.load_model(MODEL_PATH)
        print(f"Loaded model: {MODEL_PATH.name} (saved "
              f"{datetime.fromtimestamp(MODEL_PATH.stat().st_mtime):%Y-%m-%d %H:%M})")
        self.classes = json.loads(CLASSES_JSON.read_text())
        self.cropper = HandCropper(max_hands=1)
        self.cap = cv2.VideoCapture(0)

        self.history = deque(maxlen=SMOOTH_FRAMES)  # recent raw predictions
        self.candidate = None        # letter currently being held
        self.candidate_since = 0.0   # when the candidate first appeared
        self.ready = False           # candidate held long enough to confirm
        self.word = ""

        # display-only state
        self.mode = MODE_LIVE
        self.ref_letter = self.classes[0]
        self._ref_cache = {}
        self._fps = 0.0
        self._last_frame_t = time.time()
        self._fps_shown_t = 0.0
        self._pulse_i = 0
        self._active_chip = None

        # rounded-corner mask for the video, built once
        self._mask = Image.new("L", (VIDEO_W, VIDEO_H), 0)
        ImageDraw.Draw(self._mask).rounded_rectangle(
            (0, 0, VIDEO_W - 1, VIDEO_H - 1), radius=12, fill=255)
        self._video_bg = Image.new("RGB", (VIDEO_W, VIDEO_H), PANEL)

        # --- fonts ---
        f_title = ctk.CTkFont(FONT, 21, weight="bold")
        f_seg = ctk.CTkFont(FONT, 12, weight="bold")
        f_live = ctk.CTkFont(FONT, 13, weight="bold")
        f_fps = ctk.CTkFont(FONT, 12, weight="bold")
        f_caption = ctk.CTkFont(FONT, 10, weight="bold")
        f_letter = ctk.CTkFont(FONT, 140, weight="bold")
        f_pct = ctk.CTkFont(FONT, 30, weight="bold")
        f_pill = ctk.CTkFont(FONT, 13, weight="bold")
        f_word = ctk.CTkFont(FONT, 26, weight="bold")
        f_btn = ctk.CTkFont(FONT, 13, weight="bold")
        f_chip = ctk.CTkFont(FONT, 11, weight="bold")
        f_foot = ctk.CTkFont(FONT, 12)
        f_ref_cap = ctk.CTkFont(FONT, 24, weight="bold")

        root.grid_columnconfigure(0, weight=1)
        root.grid_rowconfigure(2, weight=1)

        # ------------------------------------------------------------------
        # header bar + accent divider
        # ------------------------------------------------------------------
        header = ctk.CTkFrame(root, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=20, pady=(16, 8))
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(header, text="BIM Fingerspelling Recognition",
                     font=f_title, text_color=TEXT, anchor="w"
                     ).grid(row=0, column=0, sticky="w")
        self.mode_btn = ctk.CTkSegmentedButton(
            header, values=[MODE_LIVE, MODE_REF], command=self._on_mode,
            font=f_seg, height=34, corner_radius=10, border_width=2,
            fg_color=SUNKEN, unselected_color=SUNKEN, unselected_hover_color=HOVER,
            selected_color=ACCENT, selected_hover_color=ACCENT_HOVER,
            text_color=TEXT)
        self.mode_btn.set(MODE_LIVE)
        self.mode_btn.grid(row=0, column=1, padx=(16, 18))
        self.fps_lbl = ctk.CTkLabel(header, text="-- FPS", font=f_fps,
                                    text_color=MUTED, anchor="e")
        self.fps_lbl.grid(row=0, column=2, sticky="e", padx=(0, 14))
        self.live_lbl = ctk.CTkLabel(header, text="●  LIVE", font=f_live,
                                     text_color=GREEN, anchor="e")
        self.live_lbl.grid(row=0, column=3, sticky="e")

        ctk.CTkFrame(root, height=2, corner_radius=1, fg_color=ACCENT
                     ).grid(row=1, column=0, sticky="ew", padx=20, pady=(0, 16))

        # ------------------------------------------------------------------
        # body: big left card (webcam OR reference) + info panel (right)
        # ------------------------------------------------------------------
        body = ctk.CTkFrame(root, fg_color="transparent")
        body.grid(row=2, column=0, sticky="nsew", padx=20, pady=(0, 10))
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(0, weight=1)

        self.stage = ctk.CTkFrame(body, fg_color=PANEL, corner_radius=16,
                                  border_width=1, border_color=ACCENT,
                                  width=VIDEO_W + 24, height=VIDEO_H + 24)
        self.stage.grid(row=0, column=0, sticky="n", padx=(0, 16))
        self.stage.grid_propagate(False)

        # live view
        self.video = tk.Label(self.stage, bg=PANEL, bd=0, highlightthickness=0)
        self.video.place(relx=0.5, rely=0.5, anchor="center")

        # reference view (hidden until the mode is switched)
        self.ref_panel = ctk.CTkFrame(self.stage, fg_color=PANEL,
                                      corner_radius=12)
        self.ref_caption = ctk.CTkLabel(self.ref_panel, text="Letter A",
                                        font=f_ref_cap, text_color=TEXT)
        self.ref_caption.pack(pady=(26, 14))
        self.ref_img = tk.Label(self.ref_panel, bg=PANEL, bd=0,
                                highlightthickness=0)
        self.ref_note = ctk.CTkLabel(
            self.ref_panel,
            text="No reference image yet — run build_reference.py",
            font=f_foot, text_color=MUTED, wraplength=VIDEO_W - 120)

        side = ctk.CTkFrame(body, fg_color="transparent", width=360)
        side.grid(row=0, column=1, sticky="nsew")
        side.grid_propagate(False)

        # --- predicted-letter tile (the centrepiece) ---
        self.letter_tile = ctk.CTkFrame(side, fg_color=PANEL, corner_radius=12,
                                        height=232, border_width=2,
                                        border_color=BORDER)
        self.letter_tile.pack(fill="x")
        self.letter_tile.pack_propagate(False)
        ctk.CTkLabel(self.letter_tile, text=_track("PREDICTED LETTER"),
                     font=f_caption, text_color=MUTED).pack(pady=(12, 0))
        self.pred_var = tk.StringVar(value="—")
        ctk.CTkLabel(self.letter_tile, textvariable=self.pred_var, font=f_letter,
                     text_color=ACCENT).pack(expand=True, pady=(0, 10))

        # --- confidence ---
        conf_card = ctk.CTkFrame(side, fg_color=PANEL, corner_radius=12)
        conf_card.pack(fill="x", pady=(10, 0))
        ctk.CTkLabel(conf_card, text=_track("CONFIDENCE"), font=f_caption,
                     text_color=MUTED, anchor="w"
                     ).pack(fill="x", padx=18, pady=(10, 0))
        self.conf_var = tk.StringVar(value="--")
        self.conf_num = ctk.CTkLabel(conf_card, textvariable=self.conf_var,
                                     font=f_pct, text_color=MUTED, anchor="w")
        self.conf_num.pack(fill="x", padx=18, pady=(0, 2))
        self.conf_bar = ctk.CTkProgressBar(conf_card, height=10, corner_radius=5,
                                           fg_color=SUNKEN, progress_color=ACCENT)
        self.conf_bar.set(0)
        self.conf_bar.pack(fill="x", padx=18, pady=(0, 12))

        # --- status pill ---
        self.status_var = tk.StringVar(value="Show a hand")
        self.status_pill = ctk.CTkLabel(side, textvariable=self.status_var,
                                        font=f_pill, height=32, corner_radius=16,
                                        fg_color=SUNKEN, text_color=MUTED)
        self.status_pill.pack(fill="x", pady=(10, 0))

        # --- word card ---
        word_card = ctk.CTkFrame(side, fg_color=PANEL, corner_radius=12, height=88)
        word_card.pack(fill="x", pady=(10, 0))
        word_card.pack_propagate(False)
        ctk.CTkLabel(word_card, text=_track("WORD"), font=f_caption,
                     text_color=MUTED, anchor="w"
                     ).pack(fill="x", padx=18, pady=(10, 2))
        self.word_var = tk.StringVar(value="")
        ctk.CTkLabel(word_card, textvariable=self.word_var, font=f_word,
                     text_color=ACCENT, anchor="w", wraplength=310
                     ).pack(fill="both", expand=True, padx=18, pady=(0, 10))

        # --- buttons ---
        ctk.CTkButton(side, text="Add letter  (Enter)", command=self.confirm,
                      font=f_btn, height=40, corner_radius=12,
                      fg_color=ACCENT, hover_color=ACCENT_HOVER,
                      text_color="#FFFFFF").pack(fill="x", pady=(10, 0))
        row = ctk.CTkFrame(side, fg_color="transparent")
        row.pack(fill="x", pady=(8, 0))
        for i, (label, cmd) in enumerate((("Space", self.add_space),
                                          ("Backspace", self.backspace),
                                          ("Clear", self.clear))):
            row.grid_columnconfigure(i, weight=1)
            ctk.CTkButton(row, text=label, command=cmd, font=f_btn, height=36,
                          corner_radius=12, fg_color=SUNKEN, hover_color=HOVER,
                          text_color=TEXT).grid(row=0, column=i, sticky="ew",
                                                padx=(0 if i == 0 else 8, 0))

        # --- supported-letters chips (clickable) ---
        chips_card = ctk.CTkFrame(side, fg_color=PANEL, corner_radius=12)
        chips_card.pack(fill="x", pady=(10, 0))
        ctk.CTkLabel(chips_card, text=_track("SUPPORTED LETTERS"), font=f_caption,
                     text_color=MUTED, anchor="w"
                     ).pack(fill="x", padx=18, pady=(10, 6))
        grid = ctk.CTkFrame(chips_card, fg_color="transparent")
        grid.pack(fill="x", padx=12, pady=(0, 10))
        self.chips = {}
        cols = 8
        for i in range(cols):
            grid.grid_columnconfigure(i, weight=1, uniform="chip")
        for i, letter in enumerate(self.classes):
            chip = ctk.CTkLabel(grid, text=letter, font=f_chip, width=1,
                                height=22, corner_radius=6,
                                fg_color=SUNKEN, text_color=MUTED,
                                cursor="hand2")
            chip.grid(row=i // cols, column=i % cols, padx=2, pady=1, sticky="ew")
            chip.bind("<Button-1>", lambda e, L=letter: self.show_reference(L))
            self.chips[letter] = chip

        # ------------------------------------------------------------------
        # footer hint
        # ------------------------------------------------------------------
        self.foot_var = tk.StringVar(
            value="Hold a sign for about a second, then press Enter to add the "
                  "letter.")
        ctk.CTkLabel(root, textvariable=self.foot_var, font=f_foot,
                     text_color=MUTED).grid(row=3, column=0, pady=(0, 14))

        # keyboard controls
        root.bind("<Return>", lambda e: self.confirm())
        root.bind("=",        lambda e: self.confirm())
        root.bind("<BackSpace>", lambda e: self.backspace())
        root.bind("<space>",  lambda e: self.add_space())
        root.bind("<Escape>", lambda e: self.clear())
        for letter in self.classes:                 # a-y -> reference picture
            root.bind(f"<KeyPress-{letter.lower()}>",
                      lambda e, L=letter: self.show_reference(L))
            root.bind(f"<KeyPress-{letter}>",
                      lambda e, L=letter: self.show_reference(L))

        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._pulse()
        self.update()

    # --- word editing ---
    def add_space(self): self.word += " "; self.word_var.set(self.word)
    def backspace(self): self.word = self.word[:-1]; self.word_var.set(self.word)
    def clear(self): self.word = ""; self.word_var.set(self.word)

    def confirm(self):
        """Add the current letter — only if it has been held long enough."""
        if self.ready and self.candidate is not None:
            self.word += self.candidate
            self.word_var.set(self.word)
            # force the user to re-hold before the same letter can be added again
            self.candidate_since = time.time()
            self.ready = False
            self._set_status(f"Added '{self.candidate}'", GREEN)

    def predict(self, crop_bgr):
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype("float32")
        x = preprocess_input(np.expand_dims(rgb, 0))
        probs = self.model.predict(x, verbose=0)[0]
        i = int(np.argmax(probs))
        return self.classes[i], float(probs[i])

    def update(self):
        if self.mode != MODE_LIVE:          # reference mode: webcam paused
            self.root.after(60, self.update)
            return

        ok, frame = self.cap.read()
        if ok:
            frame = cv2.flip(frame, 1)
            result = self.cropper.process(frame)
            if SHOW_LANDMARKS:
                self.cropper.draw_landmarks(frame, result, color_bgr=ACCENT_BGR)

            if not result.found or result.crop is None:
                self._reset_candidate("No hand detected")
                self.pred_var.set("—")
                self.conf_var.set("--")
                self.conf_bar.set(0)
                self.conf_num.configure(text_color=MUTED)
                self._highlight_chip(None)
            else:
                letter, conf = self.predict(result.crop)
                x1, y1, x2, y2 = result.bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), ACCENT_BGR, 2)
                self.history.append(letter if conf >= CONF_THRESHOLD else None)
                self._update_candidate(letter, conf)

            self._show_frame(frame)
            self._tick_fps()

        self.root.after(10, self.update)

    # ------------------------------------------------------------------
    # mode switching + letter reference (display only)
    # ------------------------------------------------------------------
    def _on_mode(self, value):
        if value == MODE_REF:
            self.show_reference(self.ref_letter)
        else:
            self._enter_live()

    def show_reference(self, letter):
        """Select a letter and show its picture, switching mode if needed."""
        if letter not in self.chips:
            return
        self.ref_letter = letter
        if self.mode != MODE_REF:
            self.mode = MODE_REF
            self.mode_btn.set(MODE_REF)
            self.video.place_forget()
            self.ref_panel.place(relx=0.5, rely=0.5, anchor="center",
                                 relwidth=1.0, relheight=1.0)
            # park the live readouts so nothing stale can be confirmed
            self._reset_candidate("Reference mode")
            self.pred_var.set("—")
            self.conf_var.set("--")
            self.conf_bar.set(0)
            self.conf_num.configure(text_color=MUTED)
            self.fps_lbl.configure(text="paused")
            self.foot_var.set("Click a chip or press a letter key (a-y) to see "
                              "its handshape.")
        self._paint_reference()
        self._highlight_chip(letter)

    def _enter_live(self):
        self.mode = MODE_LIVE
        self.ref_panel.place_forget()
        self.video.place(relx=0.5, rely=0.5, anchor="center")
        self._reset_candidate("Show a hand")
        self._highlight_chip(None)
        self.foot_var.set("Hold a sign for about a second, then press Enter to "
                          "add the letter.")

    def _paint_reference(self):
        letter = self.ref_letter
        self.ref_caption.configure(text=f"Letter {letter}")
        img = self._ref_image(letter)
        if img is None:
            self.ref_img.pack_forget()
            self.ref_note.pack(expand=True, pady=(0, 40))
        else:
            self.ref_note.pack_forget()
            self.ref_img.configure(image=img)
            self.ref_img.imgtk = img
            self.ref_img.pack(expand=True, pady=(0, 30))

    def _ref_image(self, letter):
        """Rounded PhotoImage for a letter, or None when the file is missing."""
        if letter in self._ref_cache:
            return self._ref_cache[letter]
        path = REF_DIR / f"{letter}.png"
        if not path.exists():
            return None                      # not cached: picked up on re-run
        with Image.open(path) as src:
            canvas = _rounded(src.convert("RGB"), REF_SIZE)
        img = ImageTk.PhotoImage(canvas)
        self._ref_cache[letter] = img
        return img

    # ------------------------------------------------------------------
    # presentation helpers (display only — no effect on recognition)
    # ------------------------------------------------------------------
    def _show_frame(self, frame_bgr):
        """Scale to the card, round the corners, and paint it."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (VIDEO_W, VIDEO_H), interpolation=cv2.INTER_LINEAR)
        canvas = self._video_bg.copy()
        canvas.paste(Image.fromarray(rgb), (0, 0), self._mask)
        imgtk = ImageTk.PhotoImage(canvas)
        self.video.imgtk = imgtk
        self.video.configure(image=imgtk)

    def _tick_fps(self):
        now = time.time()
        dt = now - self._last_frame_t
        self._last_frame_t = now
        if dt > 0:
            inst = 1.0 / dt
            self._fps = inst if self._fps == 0 else self._fps * 0.9 + inst * 0.1
        if now - self._fps_shown_t >= 0.5:
            self._fps_shown_t = now
            self.fps_lbl.configure(text=f"{self._fps:.0f} FPS")

    def _pulse(self):
        if self.mode == MODE_LIVE:
            self.live_lbl.configure(text="●  LIVE",
                                    text_color=PULSE[self._pulse_i % len(PULSE)])
            self._pulse_i += 1
        else:
            self.live_lbl.configure(text="●  PAUSED", text_color=AMBER)
        self.root.after(450, self._pulse)

    def _highlight_chip(self, letter):
        if letter == self._active_chip:
            return
        if self._active_chip in self.chips:
            self.chips[self._active_chip].configure(fg_color=SUNKEN,
                                                    text_color=MUTED)
        if letter in self.chips:
            self.chips[letter].configure(fg_color=ACCENT, text_color="#FFFFFF")
        self._active_chip = letter

    def _set_status(self, text, colour):
        """Status pill + letter-tile border colour."""
        self.status_var.set(text)
        if colour == MUTED:
            self.status_pill.configure(fg_color=SUNKEN, text_color=MUTED)
            self.letter_tile.configure(border_color=BORDER, border_width=2)
        else:
            self.status_pill.configure(fg_color=colour, text_color=BG)
            self.letter_tile.configure(border_color=colour, border_width=3)

    def _conf_colour(self, conf):
        return RED if conf < 0.50 else AMBER if conf < 0.80 else GREEN

    def _reset_candidate(self, status):
        self.history.clear()
        self.candidate = None
        self.ready = False
        self._set_status(status, MUTED)

    def _update_candidate(self, letter, conf):
        self.pred_var.set(letter)
        self.conf_var.set(f"{conf*100:.0f}%")
        self.conf_bar.set(conf)
        colour = self._conf_colour(conf)
        self.conf_bar.configure(progress_color=colour)
        self.conf_num.configure(text_color=colour)
        self._highlight_chip(letter)

        # smoothed prediction = majority vote over recent confident frames,
        # accepted only when at least MIN_AGREE of the last SMOOTH_FRAMES agree
        votes = [p for p in self.history if p is not None]
        smooth = None
        if votes:
            top, count = Counter(votes).most_common(1)[0]
            if count >= MIN_AGREE:
                smooth = top

        now = time.time()
        if smooth is None:
            self.candidate = None
            self.ready = False
            if conf >= CONF_THRESHOLD:
                self._set_status("Hold steadier…", AMBER)
            else:
                self._set_status(f"Low confidence ({conf*100:.0f}%)", AMBER)
            return

        if smooth != self.candidate:
            self.candidate = smooth
            self.candidate_since = now
            self.ready = False

        held = now - self.candidate_since
        if held >= HOLD_SECONDS:
            self.ready = True
            self._set_status("Ready — press Enter", GREEN)
        else:
            self.ready = False
            pct = int(min(1.0, held / HOLD_SECONDS) * 100)
            self._set_status(f"Holding '{self.candidate}'… {pct}%", AMBER)

    def on_close(self):
        self.cap.release()
        self.cropper.close()
        self.root.destroy()


if __name__ == "__main__":
    if not MODEL_PATH.exists():
        raise SystemExit("No trained model found. Run train.py first.")
    ctk.set_appearance_mode("dark")
    root = ctk.CTk()
    App(root)
    root.mainloop()

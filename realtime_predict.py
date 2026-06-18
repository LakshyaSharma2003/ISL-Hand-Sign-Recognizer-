import cv2
import mediapipe as mp
import numpy as np
import os
from tensorflow.keras.models import load_model

# ---------------- LOAD MODEL ----------------
MODEL_PATH = "isl_alphabet_model.h5"
DATASET_DIR = "Data"

model = load_model(MODEL_PATH)
labels = sorted(os.listdir(DATASET_DIR))

mean = np.load("mean.npy")
std = np.load("std.npy")
# -------------------------------------------

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(1)

# ---------------- STATE ----------------
sentence = ""
current_letter = ""
confidence = 0.0
CONFIDENCE_THRESHOLD = 0.85
# --------------------------------------

# ---------------- COLORS ----------------
BG_PANEL = (18, 18, 18)
CARD = (28, 28, 28)
ACCENT = (0, 200, 255)
SUCCESS = (0, 255, 140)
TEXT = (240, 240, 240)
MUTED = (160, 160, 160)
BORDER = (60, 60, 60)
# ---------------------------------------

def glass_panel(frame, x1, y1, x2, y2, alpha=0.8):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), BG_PANEL, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), BORDER, 1)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    # ================= HAND PROCESSING =================
    if result.multi_hand_landmarks:
        left, right = [], []

        for idx, hl in enumerate(result.multi_hand_landmarks):
            mp_drawing.draw_landmarks(
                frame,
                hl,
                mp_hands.HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style()
            )

            handed = result.multi_handedness[idx].classification[0].label
            coords = []
            for lm in hl.landmark:
                coords.extend([lm.x, lm.y, lm.z])

            if handed == "Left":
                left = coords
            else:
                right = coords

        if not left:
            left = [0.0] * 63
        if not right:
            right = [0.0] * 63

        feature = np.array(left + right, dtype=np.float32)
        feature = (feature - mean) / std

        pred = model.predict(feature.reshape(1, -1), verbose=0)
        confidence = float(np.max(pred))
        detected = labels[np.argmax(pred)]

        if confidence > CONFIDENCE_THRESHOLD:
            current_letter = detected
    # ===================================================

    # ================= HEADER =================
    glass_panel(frame, 10, 10, w - 10, 70)
    cv2.putText(frame, "ISL Alphabet Recognition",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                ACCENT,
                3)
    # ==========================================

    # ================= PREDICTION CARD =================
    glass_panel(frame, 20, 90, 260, 220)

    cv2.putText(frame, "Prediction",
                (40, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                MUTED,
                2)

    cv2.putText(frame, current_letter,
                (90, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                3,
                SUCCESS,
                6)

    cv2.putText(frame, f"{confidence:.2f}",
                (90, 210),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                ACCENT,
                2)
    # ===================================================

    # ================= SENTENCE EDITOR =================
    glass_panel(frame, 10, h - 160, w - 10, h - 20)

    cv2.putText(frame, "Sentence Editor",
                (30, h - 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                ACCENT,
                2)

    # Multi-line text support
    y_offset = h - 90
    for line in sentence.split("\n")[-2:]:
        cv2.putText(frame, line,
                    (30, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.1,
                    TEXT,
                    2)
        y_offset += 35
    # ===================================================

    # ================= CONTROLS =================
    cv2.putText(
        frame,
        "SPACE:Add  TAB:Space  BACKSPACE:Delete  C:Clear  ENTER:New Line  ESC:Exit",
        (30, h - 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        MUTED,
        2
    )
    # ===========================================

    cv2.imshow("ISL Sign Language System", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == 32:          # SPACE
        sentence += current_letter
    elif key == 9:         # TAB
        sentence += " "
    elif key == 8:         # BACKSPACE
        sentence = sentence[:-1]
    elif key == ord('c'):  # CLEAR
        sentence = ""
    elif key == 13:        # ENTER
        sentence += "\n"
    elif key == 27:
        break

cap.release()
cv2.destroyAllWindows()

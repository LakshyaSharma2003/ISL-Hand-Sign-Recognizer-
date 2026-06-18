import cv2
import mediapipe as mp
import numpy as np
import os

ALPHABET = "W"        # CHANGE A → Z
SAMPLES = 1000
DATASET_DIR = "Data"

# ---------- Save path ----------
save_dir = os.path.join(DATASET_DIR, ALPHABET)
os.makedirs(save_dir, exist_ok=True)
save_path = os.path.join(save_dir, "data.npy")
print("[INFO] Saving to:", os.path.abspath(save_path))
# ------------------------------

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(1)

data = []
collecting = False

print("[INFO] Press X to START / STOP collecting")
print("[INFO] Press ESC to exit")

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    # -------- Draw landmarks --------
    if result.multi_hand_landmarks:
        for hl in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hl,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )
    # -------------------------------

    if collecting and result.multi_hand_landmarks:
        left_hand = []
        right_hand = []

        for idx, hand_landmarks in enumerate(result.multi_hand_landmarks):
            handedness = result.multi_handedness[idx].classification[0].label

            coords = []
            for lm in hand_landmarks.landmark:
                coords.extend([lm.x, lm.y, lm.z])

            if handedness == "Left":
                left_hand = coords
            else:
                right_hand = coords

        # Pad missing hand
        if not left_hand:
            left_hand = [0.0] * 63
        if not right_hand:
            right_hand = [0.0] * 63

        feature_vector = left_hand + right_hand

        if len(feature_vector) == 126 and len(data) < SAMPLES:
            data.append(feature_vector)

    status = "COLLECTING" if collecting else "PAUSED"

    cv2.putText(frame, f"Letter: {ALPHABET}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)
    cv2.putText(frame, f"Status: {status}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0,255,0) if collecting else (0,0,255), 2)
    cv2.putText(frame, f"Samples: {len(data)}/{SAMPLES}", (10,110),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    cv2.imshow("ISL Data Collection", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('x'):
        collecting = not collecting
    if key == 27 or len(data) >= SAMPLES:
        break

cap.release()
cv2.destroyAllWindows()

np.save(save_path, np.array(data, dtype=np.float32))
print("[SUCCESS] Saved", len(data), "samples")

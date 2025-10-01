import cv2
import mediapipe as mp
import numpy as np
from spatialmath import SE3
from roboticstoolbox import models
import pandas as pd
from pathlib import Path
import datetime

# === Inicialización ===
print("🦾 Loading YuMi model...")
yumi = models.URDF.YuMi()
for i, link in enumerate(yumi.links):
    print(f"Link {i}: {link.name}")

q_global = yumi.qr

left_arm = yumi.ets(end='gripper_l_base')
right_arm = yumi.ets(end='gripper_r_base')

right_indices = right_arm.jindices
left_indices = left_arm.jindices

print("left_indices:", left_arm.jindices)
print("right_indices:", right_arm.jindices)
print("len(q_global):", len(q_global))

# === MediaPipe ===
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=2,
                       min_detection_confidence=0.7,
                       min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# === Estado de grippers ===
gripper_r_open = True
gripper_l_open = True

# === Inicialización de CSV ===
csv_path = Path("snapshots.csv")
if not csv_path.exists():
    with open(csv_path, "w") as f:
        headers = ['timestamp'] + \
                  [f'q{i}' for i in range(len(q_global))] + \
                  ['gripper_r', 'gripper_l'] + \
                  ['x_r', 'y_r', 'z_r'] + \
                  ['x_l', 'y_l', 'z_l']
        f.write(",".join(headers) + "\n")

# === Cámara ===
cap = cv2.VideoCapture(0)
flip_horizontal = True

print("📷 Snapshot mode. Press 'S' to update robot. 'Q' = quit. 'E' = emergency stop.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("❌ Error al capturar imagen")
        break

    if flip_horizontal:
        frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    right_T = None
    left_T = None

    if result.multi_hand_landmarks:
        for hand_landmarks, hand_info in zip(result.multi_hand_landmarks, result.multi_handedness):
            hand_label = hand_info.classification[0].label
            wrist = hand_landmarks.landmark[0]
            cx, cy = int(wrist.x * w), int(wrist.y * h)

            # Coordenadas normalizadas como posición deseada
            x = (wrist.x - 0.5) * 0.6
            y = (0.5 - wrist.y) * 0.6
            z = 0.1

            T = SE3(x, y, z)

            if hand_label == "Right":
                right_T = T
            else:
                left_T = T

            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        print("👋 Bye!")
        break

    elif key == ord('e'):
        print("🛑 Emergency stop!")
        break

    elif key == ord('s'):
        print("📸 Snapshot — actualizando ambos brazos")

        # === Brazo derecho ===
        if right_T:
            try:
                q0_right = np.zeros(right_arm.n)  # también de 7 ceros
                solR = right_arm.ikine_LM(right_T, q0=q0_right, mask=[1, 1, 1, 0, 0, 0])
                if solR.success:
                    q_global[right_indices] = solR.q
                else:
                    print("⚠️ IK error brazo derecho")
            except Exception as e:
                print("⚠️ IK error brazo derecho:", e)

        # === Brazo izquierdo ===
        if left_T:
            try:
                q0_left = np.zeros(left_arm.n)  # usa 7 ceros para evitar error de índices
                solL = left_arm.ikine_LM(left_T, q0=q0_left, mask=[1, 1, 1, 0, 0, 0])
                if solL.success:
                    q_global[left_indices] = solL.q
                else:
                    print("⚠️ IK error brazo izquierdo")
            except Exception as e:
                print("⚠️ IK error brazo izquierdo:", e)

        # === Coordenadas de efectores finales ===
        poseR = yumi.fkine(q_global, end='gripper_r_finger_r').t
        poseL = yumi.fkine(q_global, end='gripper_l_finger_l').t

        # === Guardar snapshot ===
        row = [datetime.datetime.now().isoformat()] + \
              list(q_global) + \
              [int(gripper_r_open), int(gripper_l_open)] + \
              list(poseR) + list(poseL)

        with open(csv_path, "a") as f:
            f.write(",".join(map(str, row)) + "\n")

        print("💾 Snapshot guardado")

    cv2.imshow("YuMi Dual Arm Control", frame)

cap.release()
cv2.destroyAllWindows()

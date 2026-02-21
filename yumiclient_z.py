import cv2
import socket
import json
import time
import numpy as np
import mediapipe as mp
from ultralytics import YOLO

# ============================================================
# CONFIG
# ============================================================
CAMERA_ID = 0
FLIP = True
CONF_THRESH = 0.5

SERVER_IP = "192.168.1.10"
SERVER_PORT = 9999

GRID_STEP_CM = 1.0   # tamaño real del cuadro del mat

# ============================================================
# YOLO
# ============================================================
model = YOLO("models/best.pt")

# ============================================================
# MEDIAPIPE
# ============================================================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3,
)
mp_draw = mp.solutions.drawing_utils

# ============================================================
# UDP
# ============================================================
def connect_udp():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    print(f"📡 Enviando a {SERVER_IP}:{SERVER_PORT}")
    return sock

# ============================================================
# AUTO-CALIBRACIÓN (MISMA LÓGICA QUE EL SERVIDOR)
# ============================================================
def _cluster_rhos(rhos, tol=5.0):
    if not rhos:
        return []
    rhos = sorted(rhos)
    clusters = [[rhos[0]]]
    for r in rhos[1:]:
        if abs(r - clusters[-1][-1]) < tol:
            clusters[-1].append(r)
        else:
            clusters.append([r])
    return [float(np.mean(c)) for c in clusters]

def build_auto_calib_from_frame(frame, grid_step_cm=1.0, flip_y=False, flip_x=False):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    cv2.imshow("Calib frame", frame)
    cv2.waitKey(0)

    lines = cv2.HoughLines(edges, 1, np.pi / 180, 110)
    if lines is None:
        raise RuntimeError("No se detectaron líneas del mat")

    vertical_rhos = []
    horizontal_rhos = []

    for l in lines:
        rho, theta = l[0]
        if abs(theta) < np.deg2rad(10) or abs(theta - np.pi) < np.deg2rad(10):
            vertical_rhos.append(rho)
        elif abs(theta - np.pi / 2) < np.deg2rad(10):
            horizontal_rhos.append(rho)

    vertical = _cluster_rhos(vertical_rhos)
    horizontal = _cluster_rhos(horizontal_rhos)

    if len(vertical) < 2 or len(horizontal) < 2:
        raise RuntimeError("No hay suficiente cuadrícula para calibrar")

    vertical = sorted(vertical)
    horizontal = sorted(horizontal)

    px_per_step_x = float(np.mean(np.diff(vertical)))
    px_per_step_y = float(np.mean(np.diff(horizontal)))

    px_per_cm_x = px_per_step_x / grid_step_cm
    px_per_cm_y = px_per_step_y / grid_step_cm

    origin_x = vertical[0]
    origin_y = horizontal[-1]

    sx = 1.0 / px_per_cm_x
    sy = 1.0 / px_per_cm_y

    T = np.array([
        [sx,  0, -origin_x * sx],
        [0,   sy, -origin_y * sy],
        [0,   0,  1]
    ], dtype=np.float32)

    h, w = frame.shape[:2]

    return {
        "T_pixels_to_cm": T.tolist(),
        "image_size": [w, h],
        "flip_x": flip_x,
        "flip_y": flip_y,
        "grid_cm": grid_step_cm,
        "axes": "xz",
        "method": "auto_hough"
    }

# ============================================================
# PIXELS → CM
# ============================================================
def pixels_to_coords(x, y, calib):
    if calib.get("flip_y"):
        y = calib["image_size"][1] - y
    if calib.get("flip_x"):
        x = calib["image_size"][0] - x

    T = np.array(calib["T_pixels_to_cm"])
    px = np.array([x, y, 1])
    out = T @ px
    return float(out[0]), float(out[1])

# ============================================================
# MAIN
# ============================================================
def main():
    cap = cv2.VideoCapture(CAMERA_ID)
    if not cap.isOpened():
        raise RuntimeError("❌ No se pudo abrir la cámara del cliente")

    sock = connect_udp()

    print("🧷 Autocalibración desactivada. Usando calib_xz.json (manual).")

    try:
        with open("calib_xz.json", "r", encoding="utf-8") as f:
            calib_xz = json.load(f)
    except Exception as e:
        raise RuntimeError("❌ No se pudo cargar calib_xz.json (calibración manual requerida).") from e

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if FLIP:
            frame = cv2.flip(frame, 1)

        h, w, _ = frame.shape

        # ---------- HANDS ----------
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        px_left = py_left = px_right = py_right = None

        if results.multi_hand_landmarks:
            for lm, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                hand = handedness.classification[0].label
                wrist = lm.landmark[0]

                px = int(wrist.x * w)
                py = h - int(wrist.y * h)

                if hand == "Left":
                    px_left, py_left = px, py
                else:
                    px_right, py_right = px, py

                mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

        pz_left = py_left
        pz_right = py_right

        # ---------- YOLO ----------
        results_yolo = model(frame, verbose=False)
        objects = []

        for box in results_yolo[0].boxes:
            if float(box.conf) < CONF_THRESH:
                continue

            cls = int(box.cls)
            label = model.names[cls]

            x_center = int((box.xyxy[0][0] + box.xyxy[0][2]) / 2)
            y_center = int((box.xyxy[0][1] + box.xyxy[0][3]) / 2)

            objects.append({
                "label": label,
                "px": x_center,
                "py": y_center
            })

            cv2.circle(frame, (x_center, y_center), 5, (0,255,0), -1)
            cv2.putText(frame, label, (x_center, y_center - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        # ---------- PAYLOAD ----------
        payload = {
            "px_left": px_left,
            "pz_left": pz_left,
            "px_right": px_right,
            "pz_right": pz_right,
            "objects": objects
        }

        sock.sendto(json.dumps(payload).encode(), (SERVER_IP, SERVER_PORT))

        cv2.imshow("Client — AutoCalib XZ", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        time.sleep(0.02)

    cap.release()
    sock.close()
    cv2.destroyAllWindows()

# ============================================================
if __name__ == "__main__":
    main()

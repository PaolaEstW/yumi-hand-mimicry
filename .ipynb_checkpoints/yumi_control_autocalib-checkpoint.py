import cv2
import socket
import json
import numpy as np
import os
from coppeliasim_zmqremoteapi_client import RemoteAPIClient
import mediapipe as mp
from utils import safe_get, find_mico_motors, pixels_to_coords, control_arm, is_thumb_middle_pinch, detect_gesture
from coppeliasim_zmqremoteapi_client import RemoteAPIClient
from object_load import ObjectManager
from ultralytics import YOLO

cv2.setNumThreads(1)

# === Depth correction using top-camera Y and known side-camera distance ===
D_CAL_CLIENT = 123.0  # cm distance from side cam to calibration plane

def correct_z(z_val, y_val):
    if z_val is None or y_val is None:
        return z_val
    # Prevent division by zero when hand is extremely close
    denom = max(D_CAL_CLIENT - y_val, 1.0)
    scale = D_CAL_CLIENT / denom
    return z_val * scale

def has_moved(prev_pos, new_pos, threshold=0.0002):
    return any(abs(p - n) > threshold for p, n in zip(prev_pos, new_pos))

def connect_to_coppelia():
    print("🔌 Intentando conectar a CoppeliaSim (ZeroMQ Remote API)...")
    client = RemoteAPIClient()
    sim = client.getObject('sim')  # ver nota abajo
    print("🦾 Conectado a CoppeliaSim (ZeroMQ Remote API)")
    return sim

# ============================================================
# Auto-calibración del mat (XY) usando detección de líneas
# ============================================================

def _cluster_rhos(rhos, tol=5.0):
    """Agrupa valores de rho cercanos en un promedio."""
    if not rhos:
        return []
    rhos = sorted(rhos)
    clusters = []
    current = [rhos[0]]
    for r in rhos[1:]:
        if abs(r - current[-1]) < tol:
            current.append(r)
        else:
            clusters.append(float(np.mean(current)))
            current = [r]
    clusters.append(float(np.mean(current)))
    return clusters

def build_auto_calib_from_frame(frame, grid_step_cm=1.0, flip_y=False, flip_x=False):
    """
    Detecta la cuadrícula del mat en la imagen y construye un dict 'calib'
    compatible con utils.pixels_to_coords(x, y, calib).
    Asume que las líneas del mat están aproximadamente alineadas con la imagen.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150, apertureSize=3)

    lines = cv2.HoughLines(edges, 1, np.pi / 180, 150)
    if lines is None:
        raise RuntimeError("No se detectaron líneas de cuadrícula (HoughLines)")

    vertical_rhos = []
    horizontal_rhos = []

    for l in lines:
        rho, theta = l[0]
        # vertical: theta ~ 0 o pi
        if abs(theta) < np.deg2rad(10) or abs(theta - np.pi) < np.deg2rad(10):
            vertical_rhos.append(rho)
        # horizontal: theta ~ pi/2
        elif abs(theta - np.pi/2) < np.deg2rad(10):
            horizontal_rhos.append(rho)

    if len(vertical_rhos) < 2 or len(horizontal_rhos) < 2:
        raise RuntimeError("No suficientes líneas verticales/horizontales para calibrar")

    vertical_clusters = _cluster_rhos(vertical_rhos)
    horizontal_clusters = _cluster_rhos(horizontal_rhos)

    if len(vertical_clusters) < 2 or len(horizontal_clusters) < 2:
        raise RuntimeError("No se pudieron agrupar líneas en cuadrícula útil")

    vertical_clusters = sorted(vertical_clusters)
    horizontal_clusters = sorted(horizontal_clusters)

    # Distancia promedio entre líneas consecutivas
    dxs = np.diff(vertical_clusters)
    dys = np.diff(horizontal_clusters)

    px_per_step_x = float(np.mean(dxs))
    px_per_step_y = float(np.mean(dys))

    if px_per_step_x <= 0 or px_per_step_y <= 0:
        raise RuntimeError("Escalas de cuadrícula inválidas")

    # Pasos son grid_step_cm cm
    px_per_cm_x = px_per_step_x / grid_step_cm
    px_per_cm_y = px_per_step_y / grid_step_cm

    # Origen: cruce entre primera vertical y última horizontal (abajo-izquierda del mat)
    origin_x = vertical_clusters[0]
    origin_y = horizontal_clusters[-1]  # si quieres origen arriba, cambia a [0]

    sx = 1.0 / px_per_cm_x
    sy = 1.0 / px_per_cm_y

    # x_cm = (u - origin_x) * sx
    # y_cm = (v - origin_y) * sy
    T = np.array([
        [sx,  0, -origin_x * sx],
        [0,   sy, -origin_y * sy],
        [0,   0,  1]
    ], dtype=np.float32)

    h, w = frame.shape[:2]

    calib = {
        "T_pixels_to_cm": T.tolist(),
        "image_size": [w, h],
        "flip_y": bool(flip_y),
        "flip_x": bool(flip_x),
        "grid_cm": grid_step_cm,
        "axes": "xy",
        "method": "auto_hough"
    }
    return calib

# ============================================================
# Helper Functions UDP / cliente
# ============================================================
def listen_for_client_z(sock):
    try:
        data, _ = sock.recvfrom(4096)  # increased buffer size
        payload = json.loads(data.decode())

        # === Existing hand coordinates ===
        x_r_px = payload.get("px_right")
        z_r_px = payload.get("pz_right")
        x_l_px = payload.get("px_left")
        z_l_px = payload.get("pz_left")

        # === 🧠 NEW: Handle YOLO detections if present ===
        objects_info = []
        if "objects" in payload and payload["objects"]:
            for obj in payload["objects"]:
                label = obj.get("label")
                px = obj.get("px")
                py = obj.get("py")
                if px is not None and py is not None:
                    objects_info.append({"label": label, "px": px, "py": py})

        # Return both old and new data
        return x_r_px, z_r_px, x_l_px, z_l_px, objects_info

    except socket.timeout:
        return None, None, None, None, []


def set_target(sim, handle, value: float):
    if isinstance(handle, int):
        sim.setJointTargetPosition(handle, float(value))

def average_valid(a, b):
    vals = [v for v in [a, b] if v is not None]
    return sum(vals) / len(vals) if vals else None


# ============================================================
# Tracking + Control Loop
# ============================================================
def track_and_control(sim, left_joints, right_joints, grippers, yumi, sock, calib_xy, calib_xz, obj_manager, grid_step_cm=1.0):
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ No se pudo abrir la cámara top (ID 0)")
        return

    print("🎥 Real-time tracking active — press 'Q' to quit")

    # === Get IK target dummy handles once ===
    yumi_base = sim.getObject("/YuMi")  # YuMi base handle (do once)
    target_l = sim.getObject("/target_dummy_l")
    target_r = sim.getObject("/target_dummy_r")

    # === Auto-calibración XY si es posible ===
    # Tomamos un frame inicial solo para calibrar el mat
    ret_calib, frame_calib = cap.read()
    if ret_calib:
        try:
            auto_calib_xy = build_auto_calib_from_frame(frame_calib, grid_step_cm=grid_step_cm, flip_y=False, flip_x=False)
            calib_xy = auto_calib_xy
            print("✅ Auto-calibración XY completada a partir del mat (sin calib_xy.json)")
        except Exception as e:
            print(f"⚠️ Auto-calibración XY falló: {e}")
            if not calib_xy:
                print("❌ No hay calib_xy.json de respaldo. No se puede continuar.")
                return
            else:
                print("ℹ️ Usando calib_xy cargado desde archivo como respaldo.")
    else:
        print("⚠️ No se pudo capturar frame de calibración. Se usará calib_xy existente (archivo/json).")
        if not calib_xy:
            print("❌ No hay calib_xy disponible. Abortando.")
            return

    # Optional: previous positions to avoid spamming updates
    prev_left_pos = [0, 0, 0]
    prev_right_pos = [0, 0, 0]

    # YOLO en servidor (para detección directa desde cámara top)
    model = YOLO("models/best.pt")
    CONF_THRESH = 0.5
    CLASS_TO_STL = {
        "shaker_cap": "ShakerCap.stl",
        "shaker_body": "ShakerBody.stl",
        "cap": "Cap.stl",
        "wine_glass": "wine_glass.stl",
        "highball_glass": "highball glass thicker wall.stl"
    }

    detected_objects = set()  # to prevent duplicates

    while True:
        
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to read from camera")
            break
        
        ### 🧠 YOLO DETECTION BLOCK (server-side, cámara top)
        results_yolo = model(frame, verbose=False)
        for box in results_yolo[0].boxes:
            conf = float(box.conf)
            if conf < CONF_THRESH:
                continue

            cls_id = int(box.cls)
            label = model.names[cls_id]
            if label not in CLASS_TO_STL:
                continue

            if label not in detected_objects:
                # Compute detection center (pixeles)
                x_center = int((box.xyxy[0][0] + box.xyxy[0][2]) / 2)
                y_center = int((box.xyxy[0][1] + box.xyxy[0][3]) / 2)

                # Convert from pixels → cm → meters (usando auto calib XY + XZ clásica)
                x_xy, y_xy = pixels_to_coords(x_center, y_center, calib_xy)
                x_xz, z_xz = pixels_to_coords(x_center, y_center, calib_xz)
                x_final = np.mean([x_xy, x_xz])
                pos = [x_final / 100, y_xy / 100, z_xz / 100]

                stl_name = CLASS_TO_STL[label]
                print(f"📦 YOLO detected {label} ({conf:.2f}) → {pos} m")

                # Instantiate the object in CoppeliaSim
                obj_manager.load_object(os.path.join("models", stl_name), position=pos)
                detected_objects.add(label)
        ### 🧠 END YOLO DETECTION BLOCK

        x_left_final = x_right_final = z_final = None

        results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if results.multi_hand_landmarks:
            print(f"🫱 Detected {len(results.multi_hand_landmarks)} hand(s)!")
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        else:
            print("🖐️ No hands detected in this frame")

        px_left_top = py_left_top = px_right_top = py_right_top = None

        left_pinch = False
        right_pinch = False

        if results.multi_hand_landmarks:
            for hand_landmarks, hand_info in zip(results.multi_hand_landmarks, results.multi_handedness):
                label = hand_info.classification[0].label

                # camera is mirrored → invert left/right labels
                if label == "Left":
                    label = "Right"
                else:
                    label = "Left"

                wrist = hand_landmarks.landmark[0]
                h, w = frame.shape[:2]
                px = int(wrist.x * w)
                py = int(wrist.y * h)

                if label == "Left":
                    px_left_top, py_left_top = px, py
                    left_pinch = is_thumb_middle_pinch(hand_landmarks, w, h)
                else:
                    px_right_top, py_right_top = px, py
                    right_pinch = is_thumb_middle_pinch(hand_landmarks, w, h)

        # === Get client data ===
        x_r_px, z_r_px, x_l_px, z_l_px, objects_info = listen_for_client_z(sock)

        # 🔄 Swap client hands (camera sees them mirrored)
        x_r_px, z_r_px, x_l_px, z_l_px = x_l_px, z_l_px, x_r_px, z_r_px

        print(f"📡 Swapped client px data: R=({x_r_px}, {z_r_px}), L=({x_l_px}, {z_l_px})")

        # Convert to cm (if using calibration JSONs) para cámara lateral XZ
        if x_r_px is not None and z_r_px is not None:
            x_client_r, z_client_r = pixels_to_coords(x_r_px, z_r_px, calib_xz)
        else:
            x_client_r = z_client_r = None

        if x_l_px is not None and z_l_px is not None:
            x_client_l, z_client_l = pixels_to_coords(x_l_px, z_l_px, calib_xz)
        else:
            x_client_l = z_client_l = None

        y_l_cm = y_r_cm = None

        if px_left_top is not None and py_left_top is not None:
            _, y_l_cm = pixels_to_coords(px_left_top, py_left_top, calib_xy)

        if px_right_top is not None and py_right_top is not None:
            _, y_r_cm = pixels_to_coords(px_right_top, py_right_top, calib_xy)

        x_l_main = x_r_main = None

        if px_left_top is not None and py_left_top is not None:
            x_l_main, y_l_cm = pixels_to_coords(px_left_top, py_left_top, calib_xy)

        if px_right_top is not None and py_right_top is not None:
            x_r_main, y_r_cm = pixels_to_coords(px_right_top, py_right_top, calib_xy)

        # === Average X from client and main (top) cameras ===
        x_left_final  = average_valid(x_client_l, x_l_main)
        x_right_final = average_valid(x_client_r, x_r_main)

        # Apply +80 cm offset para acercar al robot
        if x_left_final is not None:
            x_left_final += 80  # cm

        if x_right_final is not None:
            x_right_final += 80  # cm

        z_client_l = correct_z(z_client_l, y_l_cm)
        z_client_r = correct_z(z_client_r, y_r_cm)

        # === Z from client camera (no averaging) ===
        z_left_final  = z_client_l
        z_right_final = z_client_r

        # === Use Y from main (top) camera ===
        if y_l_cm is not None:
            y_l_cm -= 29  # offset
            y_l = y_l_cm / 100
        else:
            y_l = 0.05  # fallback

        if y_r_cm is not None:
            y_r_cm -= 29
            y_r = y_r_cm / 100
        else:
            y_r = 0.05

        # === Debug: show fused values (in cm for clarity) ===
        print(f"🧠 Computed coords (cm) — L: ({x_left_final}, {y_l * 100}, {z_left_final}) | R: ({x_right_final}, {y_r * 100}, {z_right_final})")

        # ======================================================
        # 🧠 Process YOLO object detections (from client)
        # ======================================================
        if objects_info:
            for obj in objects_info:
                label = obj["label"]
                px = obj["px"]
                py = obj["py"]

                # Convert pixel → cm → meters using side camera calibration
                x_cm, z_cm = pixels_to_coords(px, py, calib_xz)
                pos_m = [x_cm / 100, 0.0, z_cm / 100]  # Y = 0 for now

                print(f"📦 Object '{label}' detected (client) → {pos_m}")

                stl_map = {
                    "shaker_body": "ShakerBody.stl",
                    "shaker_cap": "ShakerCap.stl",
                    "cap": "Cap.stl",
                    "wine_glass": "wine_glass.stl",
                    "highball_glass": "highball glass thicker wall.stl"
                }
                if label in stl_map:
                    stl_path = os.path.join("models", stl_map[label])
                    obj_manager.load_object(stl_path, position=pos_m)

        # === Move left arm dummy ===
        if None not in (x_left_final, y_l, z_left_final):
            new_left_pos = [x_left_final / 100, y_l, z_left_final / 100]
            if has_moved(prev_left_pos, new_left_pos):
                sim.setObjectPosition(target_l, yumi_base, new_left_pos)
                prev_left_pos = new_left_pos
                print(f"📍 Left target moved to {new_left_pos}")

        # === Move right arm dummy ===
        if None not in (x_right_final, y_r, z_right_final):
            new_right_pos = [x_right_final / 100, y_r, z_right_final / 100]
            if has_moved(prev_right_pos, new_right_pos):
                sim.setObjectPosition(target_r, yumi_base, new_right_pos)
                prev_right_pos = new_right_pos
                print(f"📍 Right target moved to {new_right_pos}")

        gesture_l = detect_gesture(results, hand="Left")
        gesture_r = detect_gesture(results, hand="Right")

        # === Control Mico fingers based on gesture ===
        for side in ['left', 'right']:
            motors = grippers[side]
            gesture = gesture_l if side == 'left' else gesture_r

            if gesture == "Pinch":
                # Close fingers
                for motor in motors:
                    sim.setJointTargetPosition(motor, -0.4)  # adjust value based on limits
            else:
                # Open fingers
                for motor in motors:
                    sim.setJointTargetPosition(motor, 0.4)
        print(sim.getJointPosition(motor))

        cv2.imshow("YuMi Dual-Cam Control", frame)
        if cv2.waitKey(10) & 0xFF == ord('q'):
            print("👋 Exiting")
            break

    detected_objects = set()

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


# ============================================================
# Main
# ============================================================
def main():
    # === Load calibration XZ (lateral) desde JSON, se mantiene igual ===
    with open("calib_xz.json", "r") as f:
        calib_xz = json.load(f)

    # calib_xy: intentamos cargarlo como respaldo, pero lo sobreescribirá la auto-calibración
    calib_xy = None
    try:
        with open("calib_xy.json", "r") as f:
            calib_xy = json.load(f)
            print("ℹ️ calib_xy.json cargado como respaldo")
    except FileNotFoundError:
        print("ℹ️ No hay calib_xy.json, se usará solo auto-calibración del mat")

    # === Connect to CoppeliaSim ===
    sim = connect_to_coppelia()
    print("🦾 Connected to CoppeliaSim. Sim time:", sim.getSimulationTime())

    print("ℹ️ YuMi en Coppelia controlado vía dummies (sin roboticstoolbox)")

    # === Crear ObjectManager una sola vez y reusarlo ===
    obj_manager = ObjectManager()

    # === Get joint handles ===
    left_joints = [safe_get(sim, f"/YuMi/yumi_l_joint{i+1}") for i in range(7)]
    right_joints = [safe_get(sim, f"/YuMi/yumi_r_joint{i+1}") for i in range(7)]

    # === Mico finger control ===
    finger_open_pos = 0.015  # radians, ~open
    finger_close_pos = 0.0   # radians, fully closed
    
    # === Find Mico grippers ===
    grippers = {
        "left":  find_mico_motors(sim, 'l'),
        "right": find_mico_motors(sim, 'r'),
    }

    print("✅ Left gripper motors:", [sim.getObjectAlias(h, 5) for h in grippers["left"]])
    print("✅ Right gripper motors:", [sim.getObjectAlias(h, 5) for h in grippers["right"]])

    for g in grippers["left"]:
        sim.setJointTargetPosition(g, finger_open_pos)
    for g in grippers["right"]:
        sim.setJointTargetPosition(g, finger_open_pos)

    # === UDP listener socket ===
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", 9999))
    sock.settimeout(0.01)

    # === Start tracking ===
    track_and_control(sim, left_joints, right_joints, grippers, yumi, sock, calib_xy, calib_xz, obj_manager)

if __name__ == "__main__":
    main()

# yumi_control.py
import cv2
import json
import time
import os
import math
import mediapipe as mp
from coppeliasim_zmqremoteapi_client import RemoteAPIClient
from utils import pixels_to_coords


# ============================================================
# CONFIG
# ============================================================
CAMERA_ID = 0
INVERT_HANDS_ON_SERVER = True

# Targets en Coppelia (ajusta si tus nombres son distintos)
YUMI_PATH = "/YuMi"
TARGET_L_PATH = "/target_dummy_l"
TARGET_R_PATH = "/target_dummy_r"

# Límite hacia adelante (X) en METROS (ajústalo a tu escena)
X_FRONT_L = 0.90
X_FRONT_R = 0.90
X_MARGIN_M = 0.02

# Eje del tapete que representa "atrás-adelante" para estirar/encoger
DEPTH_AXIS = "x"  # "x" o "y"

# Filtro/Snap
SNAP_CM = 0.5
XY_EMA_ALPHA = 0.25
MOVE_THR_M = 0.005

# Depth calib
DEPTH_CALIB_JSON = "depth_calib.json"
KEY_DEPTH_MIN = ord("1")
KEY_DEPTH_MAX = ord("2")
KEY_DEPTH_SAVE = ord("0")

# Z PRO
Z_CALIB_JSON = "z_calib.json"
KEY_Z_LOW = ord("3")
KEY_Z_HIGH = ord("4")
KEY_Z_SAVE = ord("9")

# Rango de Z en metros (ajústalo)
Z_LOW_M = 0.12
Z_HIGH_M = 0.38
Z_EMA_ALPHA = 0.35

# Fallback Z (si no calibras Z aún)
Z_BASE_CM = 60.0
Z_GAIN = 0.35
Z_MIN_CM = 10.0
Z_MAX_CM = 80.0

Z_CENTER_M = (Z_LOW_M + Z_HIGH_M) / 2.0

# Perspectiva: qué tanto amplificas/encoges alrededor del centro
Z_PERSPECTIVE_GAMMA = 0.8     # 0.4 suave, 0.8 notable, 1.2 agresivo
Z_PERSPECTIVE_G_MIN = 0.65
Z_PERSPECTIVE_G_MAX = 1.35


KEY_QUIT = ord("q")


# ============================================================
# Helpers
# ============================================================
def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def has_moved(prev, new, thr=MOVE_THR_M):
    return any(abs(a - b) > thr for a, b in zip(prev, new))

def pick_axis(x_cm, y_cm, axis: str):
    axis = axis.lower()
    return x_cm if axis == "x" else y_cm

def other_axis(x_cm, y_cm, axis: str):
    axis = axis.lower()
    return y_cm if axis == "x" else x_cm

def get_ranges_and_centers(calib_xy):
    # Preferimos que calib.py ya lo haya guardado
    keys = ("x_min_cm","x_max_cm","y_min_cm","y_max_cm","x_center_cm","y_center_cm")
    if calib_xy and all(k in calib_xy for k in keys):
        return (
            float(calib_xy["x_min_cm"]), float(calib_xy["x_max_cm"]),
            float(calib_xy["y_min_cm"]), float(calib_xy["y_max_cm"]),
            float(calib_xy["x_center_cm"]), float(calib_xy["y_center_cm"]),
        )

    pts = (calib_xy or {}).get("points_cm") or []
    if not pts:
        return None
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    return (x_min, x_max, y_min, y_max, (x_min+x_max)/2.0, (y_min+y_max)/2.0)


# ============================================================
# Depth calib (Opción C)
# ============================================================
class DepthCalib2Pose:
    def __init__(self, init_min_cm=0.0, init_max_cm=60.0):
        self.min_cm = float(init_min_cm)
        self.max_cm = float(init_max_cm)

    def ready(self):
        return abs(self.max_cm - self.min_cm) > 1e-6

    def set_min(self, v_cm):
        self.min_cm = float(v_cm)

    def set_max(self, v_cm):
        self.max_cm = float(v_cm)

    def clamp(self, v_cm):
        return clamp(float(v_cm), self.min_cm, self.max_cm)

def load_depth_calib(path=DEPTH_CALIB_JSON):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return float(d["depth_min_cm"]), float(d["depth_max_cm"])
    except Exception:
        return None

def save_depth_calib(depth_calib: DepthCalib2Pose, path=DEPTH_CALIB_JSON, meta=None):
    payload = {
        "depth_min_cm": depth_calib.min_cm,
        "depth_max_cm": depth_calib.max_cm,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if meta:
        payload["meta"] = meta
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"💾 Guardado: {path}")

def depth_to_robot_x(depth_cm, x_front_m, depth_calib: DepthCalib2Pose, x_margin_m=X_MARGIN_M):
    """
    depth_max -> X ~ x_front - margin (lo más estirado)
    depth_min -> X ~ (x_front - margin) - span
    """
    x_front_safe = float(x_front_m) - float(x_margin_m)
    d = depth_calib.clamp(depth_cm)
    return x_front_safe - (depth_calib.max_cm - d) / 100.0


# ============================================================
# Z PRO (per-hand)
# ============================================================
class ZCalibPerHand:
    def __init__(self):
        self.left_low = None
        self.left_high = None
        self.right_low = None
        self.right_high = None

    def ready_left(self):
        return (self.left_low is not None and self.left_high is not None and abs(self.left_high - self.left_low) > 1e-6)

    def ready_right(self):
        return (self.right_low is not None and self.right_high is not None and abs(self.right_high - self.right_low) > 1e-6)

    def map_left(self, scale_px, z_low_m, z_high_m):
        if scale_px is None or not self.ready_left():
            return None
        t = (float(scale_px) - self.left_low) / (self.left_high - self.left_low)
        t = clamp(t, 0.0, 1.0)
        return float(z_low_m) + (float(z_high_m) - float(z_low_m)) * t

    def map_right(self, scale_px, z_low_m, z_high_m):
        if scale_px is None or not self.ready_right():
            return None
        t = (float(scale_px) - self.right_low) / (self.right_high - self.right_low)
        t = clamp(t, 0.0, 1.0)
        return float(z_low_m) + (float(z_high_m) - float(z_low_m)) * t

def load_z_calib(path=Z_CALIB_JSON):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        zc = ZCalibPerHand()
        zc.left_low = d.get("left", {}).get("scale_low_px")
        zc.left_high = d.get("left", {}).get("scale_high_px")
        zc.right_low = d.get("right", {}).get("scale_low_px")
        zc.right_high = d.get("right", {}).get("scale_high_px")
        return zc
    except Exception:
        return None

def save_z_calib(zc: ZCalibPerHand, path=Z_CALIB_JSON):
    payload = {
        "proxy": "dist_px(lm[5], lm[17])",
        "left": {"scale_low_px": zc.left_low, "scale_high_px": zc.left_high},
        "right": {"scale_low_px": zc.right_low, "scale_high_px": zc.right_high},
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"💾 Guardado: {path}")

def hand_scale_px_from_landmarks(lm, w, h):
    # dist entre INDEX_MCP(5) y PINKY_MCP(17)
    p5 = lm.landmark[5]
    p17 = lm.landmark[17]
    x5, y5 = p5.x * w, p5.y * h
    x17, y17 = p17.x * w, p17.y * h
    return math.hypot(x17 - x5, y17 - y5)


# ============================================================
# Coppelia
# ============================================================
def connect_to_coppelia():
    print("🔌 Conectando a CoppeliaSim...")
    client = RemoteAPIClient()
    sim = client.getObject("sim")
    print("🦾 Conectado")
    return sim

def scale_to_t(scale_px, s_low, s_high):
    if scale_px is None or s_low is None or s_high is None:
        return None
    if abs(float(s_high) - float(s_low)) < 1e-6:
        return None
    t = (float(scale_px) - float(s_low)) / (float(s_high) - float(s_low))
    return clamp(t, 0.0, 1.0)

# ============================================================
# Main loop
# ============================================================
def track_and_control(sim, calib_xy):
    cap = cv2.VideoCapture(CAMERA_ID)
    if not cap.isOpened():
        print("❌ Cámara no disponible")
        return

    ranges = get_ranges_and_centers(calib_xy)
    if ranges is None:
        raise RuntimeError("calib_xy.json no trae points_cm ni rangos; corre calib.py otra vez.")
    x_min_cm, x_max_cm, y_min_cm, y_max_cm, x_center_cm, y_center_cm = ranges

    # depth default desde calib_xy (para no usar “60cm aprox”)
    depth_min_default = x_min_cm if DEPTH_AXIS == "x" else y_min_cm
    depth_max_default = x_max_cm if DEPTH_AXIS == "x" else y_max_cm

    # Depth calib load
    depth_loaded = load_depth_calib()
    if depth_loaded is None:
        depth_calib = DepthCalib2Pose(depth_min_default, depth_max_default)
        print("ℹ️ Sin depth_calib previa. Teclas: [1]=MIN(atrás) [2]=MAX(adelante) [0]=guardar")
    else:
        depth_calib = DepthCalib2Pose(depth_loaded[0], depth_loaded[1])
        print(f"🔁 depth_calib cargada: min={depth_calib.min_cm:.1f} max={depth_calib.max_cm:.1f}")

    # Z calib load
    zc = load_z_calib()
    if zc is None:
        zc = ZCalibPerHand()
        print("ℹ️ Sin z_calib previa. Teclas: [3]=Z_LOW(abajo) [4]=Z_HIGH(arriba) [9]=guardar")
    else:
        print("🔁 z_calib cargada (por mano).")

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    draw = mp.solutions.drawing_utils

    yumi = sim.getObject(YUMI_PATH)
    tgt_l = sim.getObject(TARGET_L_PATH)
    tgt_r = sim.getObject(TARGET_R_PATH)

    prev_l = [0.0, 0.0, 0.0]
    prev_r = [0.0, 0.0, 0.0]

    filt_l = None  # (x_cm, y_cm)
    filt_r = None

    z_filt_l = None
    z_filt_r = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        h, w = frame.shape[:2]
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        px_l = py_l = None
        px_r = py_r = None
        scale_l = None
        scale_r = None

        if res.multi_hand_landmarks and res.multi_handedness:
            for lm, handed in zip(res.multi_hand_landmarks, res.multi_handedness):
                label = handed.classification[0].label  # "Left"/"Right"
                if INVERT_HANDS_ON_SERVER:
                    label = "Left" if label == "Right" else "Right"

                # wrist
                x = int(lm.landmark[0].x * w)
                y = int(lm.landmark[0].y * h)
                s = hand_scale_px_from_landmarks(lm, w, h)

                if label == "Left":
                    px_l, py_l = x, y
                    scale_l = s
                else:
                    px_r, py_r = x, y
                    scale_r = s

                draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

        # px -> cm + filtro + snap
        x_l = y_l = x_r = y_r = None

        def ema_snap(prev_xy, xcm, ycm):
            if prev_xy is None:
                fx, fy = xcm, ycm
            else:
                fx, fy = prev_xy
                fx = fx + XY_EMA_ALPHA * (xcm - fx)
                fy = fy + XY_EMA_ALPHA * (ycm - fy)
            fx = round(fx / SNAP_CM) * SNAP_CM
            fy = round(fy / SNAP_CM) * SNAP_CM
            return (fx, fy)

        if px_l is not None:
            xcm, ycm = pixels_to_coords(px_l, py_l, calib_xy)
            filt_l = ema_snap(filt_l, float(xcm), float(ycm))
            x_l, y_l = filt_l

        if px_r is not None:
            xcm, ycm = pixels_to_coords(px_r, py_r, calib_xy)
            filt_r = ema_snap(filt_r, float(xcm), float(ycm))
            x_r, y_r = filt_r

        # Depth/lateral en cm según tu DEPTH_AXIS
        # Depth/lateral en cm según tu DEPTH_AXIS
        def compute_robot_pose(x_cm, y_cm, is_left, scale_px):
            if x_cm is None or y_cm is None:
                return None

            depth_cm = pick_axis(x_cm, y_cm, DEPTH_AXIS)
            lat_cm   = other_axis(x_cm, y_cm, DEPTH_AXIS)

            # X robot por depth calib
            x_front = X_FRONT_L if is_left else X_FRONT_R
            x_robot = depth_to_robot_x(depth_cm, x_front, depth_calib)

            # Y robot centrado con el centro del rango del eje lateral
            lat_center = y_center_cm if DEPTH_AXIS == "x" else x_center_cm
            y_robot = (lat_cm - lat_center) / 100.0  # m

            # --- 1) Z base (por mano) ---
            z_robot = None
            if zc is not None:
                if is_left:
                    z_robot = zc.map_left(scale_px, Z_LOW_M, Z_HIGH_M)
                else:
                    z_robot = zc.map_right(scale_px, Z_LOW_M, Z_HIGH_M)

            if z_robot is None:
                # fallback viejo: basado en depth (o y), en cm -> m
                z_cm = Z_BASE_CM - float(depth_cm) * Z_GAIN
                z_cm = clamp(z_cm, Z_MIN_CM, Z_MAX_CM)
                z_robot = clamp(z_cm / 100.0, Z_LOW_M, Z_HIGH_M)

            # --- 2) Opción 2B: corrección por cercanía/lejanía usando t(scale_px) ---
            t = None
            if zc is not None:
                if is_left and zc.ready_left():
                    t = scale_to_t(scale_px, zc.left_low, zc.left_high)
                elif (not is_left) and zc.ready_right():
                    t = scale_to_t(scale_px, zc.right_low, zc.right_high)

            if t is not None:
                g = 1.0 + Z_PERSPECTIVE_GAMMA * (t - 0.5)
                g = clamp(g, Z_PERSPECTIVE_G_MIN, Z_PERSPECTIVE_G_MAX)
                z_robot = Z_CENTER_M + (float(z_robot) - Z_CENTER_M) * g
                z_robot = clamp(z_robot, Z_LOW_M, Z_HIGH_M)

            return [float(x_robot), float(y_robot), float(z_robot)]

        pos_l = compute_robot_pose(x_l, y_l, True, scale_l)
        pos_r = compute_robot_pose(x_r, y_r, False, scale_r)

        # Filtro EMA para Z (opcional, pero ayuda mucho)
        if pos_l is not None:
            if z_filt_l is None:
                z_filt_l = pos_l[2]
            else:
                z_filt_l = z_filt_l + Z_EMA_ALPHA * (pos_l[2] - z_filt_l)
            pos_l[2] = clamp(z_filt_l, Z_LOW_M, Z_HIGH_M)

        if pos_r is not None:
            if z_filt_r is None:
                z_filt_r = pos_r[2]
            else:
                z_filt_r = z_filt_r + Z_EMA_ALPHA * (pos_r[2] - z_filt_r)
            pos_r[2] = clamp(z_filt_r, Z_LOW_M, Z_HIGH_M)

        # Aplicar a Coppelia
        if pos_l is not None and has_moved(prev_l, pos_l):
            sim.setObjectPosition(tgt_l, yumi, pos_l)
            prev_l = pos_l

        if pos_r is not None and has_moved(prev_r, pos_r):
            sim.setObjectPosition(tgt_r, yumi, pos_r)
            prev_r = pos_r

        # UI + teclas
        cv2.putText(frame, f"DEPTH_AXIS={DEPTH_AXIS}  depth[min,max]=[{depth_calib.min_cm:.1f},{depth_calib.max_cm:.1f}]",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)
        cv2.putText(frame, "Keys: 1=minDepth 2=maxDepth 0=saveDepth | 3=zLow 4=zHigh 9=saveZ | q=quit",
                    (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)

        cv2.imshow("yumi_control (XY + depth + Zpro)", frame)
        k = cv2.waitKey(1) & 0xFF

        if k == KEY_QUIT:
            break

        # --- depth calib keys ---
        if k == KEY_DEPTH_MIN:
            # usa mano izquierda si existe, si no, derecha
            v = None
            if x_l is not None and y_l is not None:
                v = pick_axis(x_l, y_l, DEPTH_AXIS)
            elif x_r is not None and y_r is not None:
                v = pick_axis(x_r, y_r, DEPTH_AXIS)
            if v is not None:
                depth_calib.set_min(v)
                print(f"🧷 depth MIN set: {depth_calib.min_cm:.1f} cm")

        if k == KEY_DEPTH_MAX:
            v = None
            if x_l is not None and y_l is not None:
                v = pick_axis(x_l, y_l, DEPTH_AXIS)
            elif x_r is not None and y_r is not None:
                v = pick_axis(x_r, y_r, DEPTH_AXIS)
            if v is not None:
                depth_calib.set_max(v)
                print(f"📍 depth MAX set: {depth_calib.max_cm:.1f} cm")

        if k == KEY_DEPTH_SAVE:
            save_depth_calib(depth_calib, DEPTH_CALIB_JSON, meta={"DEPTH_AXIS": DEPTH_AXIS})

        # --- Z calib keys (si quieres calibrar sin salir) ---
        if k == KEY_Z_LOW:
            if scale_l is not None:
                zc.left_low = float(scale_l)
            if scale_r is not None:
                zc.right_low = float(scale_r)
            print("🧷 Z_LOW capturado (por mano).")

        if k == KEY_Z_HIGH:
            if scale_l is not None:
                zc.left_high = float(scale_l)
            if scale_r is not None:
                zc.right_high = float(scale_r)
            print("📍 Z_HIGH capturado (por mano).")

        if k == KEY_Z_SAVE:
            save_z_calib(zc, Z_CALIB_JSON)

    cap.release()
    cv2.destroyAllWindows()


def main():
    try:
        with open("calib_xy.json", "r", encoding="utf-8") as f:
            calib_xy = json.load(f)
        print("ℹ️ calib_xy.json cargado")
    except Exception as e:
        raise RuntimeError("❌ No se pudo cargar calib_xy.json (corre calib.py primero).") from e

    sim = connect_to_coppelia()
    track_and_control(sim, calib_xy)


if __name__ == "__main__":
    main()

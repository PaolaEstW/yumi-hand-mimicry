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

YUMI_PATH = "/YuMi"
TARGET_L_PATH = "/target_dummy_l"
TARGET_R_PATH = "/target_dummy_r"

X_FRONT_L = 1.2
X_FRONT_R = 1.2
X_MARGIN_M = 0.02

DEPTH_AXIS = "x"

SNAP_CM = 0.5
XY_EMA_ALPHA = 0.25
MOVE_THR_M = 0.005

DEPTH_CALIB_JSON = "depth_calib.json"
Z_CALIB_JSON = "z_calib.json"

Z_LOW_M = 0.12
Z_HIGH_M = 0.38
Z_OFFSET_M = -0.10
Z_EMA_ALPHA = 0.35

Z_BASE_CM = 60.0
Z_GAIN = 0.35
Z_MIN_CM = 10.0
Z_MAX_CM = 80.0

Z_CENTER_M = (Z_LOW_M + Z_HIGH_M) / 2.0
Z_PERSPECTIVE_GAMMA = 0.8
Z_PERSPECTIVE_G_MIN = 0.65
Z_PERSPECTIVE_G_MAX = 1.35

Y_MAX_LEFT  = -0.002
Y_MIN_RIGHT =  0.002

RATE_LIMIT_ENABLED = True
MAX_STEP_X = 0.015
MAX_STEP_Y = 0.015
MAX_STEP_Z = 0.015

KEY_QUIT = ord("q")

# -------- AUTO INIT (manos sobre mesa) --------
AUTO_INIT_SECONDS = 5.0
AUTO_INIT_MAX_POS_JITTER_PX = 15
AUTO_INIT_MAX_SCALE_JITTER = 12

# -------- TRACKER --------
TRACK_MAX_DIST_PX = 160
TRACK_MAX_MISS = 20
COST_ALPHA_POS = 1.0
COST_BETA_SCALE = 2.0


# ============================================================
# HELPERS
# ============================================================
def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def rate_limit(curr, prev, max_step):
    if prev is None:
        return curr
    d = curr - prev
    if d > max_step:  return prev + max_step
    if d < -max_step: return prev - max_step
    return curr

def apply_rate_limit_pose(pos, prev):
    if not RATE_LIMIT_ENABLED or prev is None:
        return pos
    return [
        rate_limit(pos[0], prev[0], MAX_STEP_X),
        rate_limit(pos[1], prev[1], MAX_STEP_Y),
        rate_limit(pos[2], prev[2], MAX_STEP_Z),
    ]

def pick_axis(x, y, axis):
    return x if axis == "x" else y

def other_axis(x, y, axis):
    return y if axis == "x" else x


# ============================================================
# TRACKER POR IDENTIDAD
# ============================================================
def hand_cost(det, tr):
    if det is None or not tr["valid"]:
        return 1e9
    dx = det[0] - tr["x"]
    dy = det[1] - tr["y"]
    dpos = math.hypot(dx, dy)
    dscale = abs(det[2] - tr["scale"]) if det[2] is not None else 0.0
    return COST_ALPHA_POS * dpos + COST_BETA_SCALE * dscale

def update_track(tr, det):
    if det is None:
        tr["miss"] += 1
        if tr["miss"] > TRACK_MAX_MISS:
            tr["valid"] = False
        return
    tr["x"], tr["y"], tr["scale"] = det[0], det[1], det[2]
    tr["miss"] = 0
    tr["valid"] = True

def assign_tracks(dets, trL, trR):
    if len(dets) == 0:
        return None, None
    if len(dets) == 1:
        d = dets[0]
        return (d if hand_cost(d, trL) <= hand_cost(d, trR) else None,
                d if hand_cost(d, trR) <  hand_cost(d, trL) else None)
    d0, d1 = dets
    c00 = hand_cost(d0, trL) + hand_cost(d1, trR)
    c01 = hand_cost(d1, trL) + hand_cost(d0, trR)
    return (d0, d1) if c00 <= c01 else (d1, d0)


# ============================================================
# MAIN
# ============================================================
def track_and_control(sim, calib_xy):
    cap = cv2.VideoCapture(CAMERA_ID)
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,            # 0=ligero, 1=default, 2=pesado
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    draw = mp.solutions.drawing_utils

    yumi = sim.getObject(YUMI_PATH)
    tgt_l = sim.getObject(TARGET_L_PATH)
    tgt_r = sim.getObject(TARGET_R_PATH)

    prev_l = prev_r = None
    z_filt_l = z_filt_r = None

    # -------- TRACK STATE --------
    tracks_inited = False
    init_start = None
    init_ref = None

    trL = {"x":0,"y":0,"scale":0,"miss":999,"valid":False}
    trR = {"x":0,"y":0,"scale":0,"miss":999,"valid":False}

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        dets = []
        if res.multi_hand_landmarks:
            for lm in res.multi_hand_landmarks:
                x = int(lm.landmark[0].x * w)
                y = int(lm.landmark[0].y * h)
                s = math.hypot(
                    lm.landmark[5].x*w - lm.landmark[17].x*w,
                    lm.landmark[5].y*h - lm.landmark[17].y*h
                )
                dets.append((x,y,s))
                draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

        # -------- AUTO INIT --------
        if not tracks_inited:
            if len(dets) >= 2:
                d0, d1 = sorted(dets, key=lambda d: d[0])[:2]
                if init_start is None:
                    init_start = time.time()
                    init_ref = d0 + d1
                else:
                    stable = (
                        abs(d0[0]-init_ref[0]) < AUTO_INIT_MAX_POS_JITTER_PX and
                        abs(d1[0]-init_ref[3]) < AUTO_INIT_MAX_POS_JITTER_PX and
                        abs(d0[2]-init_ref[2]) < AUTO_INIT_MAX_SCALE_JITTER
                    )
                    if stable and time.time() - init_start >= AUTO_INIT_SECONDS:
                        update_track(trL, d0)
                        update_track(trR, d1)
                        tracks_inited = True
                        print("✅ AUTO INIT COMPLETO")
                    elif not stable:
                        init_start = time.time()
                        init_ref = d0 + d1
            else:
                init_start = None

            cv2.putText(frame, "INIT: manos sobre mesa 5s",
                        (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,(255,255,255),2)
            cv2.imshow("yumi_control", frame)
            if cv2.waitKey(1) & 0xFF == KEY_QUIT:
                break
            continue

        # -------- TRACKING --------
        dL, dR = assign_tracks(dets, trL, trR)
        update_track(trL, dL)
        update_track(trR, dR)

        # -------- MAPEO ROBOT --------
        def map_hand(det, is_left, prev, z_filt):
            if det is None:
                return None, z_filt
            x_cm, y_cm = pixels_to_coords(det[0], det[1], calib_xy)
            depth = pick_axis(x_cm, y_cm, DEPTH_AXIS)
            lat   = other_axis(x_cm, y_cm, DEPTH_AXIS)
            x = (X_FRONT_L if is_left else X_FRONT_R) - (depth/100)
            y = (lat/100)
            y = min(y, Y_MAX_LEFT) if is_left else max(y, Y_MIN_RIGHT)
            y = -y
            z = clamp(Z_CENTER_M, Z_LOW_M, Z_HIGH_M) + Z_OFFSET_M
            if z_filt is None:
                z_filt = z
            z_filt += Z_EMA_ALPHA*(z - z_filt)
            pos = [x,y,z_filt]
            pos = apply_rate_limit_pose(pos, prev)
            return pos, z_filt

        pos_l, z_filt_l = map_hand(dL, True,  prev_l, z_filt_l)
        pos_r, z_filt_r = map_hand(dR, False, prev_r, z_filt_r)

        if pos_l:
            sim.setObjectPosition(tgt_l, yumi, pos_l)
            prev_l = pos_l
        if pos_r:
            sim.setObjectPosition(tgt_r, yumi, pos_r)
            prev_r = pos_r

        cv2.putText(frame, "TRACKING OK", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)

        cv2.imshow("yumi_control", frame)
        if cv2.waitKey(1) & 0xFF == KEY_QUIT:
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    with open("calib_xy.json","r") as f:
        calib_xy = json.load(f)
    sim = RemoteAPIClient().getObject("sim")
    track_and_control(sim, calib_xy)


if __name__ == "__main__":
    main()

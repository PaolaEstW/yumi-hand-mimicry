# utils.py
import numpy as np
import cv2

def safe_get(sim, path):
    try:
        handle = sim.get_object(path)
        print(f"✅ Found: {path}")
        return handle
    except Exception as e:
        print(f"❌ Failed to get {path}: {e}")
        return None

def find_mico_motors(sim, side):
    motors = []
    for i in range(1, 3):
        try:
            path = f"/YuMi/yumi_{side}_gripper/fingers12_motor{i}"
            h = sim.get_object(path)
            print(f"🔧 Found {side}-hand motor: {path}")
            motors.append(h)
        except:
            print(f"⚠️ Motor {i} on {side} hand not found")
    return motors

def detect_hand_and_coords(results, handedness_label, image_shape):
    """
    Return raw pixel coords (x,y,grip) for a given hand.
    """
    h, w = image_shape
    if results.multi_hand_landmarks:
        for hand_landmarks, hand_handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            if hand_handedness.classification[0].label == handedness_label:
                x = hand_landmarks.landmark[0].x * w
                y = hand_landmarks.landmark[0].y * h
                thumb = np.array([hand_landmarks.landmark[4].x, hand_landmarks.landmark[4].y])
                middle = np.array([hand_landmarks.landmark[12].x, hand_landmarks.landmark[12].y])
                dist = np.linalg.norm(thumb - middle)
                grip = dist > 0.05  # open if distance > 0.05
                return x, y, grip
    return None, None, None

def pixels_to_coords(x, y, calib):
    # 1) swap si la cámara está rotada 90° respecto al tapete
    if calib.get("swap_xy"):
        x, y = y, x

    # 2) flips opcionales
    if calib.get("flip_y") and calib.get("image_size"):
        y = calib["image_size"][1] - y

    if calib.get("flip_x") and calib.get("image_size"):
        x = calib["image_size"][0] - x

    T = np.array(calib["T_pixels_to_cm"])
    px = np.array([x, y, 1])
    coords = T @ px
    return coords[0], coords[1]


def control_arm(sim, robot, arm, x, z, dummy_handle=None):
    # your existing inverse kinematics code...

    # if dummy is provided, update its position
    if dummy_handle is not None:
        current_z = sim.get_object_position(dummy_handle, -1)[2]  # keep Z height if needed
        sim.set_object_position(dummy_handle, -1, [x, 0.0, z or current_z])

def is_thumb_middle_pinch(hand_landmarks, image_w, image_h, pinch_thresh=0.05):
    thumb_tip = hand_landmarks.landmark[4]
    middle_tip = hand_landmarks.landmark[12]

    dx = (thumb_tip.x - middle_tip.x) * image_w
    dy = (thumb_tip.y - middle_tip.y) * image_h
    dist = (dx**2 + dy**2) ** 0.5

    return dist < (pinch_thresh * image_w)

def detect_gesture(results, hand="Left"):
    """
    Detecta si hay gesto de "pinza" (pulgar y dedo medio cercanos) para la mano especificada.
    Devuelve "Pinch" o "Open".
    """
    if not results.multi_hand_landmarks or not results.multi_handedness:
        return "Open"

    for i, handedness in enumerate(results.multi_handedness):
        label = handedness.classification[0].label
        if label == hand and i < len(results.multi_hand_landmarks):
            landmarks = results.multi_hand_landmarks[i].landmark
            thumb_tip = landmarks[4]
            middle_tip = landmarks[12]

            # Distancia Euclidiana
            dx = thumb_tip.x - middle_tip.x
            dy = thumb_tip.y - middle_tip.y
            dz = thumb_tip.z - middle_tip.z
            dist = (dx**2 + dy**2 + dz**2)**0.5

            if dist < 0.05:
                return "Pinch"
            else:
                return "Open"

    return "Open"
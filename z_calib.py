# z_calib_keys.py
import cv2
import json
import time
import math
import mediapipe as mp

CAMERA_ID = 0
INVERT_HANDS = True
OUT_JSON = "z_calib.json"

# MediaPipe
MIN_DET = 0.5
MIN_TRK = 0.5
MODEL_COMPLEXITY = 0

# Rechaza escalas basura
MIN_SCALE_PX = 4.0

# Landmarks
INDEX_MCP = 5
PINKY_MCP = 17


def dist_px(a, b, w, h):
    return math.hypot((a.x - b.x) * w, (a.y - b.y) * h)

def z_proxy_scale_px(lm, w, h):
    # proxy cerca/lejos: ancho palma (index_mcp a pinky_mcp)
    return dist_px(lm.landmark[INDEX_MCP], lm.landmark[PINKY_MCP], w, h)

def fmt_px(v):
    return "—" if v is None else f"{v:.1f}px"

def sanity_ok(low_px, high_px):
    # HIGH debe ser mayor que LOW (mano más cerca => más px)
    return (low_px is not None and high_px is not None and (high_px - low_px) > 3.0)

def main():
    cap = cv2.VideoCapture(CAMERA_ID)
    if not cap.isOpened():
        raise RuntimeError(f"❌ No se pudo abrir cámara CAMERA_ID={CAMERA_ID}")

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=MODEL_COMPLEXITY,
        min_detection_confidence=MIN_DET,
        min_tracking_confidence=MIN_TRK,
    )
    draw = mp.solutions.drawing_utils

    calib = {
        "proxy": "dist_px(lm[5], lm[17])",
        "mode": "sequential_keys_4step",
        "min_scale_px": MIN_SCALE_PX,
        "left": {"scale_low_px": None, "scale_high_px": None},
        "right": {"scale_low_px": None, "scale_high_px": None},
        "saved_at": None,
    }

    last_seen = {"LEFT": None, "RIGHT": None}  # último scale válido por mano
    last_msg = ""

    print("🧷 Z CALIB (TECLAS)")
    print("[1]=LEFT LOW  [2]=LEFT HIGH  [3]=RIGHT LOW  [4]=RIGHT HIGH")
    print("[0]=Guardar  [r]=Reset  [q]=Quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        h, w = frame.shape[:2]
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        # Reset “seen”
        last_seen["LEFT"] = None
        last_seen["RIGHT"] = None

        if res.multi_hand_landmarks and res.multi_handedness:
            for lm, handed in zip(res.multi_hand_landmarks, res.multi_handedness):
                label = handed.classification[0].label  # "Left"/"Right"
                if INVERT_HANDS:
                    label = "Left" if label == "Right" else "Right"
                label = label.upper()

                s = z_proxy_scale_px(lm, w, h)
                last_seen[label] = float(s) if s is not None else None

                draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

        # UI overlay
        cv2.putText(frame,
                    "Keys: 1=L LOW  2=L HIGH  3=R LOW  4=R HIGH  0=save  r=reset  q=quit",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        cv2.putText(frame,
                    f"Seen now | L={fmt_px(last_seen['LEFT'])}  R={fmt_px(last_seen['RIGHT'])}  (min {MIN_SCALE_PX:.0f}px)",
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        cv2.putText(frame,
                    f"Saved | L low={fmt_px(calib['left']['scale_low_px'])} high={fmt_px(calib['left']['scale_high_px'])} "
                    f"| R low={fmt_px(calib['right']['scale_low_px'])} high={fmt_px(calib['right']['scale_high_px'])}",
                    (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        if last_msg:
            cv2.putText(frame, last_msg, (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("z_calib (keys)", frame)
        k = cv2.waitKey(1) & 0xFF

        if k == ord('q'):
            break

        if k == ord('r'):
            calib["left"] = {"scale_low_px": None, "scale_high_px": None}
            calib["right"] = {"scale_low_px": None, "scale_high_px": None}
            last_msg = "🔄 Reset."
            continue

        # Capturas
        if k == ord('1'):
            if last_seen["LEFT"] is None:
                last_msg = "❌ No veo LEFT."
            elif last_seen["LEFT"] < MIN_SCALE_PX:
                last_msg = "❌ LEFT muy lejos (escala chica). Acerca/encuadra."
            else:
                calib["left"]["scale_low_px"] = last_seen["LEFT"]
                last_msg = f"✅ LEFT LOW = {calib['left']['scale_low_px']:.1f}px"

        elif k == ord('2'):
            if last_seen["LEFT"] is None:
                last_msg = "❌ No veo LEFT."
            elif last_seen["LEFT"] < MIN_SCALE_PX:
                last_msg = "❌ LEFT muy lejos (escala chica). Acerca/encuadra."
            else:
                calib["left"]["scale_high_px"] = last_seen["LEFT"]
                last_msg = f"✅ LEFT HIGH = {calib['left']['scale_high_px']:.1f}px"

        elif k == ord('3'):
            if last_seen["RIGHT"] is None:
                last_msg = "❌ No veo RIGHT."
            elif last_seen["RIGHT"] < MIN_SCALE_PX:
                last_msg = "❌ RIGHT muy lejos (escala chica). Acerca/encuadra."
            else:
                calib["right"]["scale_low_px"] = last_seen["RIGHT"]
                last_msg = f"✅ RIGHT LOW = {calib['right']['scale_low_px']:.1f}px"

        elif k == ord('4'):
            if last_seen["RIGHT"] is None:
                last_msg = "❌ No veo RIGHT."
            elif last_seen["RIGHT"] < MIN_SCALE_PX:
                last_msg = "❌ RIGHT muy lejos (escala chica). Acerca/encuadra."
            else:
                calib["right"]["scale_high_px"] = last_seen["RIGHT"]
                last_msg = f"✅ RIGHT HIGH = {calib['right']['scale_high_px']:.1f}px"


        # Guardar
        if k == ord('0'):
            L = calib["left"]
            R = calib["right"]

            missing = []
            if L["scale_low_px"] is None: missing.append("L low")
            if L["scale_high_px"] is None: missing.append("L high")
            if R["scale_low_px"] is None: missing.append("R low")
            if R["scale_high_px"] is None: missing.append("R high")

            if missing:
                last_msg = "❌ Faltan: " + ", ".join(missing)
                continue

            if not sanity_ok(L["scale_low_px"], L["scale_high_px"]):
                last_msg = "❌ Sanity LEFT falló: HIGH debe ser > LOW. Repite 1 y 2."
                continue

            if not sanity_ok(R["scale_low_px"], R["scale_high_px"]):
                last_msg = "❌ Sanity RIGHT falló: HIGH debe ser > LOW. Repite 3 y 4."
                continue

            calib["saved_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            with open(OUT_JSON, "w", encoding="utf-8") as f:
                json.dump(calib, f, indent=2, ensure_ascii=False)
            last_msg = f"💾 Guardado: {OUT_JSON}"
            print(last_msg)
            # opcional: salir al guardar
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

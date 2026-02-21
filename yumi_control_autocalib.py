# yumi_control_autocalib.py
import cv2
import json
import numpy as np
import time
import mediapipe as mp
from coppeliasim_zmqremoteapi_client import RemoteAPIClient
from utils import pixels_to_coords


# ============================================================
# CONFIG
# ============================================================
DEBUG_AUTOCALIB = True
DEBUG_SAVE_FAIL = True

GRID_W_CM = 60
GRID_H_CM = 45
GRID_STEP_CM = 1.0

THICK_STEP_CM = 5.0     # líneas gruesas cada 5 cm
CROSS_X_CM = 20.0      # coordenada X de la cruz en cm (según tu referencia)
CROSS_Y_CM = 30.0       # coordenada Y de la cruz en cm

X_OFFSET_L = 0.90
X_OFFSET_R = 0.90

Y_OFFSET_CM = 70.0   # ajusta el signo si se va al lado contrario

# ============================================================
# COPPELIA
# ============================================================
def connect_to_coppelia():
    print("🔌 Conectando a CoppeliaSim...")
    client = RemoteAPIClient()
    sim = client.getObject("sim")
    print("🦾 Conectado")
    return sim


# ============================================================
# AUTO-CALIB HELPERS
# ============================================================
def extract_thick_lines_masks(gray):
    """
    Extrae líneas 'gruesas' verticales y horizontales usando morfología.
    Funciona mejor que 'white HSV' cuando cambia la iluminación.
    """
    # binario: líneas claras (rejilla) -> blanco
    bw = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 41, -7
    )

    # invertimos para morfología (líneas = blanco)
    inv = 255 - bw

    # kernels: ajustados para quedarse con trazos largos (y favorecer “gruesos”)
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 35))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 1))

    vert = cv2.morphologyEx(inv, cv2.MORPH_OPEN, v_kernel, iterations=1)
    horz = cv2.morphologyEx(inv, cv2.MORPH_OPEN, h_kernel, iterations=1)

    # “engorda” un poco para consolidar trazos gruesos
    k = np.ones((3, 3), np.uint8)
    vert = cv2.dilate(vert, k, iterations=1)
    horz = cv2.dilate(horz, k, iterations=1)

    return vert, horz


def estimate_step_from_centers(centers):
    """
    centers: lista ordenada de posiciones (x o y) en px.
    Devuelve el paso típico en px entre líneas 'gruesas'.
    """
    if centers is None or len(centers) < 3:
        return None
    c = np.array(sorted(centers), dtype=np.float32)
    diffs = np.diff(c)
    diffs = diffs[diffs > 3.0]
    if len(diffs) < 2:
        return None

    # modo aproximado: mediana robusta + recorte
    lo = np.percentile(diffs, 20)
    hi = np.percentile(diffs, 80)
    core = diffs[(diffs >= lo) & (diffs <= hi)]
    if len(core) < 1:
        core = diffs
    return float(np.median(core))


def cluster_1d(values, eps):
    if not values:
        return []
    vals = sorted(values)
    clusters = [[vals[0]]]
    for v in vals[1:]:
        if abs(v - clusters[-1][-1]) <= eps:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return sorted([float(np.mean(c)) for c in clusters])


def estimate_eps_from_raw(vals, fallback):
    if len(vals) < 10:
        return fallback
    v = np.sort(np.array(vals, dtype=np.float32))
    v = np.unique(np.round(v / 2.0) * 2.0)
    if len(v) < 6:
        return fallback
    diffs = np.diff(v)
    diffs = diffs[diffs > 2.0]
    if len(diffs) < 3:
        return fallback
    med = float(np.median(diffs))
    return max(3.0, 0.35 * med)


def robust_median_step(sorted_centers, min_step_px=3.0):
    if sorted_centers is None or len(sorted_centers) < 2:
        return None
    diffs = np.diff(sorted_centers).astype(np.float32)
    diffs = diffs[diffs > min_step_px]
    if len(diffs) < 1:
        return None
    lo = np.percentile(diffs, 20)
    hi = np.percentile(diffs, 80)
    core = diffs[(diffs >= lo) & (diffs <= hi)]
    if len(core) < 1:
        core = diffs
    return float(np.median(core))


def find_mat_roi_green(frame_bgr, debug=False):
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    # tapete verde
    mask_green = cv2.inRange(hsv, (25, 25, 25), (95, 255, 255))

    k = np.ones((9, 9), np.uint8)
    mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_CLOSE, k, iterations=2)
    mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_OPEN, k, iterations=1)

    cnts, _ = cv2.findContours(mask_green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = frame_bgr.shape[:2]

    if not cnts:
        return frame_bgr, (0, 0, W, H), mask_green

    cnt = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(cnt)

    if area < 0.08 * (W * H):
        return frame_bgr, (0, 0, W, H), mask_green

    x, y, ww, hh = cv2.boundingRect(cnt)

    pad = int(0.03 * max(W, H))
    x0 = max(x - pad, 0)
    y0 = max(y - pad, 0)
    x1 = min(x + ww + pad, W)
    y1 = min(y + hh + pad, H)

    roi = frame_bgr[y0:y1, x0:x1].copy()

    if debug:
        dbg = frame_bgr.copy()
        cv2.rectangle(dbg, (x0, y0), (x1, y1), (0, 0, 255), 2)
        cv2.imshow("AUTO-CALIB ROI (green mat)", dbg)
        cv2.waitKey(1)

    return roi, (x0, y0, x1 - x0, y1 - y0), mask_green


def extract_white_lines_mask(roi_bgr, debug=False):
    """
    Detecta líneas blancas (rejilla) por color en HSV.
    Mucho más estable que threshold en gris para este tapete.
    """
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

    # "blanco": baja saturación + alto valor
    mask_white = cv2.inRange(hsv, (0, 0, 160), (180, 70, 255))

    k = np.ones((3, 3), np.uint8)
    mask_white = cv2.morphologyEx(mask_white, cv2.MORPH_OPEN, k, iterations=1)
    mask_white = cv2.morphologyEx(mask_white, cv2.MORPH_CLOSE, k, iterations=2)

    if debug:
        cv2.imshow("AUTO-CALIB white mask", mask_white)
        cv2.waitKey(1)

    return mask_white


def hough_lines_two_pass(edges, rw, rh):
    """
    Dos pasadas: una más estricta y otra relajada si no detecta suficiente.
    """
    passes = [
        dict(threshold=80, minLineLength=max(50, int(0.20 * min(rw, rh))), maxLineGap=max(8, int(0.03 * min(rw, rh)))),
        dict(threshold=50, minLineLength=max(35, int(0.14 * min(rw, rh))), maxLineGap=max(10, int(0.05 * min(rw, rh)))),
    ]
    for p in passes:
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180,
            threshold=p["threshold"],
            minLineLength=p["minLineLength"],
            maxLineGap=p["maxLineGap"]
        )
        if lines is not None and len(lines) >= 10:
            return lines, p
    return None, None


def build_auto_calib_from_frame(frame_bgr, debug=False):
    """
    Auto-calib usando líneas perpendiculares (dos familias ~90°) con LSD.
    No depende de 'blanco por HSV' (que en tu caso está fallando).
    """
    H, W = frame_bgr.shape[:2]
    roi, (xoff, yoff, rw, rh), _ = find_mat_roi_green(frame_bgr, debug=debug)

    # Recorte vertical moderado para evitar la zona inferior de textos/óvalos
    h_roi = roi.shape[0]
    y_min = int(0.10 * h_roi)
    y_max = int(0.85 * h_roi)
    roi = roi[y_min:y_max, :]
    yoff += y_min
    rw = roi.shape[1]
    rh = roi.shape[0]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # Suavizado leve
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # LSD: Line Segment Detector
    # Nota: createLineSegmentDetector existe en OpenCV contrib en algunas builds,
    # pero normalmente está disponible en cv2 estándar de Windows.
    lsd = cv2.createLineSegmentDetector(0)
    lines = lsd.detect(gray_blur)[0]  # Nx1x4  (x1,y1,x2,y2)
    if lines is None or len(lines) < 20:
        raise RuntimeError(f"LSD detectó muy pocas líneas: {0 if lines is None else len(lines)}")

    segs = []
    for l in lines:
        x1, y1, x2, y2 = l[0]
        dx = x2 - x1
        dy = y2 - y1
        L = float(np.hypot(dx, dy))
        if L < 25:  # corta basura pequeña
            continue
        ang = (np.degrees(np.arctan2(dy, dx)) + 180) % 180  # 0..180
        segs.append((x1, y1, x2, y2, L, ang))

    if len(segs) < 20:
        raise RuntimeError(f"Tras filtrar, quedaron pocas líneas LSD: {len(segs)}")

    # Histograma de ángulos (ponderado por longitud) para encontrar 2 direcciones dominantes
    bin_deg = 3
    bins = int(180 / bin_deg)
    hist = np.zeros(bins, dtype=np.float32)
    for *_, L, ang in segs:
        b = int(ang // bin_deg) % bins
        hist[b] += L

    # ============================================================
    # Encuentra el mejor par perpendicular a y a+90 por SOPORTE,
    # no por “dominancia” (la estrella rompe la dominancia).
    # ============================================================
    bin_deg = 2
    bins = int(180 / bin_deg)
    hist = np.zeros(bins, dtype=np.float32)

    for *_, L, ang in segs:
        b = int(ang // bin_deg) % bins
        hist[b] += L

    def support_at(angle_deg, tol_deg=6.0):
        """Suma hist alrededor de angle_deg ± tol_deg."""
        center = int(angle_deg // bin_deg) % bins
        rad = max(1, int(tol_deg // bin_deg))
        s = 0.0
        for k in range(-rad, rad + 1):
            s += hist[(center + k) % bins]
        return s

    best_a = None
    best_s = -1.0
    for a in range(0, 180, bin_deg):
        s = support_at(a, tol_deg=7.0) + support_at((a + 90) % 180, tol_deg=7.0)
        if s > best_s:
            best_s = s
            best_a = float(a)

    if best_a is None or best_s <= 0:
        raise RuntimeError("No pude estimar ejes perpendiculares (sin soporte)")

    a1 = best_a
    a2 = (best_a + 90.0) % 180.0
    dperp = 90.0

    # Asigna segmentos a cada familia (tolerancia angular)
    tol = 12.0
    fam1 = []
    fam2 = []
    for x1, y1, x2, y2, L, ang in segs:
        d1 = abs(ang - a1); d1 = min(d1, 180 - d1)
        d2 = abs(ang - a2); d2 = min(d2, 180 - d2)
        if d1 < tol and d1 < d2:
            fam1.append((x1, y1, x2, y2, L, ang))
        elif d2 < tol and d2 < d1:
            fam2.append((x1, y1, x2, y2, L, ang))

    if len(fam1) < 5 or len(fam2) < 5:
        raise RuntimeError(f"Pocas líneas por familia: fam1={len(fam1)} fam2={len(fam2)}")

    # Decide cuál es vertical/horizontal mirando el ángulo promedio
    mean1 = float(np.mean([s[5] for s in fam1]))
    mean2 = float(np.mean([s[5] for s in fam2]))
    # “horizontal” cerca de 0/180, “vertical” cerca de 90
    def dist_to_horizontal(a):
        d = min(abs(a - 0), abs(a - 180))
        return d
    def dist_to_vertical(a):
        return abs(a - 90)

    if dist_to_vertical(mean1) < dist_to_vertical(mean2):
        vertical_segs = fam1
        horizontal_segs = fam2
    else:
        vertical_segs = fam2
        horizontal_segs = fam1

    xs_raw = [0.5 * (s[0] + s[2]) for s in vertical_segs]
    ys_raw = [0.5 * (s[1] + s[3]) for s in horizontal_segs]

    # ============================================================
    # NUEVO: escala por líneas GRUESAS (cada 5 cm) + ancla por CRUZ
    # ============================================================
    # Re-usa el ROI (ya recortado) en gris para morfología
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # ------------------------------------------------------------
    # MASK: ignora la zona de la estrella (arriba-derecha)
    # Ajusta estos porcentajes si tu cámara la ve en otro lugar.
    # ------------------------------------------------------------
    mask = np.ones_like(gray_blur, dtype=np.uint8) * 255

    x0 = int(0.70 * rw)   # 70% del ancho hacia la derecha
    y0 = int(0.00 * rh)   # desde arriba
    x1 = int(1.00 * rw)
    y1 = int(0.35 * rh)   # 35% superior

    cv2.rectangle(mask, (x0, y0), (x1, y1), 0, -1)  # pone 0 (ignorar)

    gray_blur = cv2.bitwise_and(gray_blur, gray_blur, mask=mask)

    if debug:
        cv2.imshow("AUTO-CALIB mask (star removed)", mask)
        cv2.waitKey(1)

    thick_v, thick_h = extract_thick_lines_masks(gray_blur)

    # Hough sobre máscaras gruesas (solo para obtener centers)
    def hough_centers(mask, want_vertical=True):
        edges = cv2.Canny(mask, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=60,
                                minLineLength=max(40, int(0.25*min(rw, rh))),
                                maxLineGap=max(10, int(0.06*min(rw, rh))))
        if lines is None:
            return [], []

        segs = []
        centers = []
        for x1, y1, x2, y2 in lines[:, 0]:
            ang = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            L = float(np.hypot(x2 - x1, y2 - y1))

            if want_vertical:
                if 70 < ang < 110 and L > 40:
                    c = 0.5 * (x1 + x2)
                    centers.append(c)
                    segs.append((x1, y1, x2, y2))
            else:
                if ang < 20 or ang > 160:
                    if L > 40:
                        c = 0.5 * (y1 + y2)
                        centers.append(c)
                        segs.append((x1, y1, x2, y2))
        return centers, segs

    xv_raw, v_segs = hough_centers(thick_v, want_vertical=True)
    yh_raw, h_segs = hough_centers(thick_h, want_vertical=False)

    if len(xv_raw) < 3 or len(yh_raw) < 3:
        raise RuntimeError(f"No pude detectar suficientes líneas gruesas: V={len(xv_raw)} H={len(yh_raw)}")

    # Clusteriza centros de líneas gruesas
    eps_v = estimate_eps_from_raw(xv_raw, fallback=max(6.0, 0.02 * rw))
    eps_h = estimate_eps_from_raw(yh_raw, fallback=max(6.0, 0.02 * rh))
    xv = cluster_1d(xv_raw, eps=eps_v)
    yh = cluster_1d(yh_raw, eps=eps_h)

    dx5_px = estimate_step_from_centers(xv)
    dy5_px = estimate_step_from_centers(yh)
    if dx5_px is None or dy5_px is None or dx5_px <= 0 or dy5_px <= 0:
        raise RuntimeError(f"Paso grueso inválido: dx5_px={dx5_px}, dy5_px={dy5_px}")

    # Escala cm/px usando 5 cm
    sx = THICK_STEP_CM / dx5_px
    sy = -THICK_STEP_CM / dy5_px

    # Cruz: tomamos la vertical gruesa “más central” y la horizontal gruesa “más central”
    # (en tu tapete la cruz es una intersección marcada)
    xv_sorted = sorted(xv)
    yh_sorted = sorted(yh)
    x_cross = float(xv_sorted[len(xv_sorted)//2])
    y_cross = float(yh_sorted[len(yh_sorted)//2])

    # Coordenadas globales del cruce (sumar offsets del ROI en la imagen completa)
    x_cross_g = x_cross + xoff
    y_cross_g = y_cross + yoff

    # Transform: ancla (x_cross_g, y_cross_g) -> (CROSS_X_CM, CROSS_Y_CM)
    # x_cm = (x_px - x_cross_g)*sx + CROSS_X_CM
    # y_cm = (y_px - y_cross_g)*sy + CROSS_Y_CM
    T = np.array([
        [sx, 0, x_cross_g * sx + CROSS_X_CM],
        [0, sy, -y_cross_g * sy + CROSS_Y_CM + Y_OFFSET_CM],
        [0,  0, 1]
    ], dtype=np.float32)

    if debug:
        print(f"📏 thick-step: dx5={dx5_px:.2f}px dy5={dy5_px:.2f}px => sx={sx:.4f}cm/px sy={-sy:.4f}cm/px")
        print(f"✚ cross(px global)=({x_cross_g:.1f},{y_cross_g:.1f}) -> (cm)=({CROSS_X_CM},{CROSS_Y_CM})")
        print(f"🧭 Y offset aplicado: {Y_OFFSET_CM} cm")

        dbg = frame_bgr.copy()
        cv2.circle(dbg, (int(x_cross_g), int(y_cross_g)), 8, (0, 0, 255), -1)
        cv2.imshow("AUTO-CALIB cross anchor (debug)", dbg)
        cv2.waitKey(1)

    return {
        "T_pixels_to_cm": T.tolist(),
        "image_size": [W, H],
        "flip_x": False,
        "flip_y": False,
        "grid_cm": GRID_STEP_CM,
        "axes": "xy",
        "method": "lsd_perp + thick_lines_5cm + cross_anchor"
    }

# ============================================================
# MOTION UTILS
# ============================================================
def has_moved(prev, new, thr=0.0002):
    return any(abs(a - b) > thr for a, b in zip(prev, new))


# ============================================================
# MAIN CONTROL LOOP
# ============================================================
def track_and_control(sim, calib_xy):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cámara no disponible")
        return

    ok, frame0 = cap.read()
    if ok:
        try:
            calib_xy = build_auto_calib_from_frame(frame0, debug=DEBUG_AUTOCALIB)
            print("✅ Auto-calibración XY OK")

            with open("calib_xy_autogen.json", "w", encoding="utf-8") as f:
                json.dump(calib_xy, f, indent=2, ensure_ascii=False)
            print("💾 Auto-calibración guardada en calib_xy_autogen.json")

        except Exception as e:
            print("⚠️ Auto-calib falló:", e)
            if DEBUG_SAVE_FAIL:
                ts = int(time.time())
                cv2.imwrite(f"autocalib_fail_frame_{ts}.png", frame0)
                print(f"🧾 Guardé autocalib_fail_frame_{ts}.png para debug")
    else:
        print("⚠️ No pude leer frame inicial para autocalib")

    if calib_xy is None:
        print("❌ No hay calib_xy (ni archivo ni autocalib). Abortando.")
        cap.release()
        return

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    )

    yumi = sim.getObject("/YuMi")
    tgt_l = sim.getObject("/target_dummy_l")
    tgt_r = sim.getObject("/target_dummy_r")

    prev_l = [0, 0, 0]
    prev_r = [0, 0, 0]

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        px_l = py_l = px_r = py_r = None
        h, w = frame.shape[:2]

        if results.multi_hand_landmarks and results.multi_handedness:
            for lm, info in zip(results.multi_hand_landmarks, results.multi_handedness):
                x = int(lm.landmark[0].x * w)
                y = int(lm.landmark[0].y * h)

                # cámara espejada: invertimos label como traías
                side = "Left" if info.classification[0].label == "Right" else "Right"

                if side == "Left":
                    px_l, py_l = x, y
                else:
                    px_r, py_r = x, y

        x_l = y_l = x_r = y_r = None

        if px_l is not None:
            x_l, y_l = pixels_to_coords(px_l, py_l, calib_xy)  # cm
        if px_r is not None:
            x_r, y_r = pixels_to_coords(px_r, py_r, calib_xy)  # cm

        z_l = 35 if y_l is None else max(10, 60 - y_l * 0.35)
        z_r = 35 if y_r is None else max(10, 60 - y_r * 0.35)

        if None not in (x_l, y_l, z_l):
            pos = [x_l / 100 + X_OFFSET_L, (y_l - 29) / 100, z_l / 100]
            if has_moved(prev_l, pos):
                sim.setObjectPosition(tgt_l, yumi, pos)
                prev_l = pos

        if None not in (x_r, y_r, z_r):
            pos = [x_r / 100 + X_OFFSET_R, (y_r - 29) / 100, z_r / 100]
            if has_moved(prev_r, pos):
                sim.setObjectPosition(tgt_r, yumi, pos)
                prev_r = pos

        cv2.imshow("TOP CAM (AUTO-CALIB XY)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    calib_xy = None
    try:
        with open("calib_xy.json", "r", encoding="utf-8") as f:
            calib_xy = json.load(f)
            print("ℹ️ calib_xy.json cargado")
    except Exception:
        print("ℹ️ no hay calib_xy.json, intentaré autocalibrar")

    sim = connect_to_coppelia()
    track_and_control(sim, calib_xy)


if __name__ == "__main__":
    main()

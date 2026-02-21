# calib.py
import cv2
import json
import numpy as np
import argparse
from dataclasses import dataclass


@dataclass
class CalibSpec:
    name: str
    out_json: str
    points_cm: list  # [(X,Y), ...] o [(X,Z), ...]
    axes: str        # "xy" o "xz"


def fit_affine_2d(px_points, cm_points):
    """
    Ajusta transformación afín:
      [u_cm, v_cm]^T = A [x_px, y_px, 1]^T
    Devuelve matriz 3x3 homogénea.
    """
    P = np.array(px_points, dtype=np.float32)  # Nx2
    C = np.array(cm_points, dtype=np.float32)  # Nx2

    if len(P) < 3:
        raise ValueError("Se requieren al menos 3 puntos para una afín (recomendado 6+).")

    N = len(P)
    M = np.zeros((2 * N, 6), dtype=np.float32)
    y = np.zeros((2 * N,), dtype=np.float32)

    for i, ((x, yp), (U, V)) in enumerate(zip(P, C)):
        M[2 * i]     = [x, yp, 1, 0, 0, 0]
        M[2 * i + 1] = [0, 0, 0, x, yp, 1]
        y[2 * i]     = U
        y[2 * i + 1] = V

    theta, *_ = np.linalg.lstsq(M, y, rcond=None)
    a, b, c, d, e, f = theta.tolist()

    T = np.array([
        [a, b, c],
        [d, e, f],
        [0, 0, 1]
    ], dtype=np.float32)
    return T


def reprojection_error(T, px_points, cm_points):
    P = np.array(px_points, dtype=np.float32)
    C = np.array(cm_points, dtype=np.float32)
    ones = np.ones((len(P), 1), dtype=np.float32)
    Ph = np.concatenate([P, ones], axis=1)  # Nx3
    Ch = (T @ Ph.T).T[:, :2]               # Nx2
    err = np.linalg.norm(Ch - C, axis=1)
    return float(np.mean(err)), err.tolist()


def click_points(image, required_n, window_name):
    pts = []
    img = image.copy()

    def on_mouse(event, x, y, flags, param):
        nonlocal pts, img
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((x, y))
            cv2.circle(img, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(img, str(len(pts)), (x + 8, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.imshow(window_name, img)

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)
    cv2.imshow(window_name, img)

    print(f"🖱️ Haz clic en {required_n} puntos EN ORDEN. Tecla: 'u' deshace, 'r' reinicia, 'q' sale.")
    while True:
        k = cv2.waitKey(30) & 0xFF
        if k == ord('q'):
            return None
        if k == ord('u') and pts:
            pts.pop()
            img = image.copy()
            for i, (xx, yy) in enumerate(pts, start=1):
                cv2.circle(img, (xx, yy), 5, (0, 0, 255), -1)
                cv2.putText(img, str(i), (xx + 8, yy - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.imshow(window_name, img)
        if k == ord('r'):
            pts = []
            img = image.copy()
            cv2.imshow(window_name, img)
        if len(pts) >= required_n:
            break

    return pts


def _ranges_and_centers(points_cm):
    xs = [float(p[0]) for p in points_cm]
    ys = [float(p[1]) for p in points_cm]
    x_min_cm, x_max_cm = float(min(xs)), float(max(xs))
    y_min_cm, y_max_cm = float(min(ys)), float(max(ys))
    x_center_cm = (x_min_cm + x_max_cm) / 2.0
    y_center_cm = (y_min_cm + y_max_cm) / 2.0
    return x_min_cm, x_max_cm, y_min_cm, y_max_cm, x_center_cm, y_center_cm


def run_calib(spec: CalibSpec, image, flip_x=True, flip_y=False, swap_xy=False):
    required_n = len(spec.points_cm)

    print(f"\n=== {spec.name.upper()} ===")
    print("Puntos en cm (en el orden que vas a clickear):")
    for i, p in enumerate(spec.points_cm, start=1):
        print(f"  {i:02d}. {spec.axes}={p}")

    pts_px = click_points(image, required_n, f"Calib {spec.name}")
    if pts_px is None:
        raise RuntimeError("Cancelado por el usuario (q).")

    T = fit_affine_2d(pts_px, spec.points_cm)
    mean_err, all_err = reprojection_error(T, pts_px, spec.points_cm)

    H, W = image.shape[:2]
    x_min_cm, x_max_cm, y_min_cm, y_max_cm, x_center_cm, y_center_cm = _ranges_and_centers(spec.points_cm)

    calib = {
        "T_pixels_to_cm": T.tolist(),
        "image_size": [W, H],
        "flip_x": bool(flip_x),
        "flip_y": bool(flip_y),
        "swap_xy": bool(swap_xy),
        "axes": spec.axes,
        "points_cm": spec.points_cm,
        "points_px": pts_px,
        "mean_reproj_err_cm": mean_err,
        "per_point_err_cm": all_err,
        "method": "manual_click_affine",

        # Extra útil: rangos y centro (para que yumi_control no use “29 cm mágicos”)
        "x_min_cm": x_min_cm,
        "x_max_cm": x_max_cm,
        "y_min_cm": y_min_cm,
        "y_max_cm": y_max_cm,
        "x_center_cm": x_center_cm,
        "y_center_cm": y_center_cm,
    }

    with open(spec.out_json, "w", encoding="utf-8") as f:
        json.dump(calib, f, indent=2, ensure_ascii=False)

    print(f"✅ Guardado: {spec.out_json}")
    print(f"📉 Error medio (cm): {mean_err:.3f}")
    cv2.destroyWindow(f"Calib {spec.name}")


def capture_frame(cam_index, warmup=20):
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(f"No pude abrir la cámara {cam_index}")
    for _ in range(warmup):
        cap.read()
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("No pude capturar frame")
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xy_cam", type=int, default=0, help="índice cámara para XY (top cam)")
    ap.add_argument("--xz_cam", type=int, default=1, help="índice cámara para XZ (client cam)")
    ap.add_argument("--only", choices=["xy", "xz", "both"], default="both")

    # Mantengo tu comportamiento típico: flip_x True por default (cámara espejada)
    ap.add_argument("--flip_x", action="store_true", default=True)
    ap.add_argument("--no_flip_x", action="store_true", help="desactiva flip_x")
    ap.add_argument("--flip_y", action="store_true", default=False)
    ap.add_argument("--swap_xy", action="store_true", default=False)

    args = ap.parse_args()
    flip_x = False if args.no_flip_x else bool(args.flip_x)

    # Ajusta estos puntos a tu tapete real
    xy_points = [
        (0, 0),
        (20, 0),
        (40, 0),
        (0, 30),
        (30, 30),
        (40, 58),
    ]

    xz_points = [
        (0, 0),
        (20, 0),
        (40, 0),
        (0, 15),
        (20, 15),
        (40, 28),
    ]

    specs = []
    if args.only in ("xy", "both"):
        specs.append(CalibSpec("xy", "calib_xy.json", xy_points, "xy"))
    if args.only in ("xz", "both"):
        specs.append(CalibSpec("xz", "calib_xz.json", xz_points, "xz"))

    frames = {}
    if args.only in ("xy", "both"):
        print("📷 Capturando frame para XY...")
        frames["xy"] = capture_frame(args.xy_cam)
    if args.only in ("xz", "both"):
        print("📷 Capturando frame para XZ...")
        frames["xz"] = capture_frame(args.xz_cam)

    for spec in specs:
        run_calib(spec, frames[spec.name], flip_x=flip_x, flip_y=args.flip_y, swap_xy=args.swap_xy)

    print("\n🎉 Listo. Ya tienes calib_xy.json / calib_xz.json con rangos y centros incluidos.")


if __name__ == "__main__":
    main()
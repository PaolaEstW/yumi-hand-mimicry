import cv2
import os

# === CONFIGURACIÓN ===
VIDEO_FOLDER = "videos"          # carpeta donde tienes tus .mp4, .mov, etc.
OUTPUT_FOLDER = "frames"         # carpeta de salida
EXTRACT_EVERY_N_FRAMES = 10      # cada cuántos frames quieres guardar (10 = ~3 FPS si tus videos son 30fps)
IMAGE_EXT = "jpg"                # "jpg" o "png"

# ======================
# Crear carpeta de salida
# ======================
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Obtener lista de videos
videos = [v for v in os.listdir(VIDEO_FOLDER) if v.lower().endswith((".mp4", ".mov", ".avi", ".mkv"))]

if not videos:
    print("⚠️ No se encontraron videos en la carpeta:", VIDEO_FOLDER)
    exit()

print(f"🎥 Encontrados {len(videos)} videos.")
print("📸 Extrayendo frames...")

# ======================
# Procesar cada video
# ======================
for video_name in videos:
    video_path = os.path.join(VIDEO_FOLDER, video_name)
    video_basename = os.path.splitext(video_name)[0]

    # Carpeta propia para los frames de este video
    video_output_folder = os.path.join(OUTPUT_FOLDER, video_basename)
    os.makedirs(video_output_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Error abriendo {video_name}")
        continue

    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Guardar solo algunos frames (control de densidad)
        if frame_count % EXTRACT_EVERY_N_FRAMES == 0:
            frame_path = os.path.join(video_output_folder, f"{video_basename}_frame_{saved_count}.{IMAGE_EXT}")
            cv2.imwrite(frame_path, frame)
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"✅ Video {video_name}: {saved_count} frames guardados en {video_output_folder}")

print("🏁 Listo. Puedes subir las carpetas a Roboflow.")

"""
Достаёт «скелет» руки (21 точка) из видео и сохраняет в файлы .npy.

Установка (один раз):
    pip install mediapipe opencv-python numpy

Запуск:
    python extract_hands.py путь/к/видео.mp4
    python extract_hands.py путь/к/папке_с_видео

Результат: папка "points" с файлами .npy.
В каждом файле таблица: строк = кадров в видео, столбцов = 63
(21 точка * 3 числа: x, y, z).
"""
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


def video_to_points(video_path):
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    # Создаём детектор заново для каждого видео, чтобы не тянуть состояние с прошлого
    with mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:  # видео закончилось
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)
            if result.multi_hand_landmarks:
                landmarks = result.multi_hand_landmarks[0].landmark
                h, w = frame.shape[:2]  # координаты в пикселях, чтобы форма руки не искажалась
                points = np.array([[p.x * w, p.y * h, p.z * w] for p in landmarks]).flatten()
            else:
                points = np.zeros(63)  # руку не нашли на этом кадре
            frames.append(points)
    cap.release()
    return np.array(frames, dtype=np.float32)


def main():
    if len(sys.argv) < 2:
        print("Укажи путь к видео или к папке с видео.")
        return

    source = Path(sys.argv[1])
    if source.is_dir():
        videos = sorted(list(source.rglob("*.mp4")) + list(source.rglob("*.avi")))
    else:
        videos = [source]

    out_dir = Path("points")
    out_dir.mkdir(exist_ok=True)

    for i, video in enumerate(videos, 1):
        out_file = out_dir / (video.stem + ".npy")
        if out_file.exists():  # уже обработано, пропускаем
            continue
        data = video_to_points(video)
        np.save(out_file, data)
        print(f"[{i}/{len(videos)}] {video.name}: кадров {len(data)}")


if __name__ == "__main__":
    main()

import os
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from prepare_data import fill_missing, normalize, resample   # та же подготовка, что при обучении
from train import GestureNet, feature_dim, features

MODEL_FILES = ["model_v4.pt", "model_v3.pt"]   # берём первую найденную
WINDOW = 50        # сколько последних кадров держим (около 1,5 секунды)
MIN_FRAMES = 20    # с какого количества кадров начинаем угадывать
MIN_CONF = 0.5     # ниже этой уверенности букву не показываем
EVERY = 3          # угадываем каждый N-й кадр, чтобы не грузить процессор

_fonts = {}


def get_font(size):
    """Шрифт с русскими буквами (в OpenCV их нет, поэтому рисуем через Pillow)."""
    if size not in _fonts:
        font = None
        for name in ("arial.ttf", "DejaVuSans.ttf"):
            try:
                font = ImageFont.truetype(name, size)
                break
            except OSError:
                pass
        _fonts[size] = font or ImageFont.load_default()
    return _fonts[size]


def put_text(img, text, xy, size=32, color=(255, 255, 255)):
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(pil).text(xy, text, font=get_font(size), fill=color)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def main():
    model_file = next((f for f in MODEL_FILES if os.path.exists(f)), None)
    if model_file is None:
        print("Не найден файл модели (model_v4.pt или model_v3.pt) в папке проекта.")
        return
    print("Загружена модель:", model_file)
    ckpt = torch.load(model_file, map_location="cpu")
    classes = ckpt["classes"]
    use_shape = ckpt.get("use_shape", False)   # у старой модели (v3) такого признака нет
    model = GestureNet(len(classes), in_dim=feature_dim(use_shape))
    model.load_state_dict(ckpt["model"])
    model.eval()

    def predict(buf):
        pts = fill_missing(np.array(buf, dtype=np.float32))
        if pts is None:
            return None
        x = torch.tensor(resample(normalize(pts))[None])
        with torch.no_grad():
            return torch.softmax(model(features(x, use_shape)), dim=1)[0]

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Не удалось открыть камеру. Закрой другие программы, которые её используют.")
        return

    buffer = deque(maxlen=WINDOW)
    history = deque(maxlen=3)   # последние 3 ответа: показываем букву, только если они совпали
    shown, top3 = "", []
    frame_i = no_hand = 0
    # По проверке: правая рука узнаётся, когда в сеть идёт зеркальная картинка (ВКЛ).
    # Если показываешь левой рукой — нажми пробел, чтобы выключить зеркало.
    flip_input = True
    mp_hands = mp.solutions.hands

    with mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                        min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if flip_input:
                frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if result.multi_hand_landmarks:
                lm = result.multi_hand_landmarks[0]
                # координаты в пикселях — так же, как при подготовке данных
                buffer.append(np.array([[p.x * w, p.y * h, p.z * w] for p in lm.landmark]).flatten())
                no_hand = 0
                mp.solutions.drawing_utils.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
            else:
                buffer.append(np.zeros(63))
                no_hand += 1
                if no_hand > 10:   # руку убрали -> начинаем с чистого листа
                    buffer.clear()
                    history.clear()
                    shown, top3 = "", []

            frame_i += 1
            if len(buffer) >= MIN_FRAMES and frame_i % EVERY == 0 and no_hand <= 10:
                arr = np.array(buffer)
                if (np.abs(arr).sum(axis=1) > 0).mean() >= 0.6:   # рука видна хотя бы в 60% кадров
                    probs = predict(arr)
                    if probs is not None:
                        p, idx = torch.topk(probs, 3)
                        top3 = [(classes[i], float(v)) for v, i in zip(p, idx)]
                        history.append(int(idx[0]))
                        if len(history) == 3 and len(set(history)) == 1 and float(p[0]) >= MIN_CONF:
                            name = classes[int(idx[0])]
                            shown = "—" if name == "no_event" else name

            if not flip_input:
                frame = cv2.flip(frame, 1)   # на экране всегда зеркальный вид, как в селфи
            cv2.rectangle(frame, (0, 0), (w, 150), (0, 0, 0), -1)
            frame = put_text(frame, shown or "?", (20, 15), size=110, color=(80, 255, 80))
            for k, (name, v) in enumerate(top3):
                frame = put_text(frame, f"{name}  {v:.0%}", (260, 10 + k * 45), size=36)
            frame = put_text(frame, f"Зеркальный вход (пробел): {'ВКЛ' if flip_input else 'выкл'}",
                             (20, h - 45), size=26, color=(255, 255, 0))
            cv2.imshow("Алфавит жестов (выход: Esc)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == 32:   # пробел
                flip_input = not flip_input
                buffer.clear()
                history.clear()
                shown, top3 = "", []

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
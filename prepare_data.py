"""
Готовит данные для нейросети: склеивает «скелеты» (папка points) с буквами из annotations.tsv.

Запуск:
    python prepare_data.py путь\к\annotations.tsv

Результат: файл data.npz (учебная, проверочная и тестовая части + список классов).
"""
import csv
import sys
from pathlib import Path

import numpy as np

FRAMES = 32          # до скольки кадров приводим каждое видео
POINTS_DIR = Path("points")
VAL_SHARE = 0.10     # доля людей из train, уходящая в проверочную часть


def fill_missing(pts):
    """Кадры, где руку не нашли (нули), заменяем ближайшим кадром с рукой."""
    ok = np.abs(pts).sum(axis=1) > 0
    if not ok.any():
        return None
    idx = np.where(ok, np.arange(len(pts)), -1)
    idx = np.maximum.accumulate(idx)   # тянем последний найденный кадр вперёд
    idx[idx < 0] = np.argmax(ok)       # в начале берём первый найденный
    return pts[idx]


def normalize(pts):
    """Запястье -> в ноль, размер кисти -> в единицу (чтобы не зависело от положения и расстояния)."""
    p = pts.reshape(-1, 21, 3).copy()
    p -= p[:, 0:1, :]                                   # точка 0 = запястье
    size = np.median(np.linalg.norm(p[:, 9, :2], axis=1))  # запястье -> основание среднего пальца
    p /= max(size, 1e-6)
    return p.reshape(len(p), 63)


def resample(pts, n=FRAMES):
    """Приводим к ровно n кадрам: длинные прореживаем, короткие растягиваем."""
    idx = np.linspace(0, len(pts) - 1, n).round().astype(int)
    return pts[idx]


def main():
    if len(sys.argv) < 2:
        print("Укажи путь к annotations.tsv")
        return

    with open(sys.argv[1], encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    classes = sorted({r["text"] for r in rows})
    class_id = {c: i for i, c in enumerate(classes)}

    X, y, users, is_train = [], [], [], []
    missing = no_hand = 0
    for r in rows:
        path = POINTS_DIR / (r["attachment_id"] + ".npy")
        if not path.exists():
            missing += 1
            continue
        pts = fill_missing(np.load(path))
        if pts is None:
            no_hand += 1
            continue
        X.append(resample(normalize(pts)))
        y.append(class_id[r["text"]])
        users.append(r["user_id"])
        is_train.append(r["train"] == "True")

    print(f"Строк в разметке: {len(rows)}, использовано: {len(X)}, "
          f"нет файла: {missing}, рука не найдена: {no_hand}")
    if not X:
        print("Ни одного файла не найдено. Проверь, что папка points лежит рядом и в ней есть .npy.")
        return

    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    users = np.array(users)
    is_train = np.array(is_train)

    # проверочная часть: отдельные люди из train (чтобы модель не «подглядывала»)
    rng = np.random.default_rng(0)
    train_users = np.unique(users[is_train])
    val_users = rng.choice(train_users, max(1, int(len(train_users) * VAL_SHARE)), replace=False)
    is_val = is_train & np.isin(users, val_users)
    is_tr = is_train & ~is_val
    is_test = ~is_train

    np.savez("data.npz",
             X_train=X[is_tr], y_train=y[is_tr],
             X_val=X[is_val], y_val=y[is_val],
             X_test=X[is_test], y_test=y[is_test],
             classes=np.array(classes))
    print(f"Обучение: {is_tr.sum()}, проверка: {is_val.sum()}, тест: {is_test.sum()}, классов: {len(classes)}")
    print("Сохранено в data.npz")


if __name__ == "__main__":
    main()

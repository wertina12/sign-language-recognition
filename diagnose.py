import csv
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
POINTS = Path("points")


def hand_stats(pts):
    """По одному видео: доля кадров с рукой, дрожание точек, размер кисти (пиксели)."""
    ok = np.abs(pts).sum(axis=1) > 0
    share = ok.mean() if len(ok) else 0.0
    jitter = size = np.nan
    if ok.sum() >= 3:
        p = pts[ok].reshape(-1, 21, 3)
        p = p - p[:, 0:1]
        size = np.median(np.linalg.norm(p[:, 9, :2], axis=1))      # запястье -> основание среднего пальца
        pn = (p / max(size, 1e-6)).reshape(len(p), -1)
        consecutive = np.diff(np.where(ok)[0]) == 1                  # только соседние кадры с рукой
        steps = np.abs(np.diff(pn, axis=0)).mean(axis=1)
        if consecutive.any():
            jitter = steps[consecutive].mean()
    return share, jitter, size


def part1(tsv):
    rows = list(csv.DictReader(open(tsv, encoding="utf-8"), delimiter="\t"))
    stats = defaultdict(list)
    for r in rows:
        path = POINTS / (r["attachment_id"] + ".npy")
        if path.exists():
            stats[r["text"]].append(hand_stats(np.load(path)))

    table = []
    for letter, items in stats.items():
        share = np.array([s[0] for s in items])
        table.append((letter, len(items), share.mean() * 100, (share < 0.8).mean() * 100,
                      np.nanmean([s[1] for s in items]), np.nanmedian([s[2] for s in items])))
    table.sort(key=lambda t: t[2])

    allshare = np.concatenate([[s[0] for s in v] for v in stats.values()])
    print(f"ЧАСТЬ 1. Как MediaPipe находит руку (всего видео: {len(allshare)}, "
          f"рука видна в среднем в {allshare.mean() * 100:.0f}% кадров)\n")
    print("буква | видео | рука в кадрах, % | видео с рукой <80% кадров, % | дрожание | размер кисти, px")
    for letter, n, share, bad, jit, size in table:
        print(f"{letter:>5} | {n:5d} | {share:15.0f} | {bad:27.0f} | {jit:8.3f} | {size:8.0f}")


def part2():
    d = np.load("data.npz")
    classes = [str(c) for c in d["classes"]]
    X = np.concatenate([d["X_train"], d["X_val"], d["X_test"]])
    y = np.concatenate([d["y_train"], d["y_val"], d["y_test"]])
    feat = X.mean(axis=1)                                            # средняя поза каждого видео
    ids = [i for i in range(len(classes)) if (y == i).sum() > 1]
    means = {i: feat[y == i].mean(axis=0) for i in ids}
    within = np.mean([feat[y == i].std(axis=0).mean() for i in ids])  # обычный разброс внутри одной буквы

    pairs = []
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            i, j = ids[a], ids[b]
            dist = np.linalg.norm(means[i] - means[j]) / np.sqrt(feat.shape[1])
            pairs.append((dist / within, classes[i], classes[j]))
    pairs.sort()

    print("\n\nЧАСТЬ 2. Какие буквы «скелеты» различают хуже всего")
    print("(число = расстояние между буквами / обычный разброс внутри буквы; чем меньше, тем больше буквы похожи;")
    print(" около 1 и меньше — по средней позе их почти не отличить)\n")
    for ratio, a, b in pairs[:15]:
        print(f"  {a} и {b}: {ratio:.2f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Укажи путь к annotations.tsv")
    else:
        part1(sys.argv[1])
        part2()

import math

import numpy as np
import torch
import torch.nn as nn

EPOCHS = 100
BATCH = 64
LR = 1e-3
PATIENCE = 20   # сколько эпох ждать улучшения, прежде чем остановиться

device = "cuda" if torch.cuda.is_available() else "cpu"

# Пальцы в MediaPipe: (основание, (следующие три точки)). Большой, указательный, средний, безымянный, мизинец.
FINGERS = [(1, (2, 3, 4)), (5, (6, 7, 8)), (9, (10, 11, 12)), (13, (14, 15, 16)), (17, (18, 19, 20))]
# Цепочки точек от запястья до кончика каждого пальца (для расчёта углов сгибания)
CHAINS = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12), (0, 13, 14, 15, 16), (0, 17, 18, 19, 20)]
TIPS = [4, 8, 12, 16, 20]

USE_SHAPE = True            # добавлять ли признаки формы кисти (углы пальцев, расстояния)
MODEL_FILE = "model_v4.pt"


def shape_features(p):
    """Форма кисти на каждом кадре. p: (батч, кадры, 21, 3), запястье в нуле, размер кисти = 1.
    Даёт 32 числа: 15 углов сгибания пальцев, 10 расстояний между кончиками,
    5 расстояний кончик-запястье, 2 расстояния от большого пальца до основания указательного и среднего."""
    feats = []
    for chain in CHAINS:
        for k in range(1, 4):                       # три сустава на каждом пальце
            a, b, c = chain[k - 1], chain[k], chain[k + 1]
            v1 = p[:, :, a] - p[:, :, b]
            v2 = p[:, :, c] - p[:, :, b]
            cos = (v1 * v2).sum(-1) / (v1.norm(dim=-1) * v2.norm(dim=-1) + 1e-6)
            feats.append(cos)                       # косинус угла: 1 = палец выпрямлен, -1 = согнут
    for i in range(5):
        for j in range(i + 1, 5):
            feats.append((p[:, :, TIPS[i]] - p[:, :, TIPS[j]]).norm(dim=-1))
    for t in TIPS:
        feats.append(p[:, :, t].norm(dim=-1))
    for m in (5, 9):
        feats.append((p[:, :, 4] - p[:, :, m]).norm(dim=-1))
    return torch.stack(feats, dim=-1)               # (батч, кадры, 32)


def feature_dim(use_shape):
    return 190 if use_shape else 126


def features(x, use_shape=False):
    """Положения точек (63) [+ форма кисти (32)] и их скорость между кадрами."""
    base = x
    if use_shape:
        b, t, _ = x.shape
        base = torch.cat([x, shape_features(x.reshape(b, t, 21, 3))], dim=2)
    vel = torch.zeros_like(base)
    vel[:, 1:] = base[:, 1:] - base[:, :-1]
    return torch.cat([base, vel], dim=2)


class GestureNet(nn.Module):
    """Вход: (батч, 32 кадра, 126 чисел). Выход: баллы по каждой букве."""

    def __init__(self, n_classes, in_dim=126, hidden=128):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)           # выравниваем масштаб положений и скоростей
        # LSTM читает кадры по порядку и запоминает, что было раньше -> видит движение
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=2, batch_first=True,
                            dropout=0.3, bidirectional=True)
        self.head = nn.Sequential(
            nn.Dropout(0.4),                       # против заучивания наизусть
            nn.Linear(hidden * 2, n_classes),
        )

    def forward(self, x):
        out, _ = self.lstm(self.norm(x))           # (батч, кадры, hidden*2)
        return self.head(out.mean(dim=1))          # усредняем по времени


def temporal_jitter(x):
    """Случайно обрезаем начало и конец видео (до 15%) и растягиваем обратно до 32 кадров."""
    b, t, _ = x.shape
    lo = torch.rand(b, device=x.device) * 0.15 * (t - 1)
    hi = (t - 1) - torch.rand(b, device=x.device) * 0.15 * (t - 1)
    steps = torch.linspace(0, 1, t, device=x.device)[None, :]
    pos = lo[:, None] + (hi - lo)[:, None] * steps
    idx = pos.round().long().clamp(0, t - 1)
    return torch.gather(x, 1, idx[:, :, None].expand(-1, -1, x.shape[2]))


def augment(x):
    """Случайные искажения «скелета»: сдвиг по времени, поворот, растяжение, шум."""
    x = temporal_jitter(x)
    b, t, _ = x.shape
    pts = x.reshape(b, t, 21, 3).clone()
    # зеркальное отражение (в 30% случаев): как будто жест показан другой рукой
    flip = (torch.rand(b, device=x.device) < 0.3).view(b, 1, 1)
    pts[..., 0] = torch.where(flip, -pts[..., 0], pts[..., 0])
    # случайная длина каждого пальца (±10%): у людей пальцы разной длины
    for base, tips in FINGERS:
        s = 1 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.2
        base_pt = pts[:, :, base:base + 1, :]
        pts[:, :, list(tips), :] = base_pt + (pts[:, :, list(tips), :] - base_pt) * s
    # поворот в плоскости картинки (±15°)
    ang = (torch.rand(b, device=x.device) - 0.5) * 2 * math.radians(15)
    c, s = torch.cos(ang).view(b, 1, 1), torch.sin(ang).view(b, 1, 1)
    px, py = pts[..., 0].clone(), pts[..., 1].clone()
    pts[..., 0] = c * px - s * py
    pts[..., 1] = s * px + c * py
    # растяжение по каждой оси отдельно (±10%) — как будто рука снята под другим углом
    pts = pts * (1 + (torch.rand(b, 1, 1, 3, device=x.device) - 0.5) * 0.2)
    pts = pts + torch.randn_like(pts) * 0.005
    return pts.reshape(b, t, 63)


def accuracy(model, X, y):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            preds.append(model(features(X[i:i + 256], USE_SHAPE)).argmax(1))
    preds = torch.cat(preds)
    return (preds == y).float().mean().item(), preds


def main():
    d = np.load("data.npz")
    classes = [str(c) for c in d["classes"]]
    Xtr, ytr = torch.tensor(d["X_train"]).to(device), torch.tensor(d["y_train"]).to(device)
    Xva, yva = torch.tensor(d["X_val"]).to(device), torch.tensor(d["y_val"]).to(device)
    Xte, yte = torch.tensor(d["X_test"]).to(device), torch.tensor(d["y_test"]).to(device)
    print(f"Устройство: {device}. Обучение: {len(Xtr)}, проверка: {len(Xva)}, тест: {len(Xte)}")

    model = GestureNet(len(classes), in_dim=feature_dim(USE_SHAPE)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    best, wait = 0.0, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(Xtr), device=device)
        total = 0.0
        for i in range(0, len(Xtr), BATCH):
            idx = perm[i:i + BATCH]
            loss = loss_fn(model(features(augment(Xtr[idx]), USE_SHAPE)), ytr[idx])  # угадали -> ошиблись -> исправились
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val_acc, _ = accuracy(model, Xva, yva)
        sched.step(val_acc)
        print(f"Эпоха {epoch:3d} | ошибка {total / len(Xtr):.3f} | точность на проверке {val_acc:.3f}")

        if val_acc > best:
            best, wait = val_acc, 0
            torch.save({"model": model.state_dict(), "classes": classes, "use_shape": USE_SHAPE}, MODEL_FILE)
        else:
            wait += 1
            if wait >= PATIENCE:
                print("Точность перестала расти, останавливаемся.")
                break

    # финальная проверка на тестовых данных (люди, которых сеть не видела)
    ckpt = torch.load(MODEL_FILE, map_location=device)
    model.load_state_dict(ckpt["model"])
    test_acc, preds = accuracy(model, Xte, yte)
    print(f"\nТОЧНОСТЬ НА ТЕСТЕ: {test_acc:.3f}")

    per_class = []
    for i, name in enumerate(classes):
        m = yte == i
        if m.any():
            per_class.append((name, (preds[m] == i).float().mean().item()))
    per_class.sort(key=lambda t: t[1])
    print("Самые трудные буквы:", ", ".join(f"{n} ({a:.2f})" for n, a in per_class[:8]))


if __name__ == "__main__":
    main()
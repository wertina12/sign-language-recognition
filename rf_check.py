
import numpy as np
from sklearn.ensemble import RandomForestClassifier

d = np.load("data.npz")
classes = [str(c) for c in d["classes"]]


def make(X, movement):
    mean = X.mean(axis=1)                      # (видео, 63)
    if not movement:
        return mean
    return np.concatenate([mean, X.std(axis=1), X[:, 0], X[:, -1]], axis=1)


for name, movement in [("только поза", False), ("поза + движение", True)]:
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                class_weight="balanced", random_state=0)
    rf.fit(make(d["X_train"], movement), d["y_train"])
    pred = rf.predict(make(d["X_test"], movement))
    acc = (pred == d["y_test"]).mean()
    print(f"\nRandom Forest, {name}: точность на тесте {acc:.3f}")

    per_class = []
    for i, c in enumerate(classes):
        m = d["y_test"] == i
        if m.any():
            per_class.append((c, (pred[m] == i).mean()))
    per_class.sort(key=lambda t: t[1])
    print("Самые трудные буквы:", ", ".join(f"{n} ({a:.2f})" for n, a in per_class[:8]))
"""Usage:
  python main.py eval                         train on 3 days, test on 3 other days
  python main.py select                       how the features were chosen
  python main.py demo
  python main.py define photo.jpg             drag a box on each bay, Enter after each, Esc to finish
  python main.py video clip.mp4               occupancy of your own fixed-camera clip
"""
import argparse
import itertools
import json

import cv2
import numpy as np

import parking
from utils import caption, fit, read, row, save_gif, save_results


def load(split):
    bays = json.load(open("bays.json"))
    data = [d for d in json.load(open("labels.json")) if d["split"] == split]
    for d in data:
        img = read("data/" + d["file"])
        yield d, img, bays, [d["occupied"].get(k) for k in bays]


def training_rows():
    X, y, day = [], [], []
    for d, img, bays, t in load("train"):
        ok = np.array([v is not None for v in t])
        X.append(parking.features(img, bays)[ok])
        y += [v for v in t if v is not None]
        day += [d["day"]] * int(ok.sum())
    return np.vstack(X), np.array(y), np.array(day)


def select():
    """Leave-one-day-out search over feature subsets. The test days are never touched."""
    X, y, day = training_rows()
    res = []
    for n in range(1, X.shape[1] + 1):
        for s in map(list, itertools.combinations(range(X.shape[1]), n)):
            acc = [((parking.Logistic().fit(X[day != k][:, s], y[day != k]).prob(X[day == k][:, s]) > 0.5) == y[day == k]).mean() for k in sorted(set(day))]
            res.append((np.mean(acc), s))
    for acc, s in sorted(res, reverse=True, key=lambda r: r[0])[:5]:
        print(f"{100 * acc:.1f} %  ", ", ".join(parking.NAMES[i] for i in s), s)


def train():
    X, y, _ = training_rows()
    m = parking.Logistic().fit(X[:, parking.USE], y)
    m.save("model.npz")
    # One-cue baseline: best single threshold on edge density.
    th = np.linspace(0, X[:, 0].max(), 200)
    return m, th[np.argmax([((X[:, 0] > t) == y).mean() for t in th])]


def evaluate():
    m, th = train()
    rec = []
    for d, img, bays, t in load("test"):
        X = parking.features(img, bays)
        for a, b, v in zip(m.prob(X[:, parking.USE]) > 0.5, X[:, 0] > th, t):
            if v is not None:
                rec.append((d["weather"], a, b, v))
    w = np.array([r[0] for r in rec])
    a, b, v = (np.array([r[i] for r in rec]).astype(int) for i in (1, 2, 3))
    tp = ((a == 1) & (v == 1)).sum()
    save_results({"bays": len(bays), "test_bay_readings": len(v), "accuracy_pct": round(100 * (a == v).mean(), 1),
                  "accuracy_edge_density_only_pct": round(100 * (b == v).mean(), 1), "always_guess_majority_pct": round(100 * max(v.mean(), 1 - v.mean()), 1),
                  "occupied_precision": round(tp / a.sum(), 3), "occupied_recall": round(tp / v.sum(), 3),
                  "accuracy_by_weather_pct": {k: round(100 * (a == v)[w == k].mean(), 1) for k in sorted(set(w))}})


def demo():
    m, _ = train()
    days = {}
    for d, img, bays, t in load("test"):
        o = (m.prob(parking.features(img, bays)[:, parking.USE]) > 0.5).astype(int)
        days.setdefault((d["weather"], d["day"]), []).append((d, img, o, t, bays))
    fr = []
    for (weather, day), items in days.items():
        for n in range(1, len(items) + 1, 3):
            d, img, o, t, bays = items[n - 1]
            ch = np.full((375, 420, 3), 255, np.uint8)
            xs = lambda i: int(50 + 350 * i / max(1, len(items) - 1))
            for f in (0, 0.5, 1):
                yy = int(330 - 280 * f)
                cv2.line(ch, (50, yy), (400, yy), (225, 225, 225), 1)
                cv2.putText(ch, f"{int(100 * f)}%", (8, yy + 5), 0, 0.45, (90, 90, 90), 1, cv2.LINE_AA)
            for i in range(1, n):
                for c, get in (((170, 170, 170), lambda z: np.mean([v for v in z[3] if v is not None])), ((190, 110, 30), lambda z: np.mean([a for a, v in zip(z[2], z[3]) if v is not None]))):
                    cv2.line(ch, (xs(i - 1), int(330 - 280 * get(items[i - 1]))), (xs(i), int(330 - 280 * get(items[i]))), c, 2, cv2.LINE_AA)
            cv2.putText(ch, "measured", (60, 30), 0, 0.5, (190, 110, 30), 1, cv2.LINE_AA)
            cv2.putText(ch, "truth", (160, 30), 0, 0.5, (140, 140, 140), 1, cv2.LINE_AA)
            for i in (0, len(items) - 1):
                cv2.putText(ch, items[i][0]["time"], (xs(i) - 20, 355), 0, 0.45, (90, 90, 90), 1, cv2.LINE_AA)
            fr.append(row([caption(cv2.resize(parking.draw(img, bays, o, t), (500, 375)), f"{weather} {day} {d['time']}   free: {int((o == 0).sum())} of {len(o)}"), caption(ch, "Occupancy over the day")], 409))
    save_gif(fr, ms=450, width=920)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["eval", "select", "demo", "define", "video"])
    ap.add_argument("path", nargs="?")
    a = ap.parse_args()
    if a.cmd == "define":
        img = fit(read(a.path), width=1000)
        boxes = cv2.selectROIs("bays", img)
        json.dump({str(i + 1): [int(v) for v in b] for i, b in enumerate(boxes)}, open("my_bays.json", "w"))
        print("wrote my_bays.json")
    elif a.cmd == "video":
        bays, m, sm = json.load(open("my_bays.json")), parking.Logistic.load("model.npz"), parking.Smoother()
        cap, log = cv2.VideoCapture(a.path), []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            o = sm.step((m.prob(parking.features(fit(f, width=1000), bays)[:, parking.USE]) > 0.5).astype(int))
            log.append(int(o.sum()))
        print(f"frames {len(log)}, occupied at the end {log[-1] if log else 0} of {len(bays)}")
        np.savetxt("occupancy.csv", log, fmt="%d")
    else:
        {"eval": evaluate, "select": select, "demo": demo}[a.cmd]()

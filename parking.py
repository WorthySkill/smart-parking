"""Per-bay occupancy from one fixed camera: texture and colour cues plus a tiny logistic model."""
import cv2
import numpy as np

NAMES = ["edge density", "gradient energy", "brightness spread", "colour spread", "distance to asphalt", "dark share"]
# Chosen by leave-one-day-out accuracy on the training days (python main.py select).
USE = [0, 1, 3]


def asphalt(img, bays):
    """Reference road colour for this frame: median of the smoothest bays."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    s = []
    for x, y, w, h in bays.values():
        p = lab[y:y + h, x:x + w].reshape(-1, 3)
        s.append((p[:, 0].std(), *np.median(p, 0)))
    s = np.array(sorted(s))[: max(3, len(s) // 5)]
    return lab, np.median(s[:, 1:], 0)


def normalise(img, bays):
    """Bring the asphalt to one brightness, so dusk and noon give comparable edges."""
    for _ in range(2):
        _, road = asphalt(img, bays)
        g = np.log(105 / 255) / np.log(np.clip(road[0], 8, 245) / 255)
        img = cv2.LUT(img, np.uint8(np.round(255 * (np.arange(256) / 255.0) ** np.clip(g, 0.35, 2.0))))
    return img


def features(img, bays):
    """One row per bay. All cues are relative to the frame, so sun and rain matter less."""
    img = normalise(img, bays)
    lab, road = asphalt(img, bays)
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    e = cv2.Canny(g, 50, 130)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    rows = []
    for x, y, w, h in bays.values():
        m = 0.14  # ignore the outer rim, where the neighbour's car leans in
        a, b, c, d = int(y + m * h), int(y + h - m * h), int(x + m * w), int(x + w - m * w)
        L = lab[a:b, c:d].reshape(-1, 3)
        dist = np.linalg.norm((L - road) * (0.5, 1.5, 1.5), axis=1)
        rows.append([(e[a:b, c:d] > 0).mean() * 10, np.log1p(mag[a:b, c:d].mean()), L[:, 0].std() / 20,
                     (L[:, 1].std() + L[:, 2].std()) / 6, np.log1p(dist.mean()), (L[:, 0] < road[0] * 0.5).mean() * 5])
    return np.array(rows)


class Logistic:
    """Plain logistic regression by Newton steps, small enough to read in one go."""
    def fit(self, X, y, l2=1.0):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        A = np.c_[(X - self.mu) / self.sd, np.ones(len(X))]
        w = np.zeros(A.shape[1])
        for _ in range(25):
            p = 1 / (1 + np.exp(-A @ w))
            w -= np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A + l2 * np.eye(len(w)), A.T @ (p - y) + l2 * w)
        self.w = w
        return self

    def prob(self, X):
        return 1 / (1 + np.exp(-np.c_[(X - self.mu) / self.sd, np.ones(len(X))] @ self.w))

    def save(self, path):
        np.savez(path, mu=self.mu, sd=self.sd, w=self.w)

    @classmethod
    def load(cls, path):
        m, d = cls(), np.load(path)
        m.mu, m.sd, m.w = d["mu"], d["sd"], d["w"]
        return m


class Smoother:
    """Temporal smoothing for video: a bay flips only after k agreeing frames."""
    def __init__(self, k=5):
        self.k, self.state, self.run = k, None, None

    def step(self, occ):
        if self.state is None:
            self.state, self.run = occ.copy(), np.zeros(len(occ), int)
        self.run = np.where(occ != self.state, self.run + 1, 0)
        flip = self.run >= self.k
        self.state = np.where(flip, occ, self.state)
        self.run[flip] = 0
        return self.state


def draw(img, bays, occ, truth=None):
    v = img.copy()
    for i, (k, (x, y, w, h)) in enumerate(bays.items()):
        c = (50, 50, 225) if occ[i] else (80, 190, 70)
        cv2.rectangle(v, (x + 3, y + 3), (x + w - 3, y + h - 3), c, 2)
        if truth is not None and truth[i] is not None and truth[i] != occ[i]:
            cv2.rectangle(v, (x - 1, y - 1), (x + w + 1, y + h + 1), (0, 220, 255), 2)
    return v

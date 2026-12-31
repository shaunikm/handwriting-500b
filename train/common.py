"""Shared helpers: EMNIST loading (digits + capitals, split by writer), PNG writing, the judge network."""
import os, struct, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
NAMES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"   # label ids as in EMNIST ByClass
SETS = {"letters": list(range(10, 36)), "all": list(range(36))}


def emnist():
    """x uint8 [N,28,28] (upright), y label 0..35, w writer id, ho bool = writer is held out."""
    return (np.load(DATA + "/x.npy", mmap_mode="r"), np.load(DATA + "/y.npy"), np.load(DATA + "/w.npy"), np.load(DATA + "/ho.npy"))


def pick(y, ho, held_out, n, classes=range(36), seed=0):
    """Up to n indices per class from the held-in or held-out part, in a fixed random order."""
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(np.where((y == c) & (ho == held_out))[0])[:n] for c in classes])


def png(path, a):
    """Write a uint8 grayscale [H,W] or RGB [H,W,3] array as PNG."""
    a = np.asarray(a, np.uint8)
    ct = 0 if a.ndim == 2 else 2
    h, w = a.shape[:2]
    m = lambda t, e: struct.pack(">I", len(e)) + t + e + struct.pack(">I", zlib.crc32(t + e))
    rows = b"".join(b"\0" + r.tobytes() for r in a)
    open(path, "wb").write(b"\x89PNG\r\n\x1a\n" + m(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ct, 0, 0, 0))
                           + m(b"IDAT", zlib.compress(rows, 9)) + m(b"IEND", b""))


def grid(imgs, cols, scale=3, pad=2, invert=True):
    """imgs: [N,28,28] floats in [0,1] -> uint8 grid image (black ink on white if invert)."""
    imgs = np.clip(np.asarray(imgs, float), 0, 1)
    n, h, w = imgs.shape
    rows = -(-n // cols)
    g = np.zeros((rows * (h + pad) + pad, cols * (w + pad) + pad))
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        g[pad + r * (h + pad):pad + r * (h + pad) + h, pad + c * (w + pad):pad + c * (w + pad) + w] = im
    g = (1 - g if invert else g) * 255
    return np.kron(g, np.ones((scale, scale))).astype(np.uint8)


def judge_net(nc=36):
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
        nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
        nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 49, 128), nn.ReLU(),  # index 16 = features
        nn.Linear(128, nc))


class Judge:
    """Frozen judge: logits over the 36 labels and 128-d penultimate features for [N,28,28] images in [0,1]."""

    def __init__(self, path=None):
        import torch
        self.t = torch
        self.net = judge_net()
        self.net.load_state_dict(torch.load(path or os.path.join(DATA, "judge.pt"), map_location="cpu"))
        self.net.eval()

    def __call__(self, x):
        t = self.t
        feats, logits = [], []
        with t.no_grad():
            for i in range(0, len(x), 1000):
                h = t.tensor(np.asarray(x[i:i + 1000], np.float32))[:, None]
                h = self.net[:-1](h)
                feats.append(h.numpy())
                logits.append(self.net[-1](h).numpy())
        return np.concatenate(logits), np.concatenate(feats)

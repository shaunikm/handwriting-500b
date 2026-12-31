"""Data prep : EMNIST ByClass -> digits and capitals, upright, with writer ids and a writer-disjoint hold-out.

EMNIST (Cohen, Afshar, Tapson, van Schaik 2017, arXiv:1702.05373) is derived from NIST Special Database 19.
The MATLAB-format files are used because they carry the writer id of every character.
Writes data/x.npy, y.npy, w.npy, ho.npy and work/data_samples.png.
"""
import io, os, sys, zipfile, urllib.request, numpy as np
import os
from common import DATA, NAMES, png, grid

os.makedirs(DATA, exist_ok=True); os.makedirs("work", exist_ok=True)

URL = "https://biometrics.nist.gov/cs_links/EMNIST/matlab.zip"
CAP = {True: 8000, False: 16000}  # per class cap: digits, letters (ByClass is very unbalanced)
raw = DATA + "/matlab.zip"
if not os.path.exists(raw):
    print("downloading", URL, flush=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as r, open(raw + ".part", "wb") as f:
        while True:
            b = r.read(1 << 24)
            if not b: break
            f.write(b)
    os.rename(raw + ".part", raw)
print("zip bytes", os.path.getsize(raw), flush=True)
from scipy.io import loadmat
z = zipfile.ZipFile(raw); print([i.filename for i in z.infolist()])
name = [i.filename for i in z.infolist() if "byclass" in i.filename][0]
m = loadmat(io.BytesIO(z.read(name)))["dataset"][0, 0]
X, Y, W, S = [], [], [], []
for si, split in enumerate(["train", "test"]):
    d = m[split][0, 0]; y = d["labels"].ravel().astype(np.int64); w = d["writers"].ravel().astype(np.int64)
    print(split, d["images"].shape, "labels", y.min(), y.max(), "writers", len(np.unique(w)), flush=True)
    k = y < 36
    X.append(d["images"][k]); Y.append(y[k]); W.append(w[k]); S.append(np.full(k.sum(), si))
print("mapping", m["mapping"][:12].tolist(), m["mapping"][34:38].tolist())
X = np.concatenate(X); Y = np.concatenate(Y); W = np.concatenate(W); S = np.concatenate(S)
wtr, wte = set(W[S == 0].tolist()), set(W[S == 1].tolist())
print("writers train", len(wtr), "test", len(wte), "in both", len(wtr & wte))
# own split: 15% of writers are held out entirely
rng = np.random.default_rng(0); uw = np.unique(W); held = set(rng.permutation(uw)[:int(.15 * len(uw))].tolist())
ho = np.array([w in held for w in W.tolist()])
keep = np.concatenate([rng.permutation(np.where(Y == c)[0])[:CAP[c < 10]] for c in range(36)]); keep.sort()
X = X[keep].reshape(-1, 28, 28).transpose(0, 2, 1).copy(); Y = Y[keep]; W = W[keep]; ho = ho[keep]
np.save(DATA + "/x.npy", X); np.save(DATA + "/y.npy", Y); np.save(DATA + "/w.npy", W); np.save(DATA + "/ho.npy", ho)
print("kept", X.shape, "held-out share", ho.mean(), "writers kept", len(np.unique(W)), "held-out writers", len(np.unique(W[ho])))
for c in range(36): print(NAMES[c], "held-in", int(((Y == c) & ~ho).sum()), "held-out", int(((Y == c) & ho).sum()))
png("work/data_samples.png", grid(np.concatenate([X[(Y == c) & ~ho][:24] for c in range(36)]) / 255., 24, 2))

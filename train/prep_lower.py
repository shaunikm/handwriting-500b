"""Lowercase letters from EMNIST ByClass (labels 36..61 = a..z), upright, with writer ids and the SAME writer hold-out
as the digits and capitals (held-out writers are read from the existing files; unknown writers are dropped).
Writes words_lx.npy, words_ly.npy, words_lw.npy, words_lho.npy to the data volume and work/words_lower_samples.png.
"""
import io, zipfile, numpy as np
from scipy.io import loadmat
from common import DATA, png, grid

CAP = 6000
w0 = np.load(DATA + "/w.npy"); ho0 = np.load(DATA + "/ho.npy"); held = set(np.unique(w0[ho0]).tolist()); known = set(np.unique(w0).tolist())
z = zipfile.ZipFile(DATA + "/matlab.zip"); name = [i.filename for i in z.infolist() if "byclass" in i.filename][0]
m = loadmat(io.BytesIO(z.read(name)))["dataset"][0, 0]; X, Y, W = [], [], []
for split in ["train", "test"]:
    d = m[split][0, 0]; y = d["labels"].ravel().astype(np.int64); w = d["writers"].ravel().astype(np.int64); k = y >= 36
    X.append(d["images"][k]); Y.append(y[k]); W.append(w[k])
X = np.concatenate(X); Y = np.concatenate(Y); W = np.concatenate(W)
ok = np.array([t in known for t in W.tolist()]); print("lowercase characters", len(Y), "from known writers", int(ok.sum()), flush=True)
X, Y, W = X[ok], Y[ok], W[ok]; rng = np.random.default_rng(0)
keep = np.concatenate([rng.permutation(np.where(Y == c)[0])[:CAP] for c in range(36, 62)]); keep.sort()
X = X[keep].reshape(-1, 28, 28).transpose(0, 2, 1).copy(); Y = Y[keep]; W = W[keep]; ho = np.array([t in held for t in W.tolist()])
for n, a in [("lx", X), ("ly", Y), ("lw", W), ("lho", ho)]: np.save(DATA + "/words_%s.npy" % n, a)
print("kept", X.shape, "held-out share", ho.mean())
print({chr(61 + c): (int(((Y == c) & ~ho).sum()), int(((Y == c) & ho).sum())) for c in range(36, 62)})
png("work/words_lower_samples.png", grid(np.concatenate([X[(Y == c) & ~ho][:24] for c in range(36, 62)]) / 255., 24, 2))

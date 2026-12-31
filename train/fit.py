"""Fit the two-stroke pen path (6 + 2 control points, tpl.py) to real training images of held-in writers.

The fitter (place the template on the ink box, optimise an affine map, then the free points,
drawn on the program's own curve, path-length penalty, hard ties for spare points), extended to digits and lowercase:
any class of tpl.py, images from EMNIST digits/capitals (x.npy) or lowercase (words_lx.npy),
and dotted letters: the dot of i and j is cut out of the image (a separate blob above the main one), the stem is
fitted, and the dot's centre becomes the second stroke (both points equal). i and j without a separate dot are skipped.

    python fit.py CHARS NPER OUT.npz [SHARD NSHARDS]      e.g. python fit.py 0123456789 480 work/digits.npz
Output points are in canonical order (6 main, 2 second); pm.load puts them in pen order.
"""
import os, sys, numpy as np, torch, torch.nn.functional as F
from scipy.ndimage import distance_transform_edt, label
import tpl

E = lambda k, d: float(os.environ.get(k, d))
SPACE, WMAX, SOFT, LEN, DREG = E("SPACE", .3), E("WMAX", 3.5), E("SOFT", 1.5), E("LEN", .03), E("DREG", 1e-3)
STEPS = tuple(int(v) for v in os.environ.get("STEPS", "100,250").split(","))
K = 8; S1 = tpl.S1
G = torch.tensor(np.stack(np.meshgrid(np.arange(28.), np.arange(28.)), -1).reshape(-1, 2), dtype=torch.float32)
_M, _lo, _hi = tpl.curve_matrix(); full = np.delete(_M, np.arange(_lo, _hi), 0); n1 = _lo      # the program's curve
rows = list(range(0, n1 - 6, 10)) + [n1 - 1, n1, len(full) - 1]            # coarse polyline on it: every half piece + stroke ends
Sm = torch.tensor(full[rows], dtype=torch.float32)
segok = torch.ones(len(rows) - 1, dtype=torch.bool); segok[rows.index(n1) - 1] = False   # the polyline piece bridging the lift


def seg_d2(Q):
    a = Q[:, None, :-1][:, :, segok]; b = Q[:, None, 1:][:, :, segok] - a; g = G[None, :, None] - a
    u = ((g * b).sum(-1) / ((b * b).sum(-1) + 1e-6)).clamp(0, 1)
    return ((g - u[..., None] * b) ** 2).sum(-1)


def cut_dot(im):
    """-> image with only its biggest blob, centre (x, y) of the biggest blob lying wholly above it (or None)."""
    L, n = label(im > .3)
    if n < 2: return im, None
    area = np.bincount(L.ravel())[1:]; m = 1 + int(area.argmax()); top = np.where(L == m)[0].min(); best = None
    for k in range(1, n + 1):
        ys, xs = np.where(L == k)
        if k != m and ys.max() < top + 1 and len(ys) >= 2 and (best is None or len(ys) > best[0]):
            wt = im[ys, xs]; best = (len(ys), float((xs * wt).sum() / wt.sum()), float((ys * wt).sum() / wt.sum()))
    return im * (L == m), (None if best is None else best[1:])


def fit(img, lab, log=True):
    B = len(img); ink = torch.tensor(img).reshape(B, 784)
    dt = torch.tensor(np.stack([distance_transform_edt(i < .3) for i in img]), dtype=torch.float32)[:, None]
    P0 = np.zeros((B, K, 2), np.float32); src = torch.tensor(np.stack([tpl.SRC[int(l)] for l in lab])); bi = torch.arange(B)[:, None]
    for i in range(B):
        ys, xs = np.where(img[i] > .2); x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max(); t = tpl.T[int(lab[i])]
        P0[i] = np.stack([x0 + 1 + (x1 - x0 - 2) * t[:, 0], y0 + 1 + (y1 - y0 - 2) * t[:, 1]], 1)
    P0 = torch.tensor(P0); c = P0.mean(1, keepdim=True)
    act = (src[:, 1:] != src[:, :-1]).float(); act[:, S1 - 1] = 0            # pieces that count: not tied, not the lift
    n = act.sum(1)
    s0 = (P0[:, 1:] - P0[:, :-1]).norm(dim=-1); s0 = s0 / ((s0 * act).sum(1, keepdim=True) / n[:, None]) + .15
    A = torch.eye(2).repeat(B, 1, 1).requires_grad_(); b = torch.zeros(B, 1, 2, requires_grad=True)
    D = torch.zeros(B, K, 2, requires_grad=True); w = torch.full((B,), 1.8, requires_grad=True)

    def loss_fn(stage, frac):
        P = ((P0 - c) @ A.transpose(1, 2) + c + b + D)[bi, src]
        Q = torch.einsum("mk,bkc->bmc", Sm, P)
        dmin = seg_d2(Q).amin(2)
        l_ink = (ink * dmin).sum(1) / ink.sum(1)
        q = torch.cat([Q, ((Q[:, 1:] + Q[:, :-1]) / 2)[:, segok]], 1)
        off = F.grid_sample(dt, (q[:, None] / 13.5 - 1), align_corners=True, padding_mode="border")[:, 0, 0]
        l_off = (off ** 2 + ((q - q.clamp(0, 27)) ** 2).sum(-1)).mean(1)
        l_mse = ((((w[:, None] - (dmin + 1e-8).sqrt()) / SOFT).clamp(0, 1) - ink) ** 2).mean(1)
        seg = ((P[:, 1:] - P[:, :-1]) ** 2).sum(-1).add(1e-4).sqrt()
        rel = seg / ((seg * act).sum(1, keepdim=True) / n[:, None]) / s0; mr = (rel * act).sum(1) / n
        l_sp = (((rel - mr[:, None]) ** 2) * act).sum(1) / n / mr ** 2
        l_len = (seg * act).sum(1)
        tot = l_ink + l_off + (0 if stage == 0 else 30 * frac * l_mse + SPACE * l_sp + LEN * l_len) + DREG * (D ** 2).mean((1, 2))
        return tot, l_mse, P

    for stage, ns in enumerate(STEPS):
        opt = torch.optim.Adam([A, b] if stage == 0 else [A, b, D, w], .03 if stage == 0 else .05)
        for i in range(ns):
            if stage == 1:
                for gq in opt.param_groups: gq["lr"] = .05 * (1 - .9 * i / ns)
            tot, l_mse, P = loss_fn(stage, i / ns)
            opt.zero_grad(); tot.sum().backward(); opt.step()
            with torch.no_grad(): w.clamp_(.9, WMAX)
            if log and i % 100 == 0: print(stage, i, tot.mean().item(), l_mse.mean().item(), flush=True)
    with torch.no_grad(): tot, l_mse, P = loss_fn(1, 1.)
    return P.numpy(), w.detach().numpy(), l_mse.numpy()


def draw(P, w, dot=False, soft=SOFT):
    """One fit as a 28x28 image with the program's curve (preview only)."""
    q = full @ P; c = np.arange(28.); g = np.stack(np.meshgrid(c, c), -1).reshape(-1, 2)
    return ((w - np.sqrt(((g[:, None] - q[None]) ** 2).sum(-1)).min(1)) / soft).clip(0, 1).reshape(28, 28)


if __name__ == "__main__":
    from common import DATA, HERE, png, grid
    chars, nper, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; shard, nsh = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 4 else (0, 1)
    torch.set_num_threads(int(os.environ.get("THR", 2))); torch.manual_seed(0); rng = np.random.default_rng(0)
    x = np.load(DATA + "/x.npy", mmap_mode="r"); ho = np.load(DATA + "/ho.npy"); wr = np.load(DATA + "/w.npy"); fd = np.load(HERE + "/image_index.npz")
    lx = np.load(DATA + "/words_lx.npy", mmap_mode="r"); ly = np.load(DATA + "/words_ly.npy"); lw = np.load(DATA + "/words_lw.npy"); lho = np.load(DATA + "/words_lho.npy")
    img, lab, idx, wid, dots = [], [], [], [], []
    for ch in chars:                                                       # the same list whatever the shard, then every nsh-th of it
        c = tpl.ALL.index(ch)
        if c < 36: cand = fd["idx"][fd["lab"] == c]; assert not ho[cand].any(); get = lambda i: x[i] / 255.; w_ = wr
        else: cand = rng.permutation(np.where((ly == c) & ~lho)[0]); get = lambda i: lx[i] / 255.; w_ = lw
        k = 0
        for j, i in enumerate(cand):
            if k >= nper: break
            im = np.asarray(get(i), np.float32); d = (np.nan, np.nan)
            if ch in tpl.DOT:
                im, d = cut_dot(im)
                if d is None or (im > .2).sum() < 6: continue
            k += 1
            if (k - 1) % nsh == shard: img.append(im); lab.append(c); idx.append(i); wid.append(w_[i]); dots.append(d)
    img = np.array(img, np.float32); lab = np.array(lab); idx = np.array(idx); wid = np.array(wid); dots = np.array(dots, np.float32)
    print("images", len(img), "per class", {tpl.ALL[c]: int((lab == c).sum()) for c in np.unique(lab)}, flush=True)
    Ps, ws, ms = [], [], []; BS = int(E("BS", 300))
    for i in range(0, len(img), BS):
        P, w, mm = fit(img[i:i + BS], lab[i:i + BS], log=(i == 0)); Ps.append(P); ws.append(w); ms.append(mm); print("batch", i, "mse", mm.mean(), flush=True)
    P = np.concatenate(Ps); w = np.concatenate(ws); mm = np.concatenate(ms)
    dd = ~np.isnan(dots[:, 0]); P[dd, S1:] = dots[dd, None]                # the dot is the second stroke
    np.savez(out, P=P, w=w, mse=mm, idx=idx, lab=lab, wid=wid, dot=dd, K=K, soft=SOFT)
    both = []
    for c in np.unique(lab):
        k = np.where(lab == c)[0][:12]
        if len(k) == 12: both.append(np.concatenate([img[k], np.stack([draw(P[i], w[i]) for i in k])]))
    png(out.replace(".npz", ".png"), grid(np.concatenate(both), 24, 2))
    print("per-class mse", {tpl.ALL[c]: round(float(mm[lab == c].mean()), 4) for c in np.unique(lab)}, "mean", mm.mean(), "width mean", w.mean())

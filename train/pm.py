"""The page model's denoiser: state, data loading, quantised net, training, integer polish, sampler, glyph curve.

State (21 numbers): shear, spread, pen radius, pen-up number, order number, then 8 control points x0,y0,..,x7,y7 IN PEN
ORDER (x after removing shear and dividing by spread).
  order number  +1: the first stroke has 2 points (a stem or bar written first), the second 6;  -1: 6 then 2.
  pen-up number +1: the two-point stroke is drawn;  -1: there is none (its points are 0 in the training data).
Every training path is first centred on the box of its own drawn line and scaled to height 1: the page sets size and
place itself, so the net does not have to spend weights on them.

Diffusion in signal-amplitude form: z(a) = a X + sqrt(1 - a^2) sigma eps, the net learns dz/da.
Plain sampler: z ~ N(0, sigma^2), then N times z += net(z, i, label) * (K - G i)   (K - G i: a learned step size).
Writing sampler, used by the released model: coordinate j has its own clock a_j(i) = clip(i (1 + w) / N - w k_j / 7, 0, 1), k_j = number
of the pen point it belongs to (0 for the five leading numbers), so points become clean in pen order;
z_j += net_j * (K - G i) * (a_j(i + 1) - a_j(i)) * N.
The net is one hidden ReLU layer without biases; all weights are integers in [-4, 4] times one scale.
"""
import json, os, numpy as np
try: import torch, torch.nn as nn, torch.nn.functional as F
except ImportError:
    class nn: Module = object
import tpl
from tinyprog import fmt

NG = 5; K = 8; D = NG + 2 * K
SUB = WIN = 20


# ---------------------------------------------------------------- data
def bbox(P, two):
    """Canonical points [n, 8, 2] -> lower and upper corner of the drawn line (second stroke only where `two`)."""
    M, lo, hi = tpl.curve_matrix(); q = np.einsum("mk,nkc->nmc", M, P); a = q[:, :lo]; b = q[:, hi:]
    mn = np.where(two[:, None], np.minimum(a.min(1), b.min(1)), a.min(1)); mx = np.where(two[:, None], np.maximum(a.max(1), b.max(1)), a.max(1))
    return mn, mx


def load(fit, gain=2., low=.3, drop=.15, keep=.9, snap=.45, thr=3., worse="agqyM", drop2=.3, join=True, nojoin="", join_d=9., sticks="Il1i", lean=(-.6, .2), lim=(.75, 1.48)):
    """Fits (canonical point order, pixels) -> states Z [n, 21], class index 0..54, meta.
    Per class: drop the worst `drop` share of fits by image error (`drop2` for the classes in `worse`, whose training
    images hold several letterforms the template cannot follow), then keep the `keep` share closest to the class median."""
    z = np.load(fit); P, w, lab, mse, dot = z["P"].astype(np.float64), z["w"], z["lab"], z["mse"], z["dot"]; n = len(P)
    two = dot | (np.linalg.norm(P[:, 7] - P[:, 6], axis=1) > thr); e = P[:, 5:6]
    P[~two, 6:] = P[~two, 5:6]
    first = np.array([tpl.FIRST[int(c)] for c in lab], bool)
    for ch, order in tpl.REORDER.items():                                   # K, k: the fitted path, re-ordered so the stroke after the stem starts on the stem
        i = lab == tpl.ALL.index(ch); P[i, :6] = P[i][:, order]
    if join:                                                                # a stroke that follows a stem starts on it (K, k start at the arm's tip)
        j = first & two & ~np.isin(lab, [tpl.ALL.index(c) for c in nojoin]); s0, s1, p0 = P[j, 6], P[j, 7], P[j, 0]; d = s1 - s0
        P[j, 0] = s0 + d * np.clip(((p0 - s0) * d).sum(1) / (d * d).sum(1), 0, 1)[:, None]
    mn, mx = bbox(P, two); h = (mx - mn)[:, 1]; P = (P - ((mn + mx) / 2)[:, None]) / h[:, None, None]; sc = float(P.std())
    near = np.linalg.norm(P - P[:, 5:6], axis=2, keepdims=True) < snap * sc; near[dot, 6:] = False
    P = np.where(near, P[:, 5:6], P)                                        # the rule the renderer applies: spare points sit exactly on the main stroke's end
    x = P[:, :, 0] / sc; y = P[:, :, 1] / sc
    a = (x * y).sum(1) / (y * y).sum(1); u = x - a[:, None] * y
    b = np.sqrt((u * u).mean(1)).clip(low, 1.5); b0 = float(np.round(b.mean(), 2)); w0 = float(w.mean()); ws = float(w.std())
    pts = np.stack([u / b[:, None], y], -1); pts[~two, 6:] = 0
    pts[first] = pts[first][:, [6, 7, 0, 1, 2, 3, 4, 5]]
    Z = np.column_stack([a * gain, (b - b0) * gain, (w - w0) / ws, np.where(two, 1., -1.), np.where(first, 1., -1.), pts.reshape(n, 16)]).astype(np.float32)
    ok = np.zeros(n, bool); good = two | ~first                             # a stem-first letter whose stem did not fit is not used
    for c in tpl.CLS:
        i = np.where(lab == c)[0]; i = i[mse[i] <= np.quantile(mse[i], 1 - (drop2 if tpl.ALL[c] in worse else drop))]
        d = np.linalg.norm(Z[i, NG:] - np.median(Z[i, NG:], 0), axis=1); ok[i[d <= np.quantile(d, keep)]] = True
    ok &= good                                                              # sticks are nothing but their slant: keep those within `lean` (state units = 2 x slope)
    ok &= ~(np.isin(lab, [tpl.ALL.index(c) for c in sticks]) & ((Z[:, 0] < lean[0]) | (Z[:, 0] > lean[1])))
    meta = dict(join=join_d * bool(join), lim=list(lim), sc=sc, w0=w0, ws=ws, b0=b0, gain=gain, snap=snap, soft=float(z["soft"]), hpx=float(np.median(np.maximum(h, (mx - mn)[:, 0]))),
                sd=[float(v) for v in Z[ok, :3].std(0)])
    return Z[ok], np.searchsorted(tpl.CLS, lab[ok]).astype(np.int64), meta


# ---------------------------------------------------------------- schedules
def nscale(nq):
    """Start-noise scale per coordinate: 1 for the five leading numbers, nq for the pen points."""
    return np.r_[np.ones(NG), nq * np.ones(2 * K)].astype(np.float32)


def clocks(N, w):
    """Amplitude of every coordinate before each step and after the last: [N + 1, 21]. w = 0: ordinary diffusion."""
    k = np.r_[np.zeros(NG), np.repeat(np.arange(K), 2)]
    return np.clip(np.arange(N + 1)[:, None] * (1 + w) / N - w * k[None] / (K - 1), 0, 1)


# ---------------------------------------------------------------- net
class QLinear(nn.Module):
    """Linear layer (no bias) whose weights are rounded to integers in [-L, L] times one learned scale."""

    def __init__(s, i, o, L):
        super().__init__()
        s.w = nn.Parameter(torch.randn(i, o) / i ** .5); s.L = L
        s.s = nn.Parameter(torch.tensor(1.)); s.started = False; s.q = 0.

    def ints(s):
        return torch.round((s.w / s.s).clamp(-s.L, s.L))

    def forward(s, x):
        if s.q <= 0: return x @ s.w
        if not s.started: s.s.data.fill_(2 * float(s.w.detach().abs().mean()) / s.L ** .5); s.started = True
        v = (s.w / s.s).clamp(-s.L, s.L); wq = (v + (torch.round(v) - v).detach()) * s.s
        return x @ (wq if s.q >= 1 else s.w + s.q * (wq - s.w))


class Net(nn.Module):
    def __init__(s, C, H, L=4):
        super().__init__(); s.C, s.H, s.L = C, H, L
        s.l1 = QLinear(D + 1 + C, H, L); s.l2 = QLinear(H, D, L)
        s.at = nn.Parameter(torch.tensor(2.)); s.ac = nn.Parameter(torch.tensor(2.)); s.tg = nn.Parameter(torch.tensor(0.))

    def forward(s, z, t, y):
        """t: step / N in [0, 1)."""
        return s.l2(F.relu(s.l1(torch.cat([z, t[:, None] * s.at, F.one_hot(y, s.C).float() * s.ac], 1)))) * (1 + s.tg * t[:, None])

    def setq(s, q): s.l1.q = s.l2.q = q


def batch(Z, sigma, ns, N, w, bs, rng=None):
    """Noised states at the sampler's own steps and what the net should answer. Returns idx, step, input, target, weight."""
    A = torch.tensor(clocks(N, w), dtype=torch.float32); idx = torch.randint(len(Z), (bs,)); i = torch.randint(N, (bs,))
    a = A[i]; b = (1 - a * a).sqrt(); n = sigma * torch.randn(bs, D) * ns; x = Z[idx]
    # target velocity x - a n / b, loss weight b^2 -> residual b (o - x) + a n; only coordinates that move in this step count
    return idx, i, a * x + b * n, x, a, b, n, ((A[i + 1] - a) > 0).float()


def train(Z, Y, net, sigma, nq=.5, N=8, w=0., steps=22000, bs=768, lr=.005, seed=0, q=(.3, .75), log=False):
    torch.manual_seed(seed); Z = torch.tensor(Z); Y = torch.tensor(Y); ns = torch.tensor(nscale(nq))
    opt = torch.optim.Adam(net.parameters(), lr); sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.06)
    for it in range(steps):
        net.setq(min(1., max(0., (it / steps - q[0]) / (q[1] - q[0]))))
        idx, i, zin, x, a, b, n, mv = batch(Z, sigma, ns, N, w, bs); o = net(zin, i / N, Y[idx])
        loss = (((b * (o - x) + a * n) * mv) ** 2).sum() / mv.sum()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if log and it % 2000 == 0: print(it, round(loss.item(), 5), flush=True)
    return net


def checkpoint(net, meta, sigma, nq, N, w):
    """Integer weights and the scalars rounded exactly as the program prints them."""
    net.setq(1.); s1, s2 = float(net.l1.s.detach()), float(net.l2.s.detach())
    A = net.l1.ints().detach().numpy() * np.sign(s1); B = net.l2.ints().detach().numpy() * np.sign(s2); k = abs(s1 * s2); tg = float(net.tg.detach())
    return dict(A=A.astype(int), B=B.astype(int), T=float(fmt(float(net.at) / N)), C=float(fmt(float(net.ac))), K=float(fmt(k / N, 4)), G=float(fmt(-k * tg / N / N, 3)),
                sigma=sigma, nq=nq, N=N, w=w, meta=meta)


def save(path, ck): np.savez(path, **dict(ck, meta=json.dumps(ck["meta"])))


def read(path):
    ck = dict(np.load(path, allow_pickle=False)); ck["meta"] = json.loads(str(ck["meta"]))
    for k in ["T", "C", "K", "G", "sigma", "nq", "w"]: ck[k] = float(ck[k])
    ck["N"] = int(ck["N"]); return ck


def polish(ck, Z, Y, epochs=12, n=32768, seed=234, log=print):
    """Integer hill-climbing on a fixed Monte Carlo sample of the training loss,
    with the step gain and per-coordinate weights: change one first-layer integer by +-1 when that lowers the loss
    exactly, and re-solve each hidden unit's output row by rounded least squares."""
    A, B, N = ck["A"].astype(np.float32), ck["B"].astype(np.float32), ck["N"]; C = len(A) - D - 1; H = B.shape[0]; L = 4
    torch.manual_seed(seed); idx, i, zin, x, a, b, nz, mv = batch(torch.tensor(Z), ck["sigma"], torch.tensor(nscale(ck["nq"])), N, ck["w"], n)
    i = i.numpy(); idx = idx.numpy(); gain = (ck["K"] - ck["G"] * i)[:, None] * N           # net output -> velocity
    W = (b * mv).numpy() * gain; T = ((b * x - a * nz) * mv).numpy()                        # residual = W * (relu(U A) B) - T
    U = np.asfortranarray(np.column_stack([zin.numpy(), i * ck["T"], np.eye(C)[Y[idx]] * ck["C"]]).astype("f")); cnt = float(mv.sum())
    G = np.asfortranarray(U @ A); Hh = G.clip(0); R = (Hh @ B) * W - T; W2 = W * W; rng = np.random.default_rng(seed)
    first = float((R ** 2).sum() / cnt); log("initial", first)
    for ep in range(epochs):
        edits = 0
        for c in rng.permutation(H):
            v = B[c]; r = (R * W) @ v; norm = W2 @ (v * v)
            for j in rng.permutation(len(A)):
                best = 0
                for step in (-1, 1):
                    if abs(A[j, c] + step) > L: continue
                    delta = (G[:, c] + step * U[:, j]).clip(0) - Hh[:, c]
                    err = 2 * (delta @ r) + (delta * delta) @ norm
                    if err < best: best, sign, diff = err, step, delta
                if best < 0:
                    edits += 1; G[:, c] += sign * U[:, j]; Hh[:, c] += diff; A[j, c] += sign; r += norm * diff; R += (diff[:, None] * v) * W
            col = Hh[:, c:c + 1] * W
            shift = np.clip(np.round(-(col * R).sum(0) / ((col * col).sum(0) + 1e-12)), -L - B[c], L - B[c])
            B[c] += shift; R += col * shift; edits += np.count_nonzero(shift)
        log(ep, edits, float((R ** 2).sum() / cnt))
        if not edits: break
    out = dict(ck); out["A"] = A.astype(int); out["B"] = B.astype(int)
    return out, first, float((R ** 2).sum() / cnt)


# ---------------------------------------------------------------- sampler and glyph (NumPy, mirrors the programs)
def start(ck, seeds, temp=1.):
    sd = np.array([float(fmt(ck["sigma"] * temp)), float(fmt(ck["sigma"] * temp * ck["nq"]))])[np.r_[np.zeros(NG, int), np.ones(2 * K, int)]]
    return np.stack([np.random.default_rng(int(s)).normal(0, sd) for s in seeds])


def denoise(ck, lab, x, trace=False, pre=None):
    """lab [n] class indices, x [n, 21] start noise -> final states (or the list of states after every step)."""
    A, B, N = ck["A"].astype(np.float64), ck["B"].astype(np.float64), ck["N"]; cl = clocks(N, ck["w"]); x = np.array(x, float); out = [x.copy()]
    for i in range(N):
        h = x @ A[:D] + A[D] * (i * ck["T"]) + A[D + 1:][lab] * ck["C"]
        if pre is not None: pre.append(h)
        x = x + np.maximum(h, 0) @ B * ((ck["K"] - ck["G"] * i) * (cl[i + 1] - cl[i]) * N); out.append(x.copy())
    return out if trace else x


def clipped(x, meta):
    """Width and pen weight kept inside meta['lim'] (the sampler's Gaussian tails overshoot the range the training data was clipped to)."""
    if not meta.get("lim"): return x
    x = np.array(x, float); x[..., 1:3] = x[..., 1:3].clip(-meta["lim"][0], meta["lim"][1]); return x


def ctrl(x, meta):
    """States [n, 21] -> complex control points [n, 8] in state units (shear and spread applied, snapped), points in the first stroke [n]."""
    g = meta["gain"]; x = clipped(x, meta); q = x[:, NG::2] * (x[:, 1:2] / g + meta["b0"]) + x[:, NG + 1::2] * (x[:, :1] / g + 1j)
    s = np.where(x[:, 4] < 0, 6, 2); e = q[np.arange(len(q)), 8 - s // 2][:, None]
    q = np.where(np.abs(q - e) < meta["snap"], e, q); a = q[:, 1] - q[:, 0]
    v = q[:, 0] + a * np.clip(((q[:, 2] - q[:, 0]) / a).real, 0, 1)        # the join rule: a stroke that starts near a stem written first starts on it
    q[:, 2] = np.where((s < 3) & (np.abs(q[:, 2] - v) < meta.get("join", 0)), v, q[:, 2])
    return q, s


def glyph(x, meta, sub=SUB):
    """One state -> (first stroke samples, second stroke samples or empty), complex, state units x sub."""
    q, s = ctrl(x[None], meta); q = q[0]; s = int(s[0]); win = sub
    p = np.convolve(np.interp(np.arange(-sub, 9 * sub + 1 + sub) / sub, np.arange(10), q[np.r_[:s, s - 1, s, s:8]]), np.ones(win))[win - 1:1 - win]
    lo = sub * s + 2; hi = sub * s + 2 * sub
    return p[:lo], (p[hi:] if x[3] > 0 or s < 3 else p[:0])


def draw28(x, meta, r0=None):
    """States -> 28x28 images as the letter program draws them (largest side of the line = meta['hpx'] pixels, centred)."""
    c = np.arange(28) - 13.5; Gd = (c[None, :] + 1j * c[:, None]).reshape(-1); out = []; r0 = meta["w0"] if r0 is None else r0
    for xi in x:
        a, b = glyph(xi, meta); p = np.r_[a, b]; u, v = p.real, p.imag
        p = (p - (u.min() + u.max()) / 2 - 1j * (v.min() + v.max()) / 2) * (meta["hpx"] / max(np.ptp(u), np.ptp(v)))
        out.append(((r0 + meta["ws"] * clipped(xi, meta)[2] - np.abs(Gd[:, None] - p[None]).min(1)) / meta["soft"]).clip(0, 1).reshape(28, 28))
    return np.array(out)


# ---------------------------------------------------------------- program text
BAD = ("__", "exec", "eval", "open(", "import")


def times(v, sig=3):
    """Shortest program text that multiplies by v."""
    if abs(v - 1) < 1e-12: return ""
    for n in range(2, 10):
        if abs(v * n - 1) < 1e-9: return f"/{n}"
    a = fmt(v, sig); e = f"{float(a):e}"; m, x = e.split("e"); m = m.rstrip("0").rstrip(".").replace(".", ""); b = f"{m}e{int(x) - len(m) + 1}"
    return "*" + (b if len(b) < len(a) and float(b) == float(a) else a)


def blob(W):
    """Integer matrix in [-4, 4] -> text, two weights per character (weight j of a character = j-th half of the list)."""
    w = np.r_[W.ravel().astype(int), np.zeros(-W.size % 2, int)]; v = (w + 4).reshape(2, len(w) // 2).T @ np.array([1, 9])
    s = bytes((45 + (v - 45) % 81).tolist()).decode(); assert "'" not in s
    return s


def weights_src(ck):
    """-> text of the weight literal with its decoding, and the rolled matrix it decodes to (rows: state, time, labels, outputs)."""
    W = np.vstack([ck["A"], ck["B"].T]); H = W.shape[1]
    for shift in range(H):                                                  # any order of hidden units is the same net: pick one whose text is harmless
        s = blob(np.roll(W, shift, 1))
        if not any(t in s for t in BAD) and not s.endswith("\\"): return f"resize(frombuffer(rb'{s}','b')//[[1],[9]]%9-4,({len(W)},{H}))"
    raise ValueError("no clean packing")


def step_src(ck, lab="d"):
    """The denoising loop as program text (x: state, w: weights)."""
    C = len(ck["A"]) - D - 1; N = ck["N"]; g = f"({fmt(ck['K'], 4)}{'-' if ck['G'] > 0 else '+'}{fmt(abs(ck['G']))}*i)" if ck["G"] else fmt(ck["K"], 4)
    cl = ""
    if ck["w"]:                                                             # the writing schedule: every coordinate's own clock
        w = ck["w"]; assert float(w).is_integer()
        cl = f"*ptp(clip(c_[i:i+2]*{int(1 + w)}/{N}-maximum(r_[:{D}]-{NG},0)//2*{int(w)}/{K - 1},0,1),0)*{N}"
    return f"for i in range({N}):x+=w[{D + 1 + C}:]@(r_[x,i{times(ck['T'])}]@w[:{D + 1}]+w[{lab}+{D + 1}]{times(ck['C'])}).clip(0)*{g}{cl}"


def glyph_src(m, sub=SUB):
    """Program text: state x -> p, the samples of the drawn line (complex, state units x sub), lifted piece removed."""
    lim = f"x[1:3]=x[1:3].clip(-{fmt(m['lim'][0])},{fmt(m['lim'][1])});" if m.get("lim") else ""
    return (lim + f"q=x[{NG}::2]*(x[1]{times(1 / m['gain'])}+{fmt(m['b0'])})+x[{NG + 1}::2]*(x[0]{times(1 / m['gain'])}+1j);s=2+4*(x[4]<0);q[abs(q-q[8-s//2])<{fmt(m['snap'])}]=q[8-s//2]"
            + (f";a=q[1]-q[0];v=q[0]+a*clip(((q[2]-q[0])/a).real,0,1);q[2]=[q[2],v][int((s<3)&(abs(q[2]-v)<{fmt(m['join'])}))]" if m.get("join") else "") + "\n"
            
            f"p=convolve(interp(r_[{-sub}:{10 * sub + 1}]/{sub},r_[:10],q[r_[:s,s-1,s,s:8]]),ones({sub}))[{sub - 1}:{1 - sub}];p=p[r_[:{sub}*s+2,{sub}*s+{2 * sub}:{sub}*s+{2 * sub}+({8 * sub + 2}-{sub}*s)*((x[3]>0)|(s<3))]]")


def export_letter(ck, temp=1., r0=None):
    """Letter program for scoring and grids: f(d, s) -> 28x28, d = class 0..54 (0-9, A-Z, abdefghijklmnpqrtuy)."""
    m = ck["meta"]; t = ck["sigma"] * temp; r0 = m["w0"] if r0 is None else r0; g = glyph_src(m).split("\n")
    return f"""from numpy import*
w={weights_src(ck)}
def f(d,s):
 x=random.default_rng(s).normal(0,r_[{NG}*[{fmt(t)}],{2 * K}*[{fmt(t * ck['nq'])}]])
 {step_src(ck)}
 {g[0]}
 {g[1]};u,v=p.real,p.imag;p=(p-(u.min()+u.max())/2-(v.min()+v.max())*.5j)*{fmt(m['hpx'] / m['soft'])}/maximum(ptp(u),ptp(v));c=c_[:28]/{fmt(m['soft'])}-{fmt(13.5 / m['soft'])}
 return({fmt(r0 / m['soft'])}+x[2]{times(m['ws'] / m['soft'])}-abs(c+1j*c[:,None]-p).min(2)).clip(0,1)"""

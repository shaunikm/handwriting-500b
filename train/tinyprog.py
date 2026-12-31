"""Shared pieces for writing the standalone programs: number formatting, weight packing, the golfed renderer."""
import numpy as np


def fmt(v, sig=3):
    s = f"{v:.{sig}g}"
    if "e" in s: s = f"{v:.7f}".rstrip("0")
    if s.startswith("0."): s = s[1:]
    if s.startswith("-0."): s = "-" + s[2:]
    return s


def lit(vals):
    """Bytes literal for small non-negative ints (< 87): characters 40..126, raw string, no quotes inside."""
    v = np.asarray(vals, int).ravel(); assert v.min() >= 0 and v.max() <= 86
    s = bytes((v + 40).tolist()).decode()
    assert "'" not in s and '"' not in s
    return "rb'" + s + ("(" if s.endswith("\\") else "") + "'"


def pack_base(ints, L, per):
    """ints in [-L, L] -> one value per character from `per` of them (base 2L+1)."""
    b = 2 * L + 1; t = np.asarray(ints, int).ravel() + L
    return np.pad(t, (0, -len(t) % per)).reshape(-1, per) @ b ** np.arange(per)


def render_src(meta, x="x"):
    """Two lines of program text that draw state x = [width, x0, y0, x1, y1, ...] (normalised units)."""
    K = meta["K"]; assert meta["nch"] == 1
    return (f" p=interp(r_[.25:{K - 1}:.5],r_[:{K}],{x}[1:].view('D'))*{fmt(meta['sc'])};q=diff(p);c=r_[:28][:,None]-13.5;z=(c+1j*c[:,None]-p[:-1])/q\n"
            f" return({fmt(meta['w0'])}+{fmt(meta['ws'])}*{x}[0]-abs((z-z.real.clip(0,1))*q).min(2)).clip(0,1)\n")


def to_prog_layout(X, K):
    """[xs, ys, w] (training layout) -> [w, x0, y0, x1, y1, ...] (program layout). Works on the last axis."""
    return np.concatenate([X[..., 2 * K:], np.stack([X[..., :K], X[..., K:2 * K]], -1).reshape(*X.shape[:-1], 2 * K)], -1)


def perm(K):
    """index array p with prog = train[p]."""
    return np.r_[2 * K, np.stack([np.arange(K), K + np.arange(K)], 1).ravel()]

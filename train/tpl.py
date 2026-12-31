"""Pen-path templates for the page model: 10 digits, 26 capitals and the 19 lowercase letters that have a handwritten
shape of their own (c o s v w x z are drawn with the capital's class).

A letter is at most two strokes. The MAIN stroke has up to 6 control points of a clamped quadratic B-spline: it starts
and stops exactly on its first and last point, a single interior point is a round turn, a repeated point is a sharp
corner, and between two repeated points the line is exactly straight. The SECOND stroke is a straight line (2 points)
or a dot (both points equal). Spare main points and an absent second stroke are tied to the main stroke's last point.

Each entry: (main points, second stroke or None or "dot", second_first). second_first says which stroke a person writes
first; the model's state stores the strokes in that order (pen order). All of this is hand-set and is only used to
start the fit of real training images; none of it is in the exported program. It is also the only source of the pen
ORDER: EMNIST has no recorded pen motion. Unit box, x right, y down.

Capitals other than I and M were fitted earlier with the same method;
for B D K P R T Y only the order in which the two strokes are stored changes.

    python tpl.py out.png      preview of every template drawn with the program's curve
"""
import numpy as np

S1, S2 = 6, 2
STEM = [(.1, 0), (.1, 1)]
D = {
    # digits
    "0": ([(.5, 0), (0, 0), (0, 1), (1, 1), (1, 0), (.5, 0)], None, 0),
    "1": ([(.2, .3), (.55, 0), (.55, 0), (.55, 1)], None, 0),
    "2": ([(.1, .25), (.5, -.15), (1.05, .3), (.05, 1), (.05, 1), (.95, 1)], None, 0),
    "3": ([(.1, .05), (.95, -.05), (.35, .5), (1.05, .6), (.9, 1.05), (.1, .95)], None, 0),
    "4": ([(.3, 0), (.08, .62), (.08, .62), (.98, .62)], [(.72, 0), (.72, 1)], 0),
    "5": ([(.2, 0), (.15, .42), (.15, .42), (1.05, .4), (1.0, 1.1), (.1, .95)], [(.2, 0), (.9, 0)], 0),
    "6": ([(.8, .02), (.05, .3), (.1, 1.1), (.95, 1.05), (.9, .45), (.2, .6)], None, 0),
    "7": ([(.05, 0), (.95, 0), (.95, 0), (.4, 1)], None, 0),
    "8": ([(.5, .45), (1.05, -.1), (-.05, -.1), (1.1, 1.1), (-.1, 1.1), (.5, .5)], None, 0),
    "9": ([(.85, .2), (.45, -.08), (.02, .25), (.45, .6), (.85, .4)], [(.85, .05), (.8, 1)], 0),
    # capitals
    "A": ([(.05, 1), (.5, 0), (.5, 0), (.95, 1)], [(.2, .6), (.8, .6)], 0),
    "B": ([(.1, 0), (.95, .05), (.3, .5), (1.0, .6), (.95, 1.0), (.1, 1)], STEM, 1),
    "C": ([(.9, .15), (.5, -.05), (.05, .2), (.05, .8), (.5, 1.05), (.9, .85)], None, 0),
    "D": ([(.1, 0), (.7, 0), (1.05, .3), (1.05, .7), (.7, 1), (.1, 1)], STEM, 1),
    "E": ([(.9, 0), (.1, 0), (.1, 0), (.1, 1), (.1, 1), (.9, 1)], [(.1, .5), (.75, .5)], 0),
    "F": ([(.9, 0), (.1, 0), (.1, 0), (.1, 1)], [(.1, .5), (.7, .5)], 0),
    "G": ([(.85, .15), (.4, -.1), (0, .5), (.4, 1.1), (.95, .95), (.9, .55)], [(.5, .55), (.95, .55)], 0),
    "H": ([(.1, 0), (.1, 1), (.1, 1), (.1, .5), (.1, .5), (.9, .5)], [(.9, 0), (.9, 1)], 0),
    "I": ([(.5, 0), (.5, 1)], None, 0),                                              # a plain stick (a serifed I gave ticks)
    "J": ([(.65, 0), (.65, .6), (.6, 1.0), (.25, 1.05), (.05, .75)], [(.25, 0), (.95, 0)], 0),
    "K": ([(.85, 0), (.15, .55), (.15, .55), (.9, 1)], STEM, 1),
    "L": ([(.1, 0), (.1, 1), (.1, 1), (.9, 1)], None, 0),
    "M": ([(.05, 0), (.5, .75), (.5, .75), (.95, 0), (.95, 0), (.95, 1)], [(.05, 1), (.05, 0)], 1),   # left stem up, then down-up-down in one stroke with sharp corners
    "N": ([(.1, 1), (.1, 0), (.1, 0), (.9, 1), (.9, 1), (.9, 0)], None, 0),
    "O": ([(.5, 0), (0, 0), (0, 1), (1, 1), (1, 0), (.5, 0)], None, 0),
    "P": ([(.1, 0), (.75, 0), (1, .26), (.75, .52), (.1, .52)], STEM, 1),
    "Q": ([(.5, 0), (0, 0), (0, 1), (1, 1), (1, 0), (.5, 0)], [(.55, .65), (1, 1)], 0),
    "R": ([(.1, 0), (1.0, 0), (1.0, .5), (.1, .5), (.1, .5), (.9, 1)], STEM, 1),
    "S": ([(.9, .1), (.1, 0), (.1, .5), (.9, .5), (.9, 1), (.1, .9)], None, 0),
    "T": ([(.5, 0), (.5, .5), (.5, 1)], [(0, 0), (1, 0)], 1),
    "U": ([(.1, 0), (.1, 1.1), (.9, 1.1), (.9, 0), (.9, 0), (.9, .95)], None, 0),
    "V": ([(.05, 0), (.5, 1), (.5, 1), (.95, 0)], None, 0),
    "W": ([(0, 0), (.25, 1.45), (.5, .3), (.5, .3), (.75, 1.45), (1, 0)], None, 0),
    "X": ([(.05, 0), (.5, .5), (.95, 1)], [(.95, 0), (.05, 1)], 0),
    "Y": ([(.95, 0), (.5, .5), (.45, 1)], [(.05, 0), (.5, .5)], 0),
    "Z": ([(.05, 0), (.95, 0), (.95, 0), (.05, 1), (.05, 1), (.95, 1)], None, 0),
    # lowercase
    "a": ([(.84, .8), (0, 1.12), (0, -.12), (.9, -.1), (.85, 1.02), (1.0, .95)], None, 0),   # one stroke: round the bowl clockwise from where it joins the stem, then down the stem
    "b": ([(.12, .6), (.55, .3), (1.0, .65), (.55, 1.08), (.12, .9)], [(.12, 0), (.12, 1)], 1),
    "d": ([(.82, .55), (.45, .3), (0, .67), (.45, 1.08), (.82, .85)], [(.86, 0), (.86, 1)], 0),
    "e": ([(.12, .55), (.95, .52), (.8, -.08), (-.02, .25), (.25, 1.12), (.92, .82)], None, 0),
    "f": ([(.95, .12), (.55, -.1), (.42, .3), (.42, 1)], [(.05, .42), (.85, .42)], 0),
    "g": ([(.85, .5), (.1, .7), (.1, -.15), (.9, -.1), (.85, 1.1), (.1, .9)], None, 0),       # the same, with a hook
    "h": ([(.12, .6), (.5, .25), (.92, .45), (.9, 1)], [(.12, 0), (.12, 1)], 1),
    "i": ([(.5, .32), (.5, 1)], "dot", 0),
    "j": ([(.6, .3), (.62, .88), (.38, 1.08), (.05, .95)], "dot", 0),
    "k": ([(.85, .33), (.2, .66), (.2, .66), (.9, 1)], [(.15, 0), (.15, 1)], 1),
    "l": ([(.5, 0), (.5, 1)], None, 0),
    "m": ([(.06, .35), (.3, -.25), (.5, 1.3), (.75, -.25), (.95, .35), (.95, 1)], [(.06, .05), (.06, 1)], 1),
    "n": ([(.12, .45), (.5, -.1), (.95, .25), (.9, 1)], [(.12, .05), (.12, 1)], 1),
    "p": ([(.12, .12), (.6, -.1), (1.02, .3), (.6, .68), (.12, .52)], [(.12, 0), (.12, 1)], 1),
    "q": ([(.82, .2), (.42, -.08), (0, .3), (.42, .66), (.82, .45)], [(.84, .02), (.84, 1)], 0),
    "r": ([(.2, .5), (.5, 0), (.95, .2)], [(.2, .05), (.2, 1)], 1),
    "t": ([(.42, 0), (.42, .8), (.55, 1.05), (.9, .9)], [(.05, .35), (.9, .35)], 0),
    "u": ([(.1, 0), (.1, 1.1), (.88, 1.1), (.9, 0), (.9, 0), (.92, 1)], None, 0),
    "y": ([(.95, 0), (.5, .6), (.3, 1)], [(.05, 0), (.48, .55)], 0),
}
OLD = {   # stem first, then the arch as a second stroke (the default; the fits and nets use these)
    # stem first, then the arch as a second stroke: the arch came out a pixel or two off its stem and n read as "in"
    "h": ([(.12, .6), (.5, .25), (.92, .45), (.9, 1)], [(.12, 0), (.12, 1)], 1),
    "m": ([(.06, .35), (.3, -.25), (.5, 1.3), (.75, -.25), (.95, .35), (.95, 1)], [(.06, .05), (.06, 1)], 1),
    "n": ([(.12, .45), (.5, -.1), (.95, .25), (.9, 1)], [(.12, .05), (.12, 1)], 1),
    "r": ([(.2, .5), (.5, 0), (.95, .2)], [(.2, .05), (.2, 1)], 1),
}
NEW = {   # one stroke: down the stem, back up it (a single point below the line makes the turn), over the arch
    "h": ([(.12, 0), (.12, 1.3), (.2, .15), (.95, .4), (.9, 1)], None, 0),
    "m": ([(.05, .05), (.05, 1.3), (.3, -.3), (.5, 1.3), (.75, -.3), (.95, 1)], None, 0),
    "n": ([(.1, .05), (.1, 1.3), (.2, -.3), (.95, .15), (.9, 1)], None, 0),
    "r": ([(.2, .05), (.2, 1.3), (.3, -.25), (.95, .2)], None, 0),
}
import os
for _c in NEW:
    D[_c] = NEW[_c] if _c in os.environ.get("TPLNEW", "") else OLD[_c]
# K and k were fitted as: arm tip, junction, junction, leg tip. The loader re-orders the same fitted points to
# junction, arm tip, arm tip, junction, junction, leg tip: stem first, then out along the arm and back, then the leg,
# so the stroke after the stem starts on the stem like every other letter with a stem (same ink, another pen order).
REORDER = {"K": [1, 0, 0, 2, 2, 3], "k": [1, 0, 0, 2, 2, 3]}
ALL = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"   # EMNIST ByClass label ids
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghijklmnpqrtuy"         # the model's 55 classes, in class order
CLS = [ALL.index(c) for c in CHARS]
DOT = "ij"
FIRST = {ALL.index(c): D[c][2] for c in CHARS}                             # 1 = the two-point stroke is written first


def curve_matrix(s=S1, sub=20, win=20):
    """Linear map from 8 control points IN PEN ORDER (first stroke has s points) to the 202 samples of the drawn path,
    exactly as the program computes them, and the slice of samples that bridge the pen lift (to be dropped).
    The knot list repeats the two points at the lift, so both strokes are drawn right up to them."""
    K = S1 + S2; kn = list(range(s)) + [s - 1, s] + list(range(s, K)); n = len(kn); pad = sub
    u = (np.arange(-pad, sub * (n - 1) + 1 + pad) / sub).clip(0, n - 1); E = np.eye(K)[kn]
    I = np.stack([np.interp(u, np.arange(n), E[:, k]) for k in range(K)], 1)
    M = np.stack([I[i:i + win].mean(0) for i in range(len(I) - win + 1)])
    return M, pad + sub * s + 2 - win, pad + sub * (s + 1)


def canon(ch):
    """Template as 8 points in canonical order (6 main, 2 second), drawn curve scaled to the unit box; and SRC, the
    index of the free point each point copies (ties). For a dot the second stroke is absent here (set after the fit)."""
    a, b, first = D[ch]; n = len(a); two = isinstance(b, list)
    P = np.array(a + [a[-1]] * (S1 - n) + (b if two else [a[-1]] * S2), float)
    src = list(range(n)) + [n - 1] * (S1 - n) + ([S1, S1 + 1] if two else [n - 1, n - 1])
    M, lo, hi = curve_matrix(); q = M @ P; q = np.delete(q, np.arange(lo, hi if two else len(q)), 0)
    mn, mx = q.min(0), q.max(0); ext = np.where(mx - mn > .05, mx - mn, 1)
    P = (P - mn) / ext if ch not in "Il1i" else P                        # sticks keep their own box
    return P, np.array(src)


T = {ALL.index(c): canon(c)[0] for c in CHARS}; SRC = {ALL.index(c): canon(c)[1] for c in CHARS}

if __name__ == "__main__":
    import sys
    from common import png, grid
    M, lo, hi = curve_matrix(); c = np.arange(28.); G = np.stack(np.meshgrid(c, c), -1).reshape(-1, 2); ims = []
    for ch in CHARS:
        P = T[ALL.index(ch)] * [14, 20] + [7, 4]; q = M @ P; two = isinstance(D[ch][1], list)
        q = np.delete(q, np.arange(lo, hi if two else len(q)), 0)
        if D[ch][1] == "dot": q = np.r_[q, [[P[0, 0], 4.]]]; q[:-1, 1] = 9 + (q[:-1, 1] - 4) * .75
        d = np.sqrt(((G[:, None] - q[None]) ** 2).sum(-1)).min(1); ims.append((1.5 - d).clip(0, 1).reshape(28, 28))
    png(sys.argv[1], grid(np.array(ims), 13, 5))

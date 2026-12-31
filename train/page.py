"""The demo: write(text, seed) -> a page in one hand. Readable reference, program text, checks, pen-point trace.

One seed is one writer : six numbers e (slant, width, pen, line
slope, looseness, size) plus one start noise per character code drawn from (seed, character). Every letter starts from
    sqrt(1 - f) own noise + sqrt(f) the writer's noise for that character,
and its first three coordinates (shear, spread, pen radius) from sqrt(1 - rho) of that + sqrt(rho) sigma e.
A single letter still starts from the distribution the net was trained on; only the dependence between the letters of
a page changes. The denoiser, its steps and the two-stroke renderer are those of the letter program (pm.py).

Hand-set, not learned (EMNIST has isolated, size-normalised characters and says nothing about them): spacing,
baseline, letter heights by kind, line breaks, the limits on width and pen weight, and the marks . , ' - ! which are
short pen dabs placed by this code.
"""
import numpy as np
import pm, tpl
from tinyprog import fmt

LC = "abcdefghijklmnopqrstuvwxyz"
ALIAS = "cosvwxz"                                                  # drawn with their capital's class at x-height
KIND = "01010121431100022004000020"                                # a..z: 0 x-height, 1 ascender, 2 descender, 3 j, 4 t and i
GEO = [(.68, 0.), (1., 0.), (.98, .3), (1.28, .3), (.85, 0.)]      # per kind: height / cap height, drop below the baseline / cap height
MARKS = {".": (0j, 0j), ",": (1 - 1j, 4j), "'": (1 - 20j, -16j), "-": (-8j, 6 - 8j), "!": (-20j, -6j)}   # pen dabs: a line from, to (y down, 0 = baseline); ! also gets a dot at 0
PAGE = dict(cap=20., gap=1.8, space=10., size_j=.2, base_j=2., gap_j=6., slope=.006, gap_s=.45, size_w=.06, base=50, pitch=34, width=440, over=60, pad=100, est=16,
            margin=3., win=50, pen=.7, rho=(.85, .18, .9), tsh=.6, up=0., form=.35, temp=1.)


def consts(ck, P):
    m = ck["meta"]; rho = np.asarray(P["rho"], float); t = ck["sigma"] * P["temp"]
    tt = np.array([P.get("tsh", 1.), 1., 1.])                              # tsh: temperature of the slant's start noise on the page
    return dict(ca=[float(fmt(v, 2)) for v in np.sqrt(1 - rho) * tt], cb=[float(fmt(v, 2)) for v in np.sqrt(rho) * t * tt],
                fa=float(fmt(np.sqrt(1 - P["form"]), 2)), fb=float(fmt(np.sqrt(P["form"]), 2)), sd=[float(fmt(t)), float(fmt(t * ck["nq"]))],
                r0=float(fmt(m["w0"] * P["pen"])), rs=float(fmt(m["ws"] * P["pen"])), b0=float(fmt(m["b0"])), gi=1 / m["gain"], snap=float(fmt(m["snap"])),
                join=float(fmt(P.get("join", m.get("join", 0)))), hs=[float(fmt(P["cap"] * h)) for h, _ in GEO], drop=round(GEO[2][1] * P["cap"]), lim=[float(fmt(v)) for v in P.get("lim", m.get("lim", (1.2, 1.6)))])


def strokes(q, x):
    """Control points q (complex, pen order, snapped) -> samples of the drawn line with the lifted piece removed."""
    n = 2 + 4 * (x[4] < 0); S = pm.SUB
    p = np.convolve(np.interp(np.arange(-S, 10 * S + 1) / S, np.arange(10), q[np.r_[:n, n - 1, n, n:8]]), np.ones(S))[S - 1:1 - S]
    return p[np.r_[:S * n + 2, S * n + 2 * S:S * n + 2 * S + (8 * S + 2 - S * n) * ((x[3] > 0) | (n < 3))]]


def points(x, k):
    """State -> 8 complex control points in state units (shear and spread applied, spare points snapped onto the main stroke's end)."""
    q = x[5::2] * (x[1] * k["gi"] + k["b0"]) + x[6::2] * (x[0] * k["gi"] + 1j); n = 2 + 4 * (x[4] < 0)
    q[np.abs(q - q[8 - n // 2]) < k["snap"]] = q[8 - n // 2]
    if k["join"]:                                               # a stroke that starts within the snap distance of a stem written first starts on it
        a = q[1] - q[0] + 1e-9; v = q[0] + a * np.clip(((q[2] - q[0]) / a).real, 0, 1); 
        if (n < 3) & (abs(q[2] - v) < k["join"]): q[2] = v
    return q


def page_paths(ck, text, seed, P=PAGE, trace=False):
    """-> list of (path in page coordinates, pen radius), page height in EMNIST pixels.
    trace: also, per glyph, a dict with the state after every step and the map from state units to the page."""
    k = consts(ck, P); N = ck["N"]; sd = np.r_[5 * [k["sd"][0]], 16 * [k["sd"][1]]]; noise = lambda g: g.normal(0, sd)
    g = np.random.default_rng(seed); e = g.normal(size=6); e[0] += P.get("up", 0); X = 9.; Y = 0; r = k["r0"]; out = []; tr = []
    tb = text.encode()
    for at, code in enumerate(tb):
        ch = chr(code); d = tpl.CHARS.find(ch.upper() if ch in ALIAS else ch) if code < 128 else -1; mark = ch in MARKS
        if d < 0 and not mark:
            X += P["space"]
            if code == 10 or X + P["est"] * len((tb[at + 1:].split() + [b""])[0]) > P["width"]: X = 9 + P["margin"] * abs(g.normal()); Y += P["pitch"]   # new line if the next word would not fit (est pixels per character)
            continue
        if X > P["width"] + P["over"]: X = 9.; Y += P["pitch"]
        if mark:
            p = np.linspace(*MARKS[ch], 33); p = np.r_[p, 0] if ch == "!" else p; low = p.imag.max(); j = np.zeros(6)
        else:
            j = noise(g); x = j * k["fa"] + noise(np.random.default_rng([seed, code])) * k["fb"]; x[:3] = x[:3] * k["ca"] + e[:3] * k["cb"]
            kind = int(KIND[code - 97]) if code > 96 else 1
            xs = pm.denoise(ck, np.array([d]), x[None], trace=True); xs = [t[0] for t in xs]; x = xs[-1]
            x[1:3] = x[1:3].clip(-k["lim"][0], k["lim"][1])
            p = strokes(points(x, k), x)
            s = k["hs"][kind] / np.ptp(p.imag) * (1 + P["size_j"] * j[3]) * (1 + P["size_w"] * e[5]); p = p * s
            low = k["drop"] * (kind // 2 == 1); r = k["r0"] + k["rs"] * x[2]
        sh = X - p.real.min() + 1j * (P["base"] + low + Y + P["slope"] * e[3] * X + P["base_j"] * j[4] - p.imag.max()); p = p + sh
        if trace: tr.append(dict(ch=ch, mark=True, path=p, r=r) if mark else dict(ch=ch, mark=False, cls=d, states=xs, scale=s * pm.SUB, shift=sh, r=r, path=p))
        out.append((p, r)); X = p.real.max() + 2 * r + P["gap"] + P["gap_s"] * e[4] + P["gap_j"] * j[5]
    return (out, Y + P["base"] + 12, tr) if trace else (out, Y + P["base"] + 12)


def render(paths, height, P=PAGE, z=3, soft=1.5):
    """Each glyph is inked into a window of `win` EMNIST pixels that starts 9 before its left and top edge."""
    I = np.zeros((int(height) * z, (P["width"] + P["pad"]) * z)); w = P["win"] * z
    for p, r in paths:
        a = int(p.real.min() - 9) * z; b = int(p.imag.min() - 9) * z; q = I[b:b + w, a:a + w]
        np.maximum(q, (r * z - np.abs(np.c_[b:b + len(q)] * 1j + np.r_[a:a + len(q[0])] - z * p[:, None, None]).min(0)) / soft, q)
    return I.clip(0, 1)


def page(ck, text, seed, P=PAGE, z=3):
    paths, h = page_paths(ck, text, seed, P); return render(paths, h, P, z, ck["meta"]["soft"])


def cx(v):
    v = complex(v); re = fmt(v.real) if v.real else ""; im = fmt(v.imag) + "j" if v.imag else ""
    return (re + ("+" if re and im and v.imag > 0 else "") + im) or "0j"


def export(ck, P=PAGE, z=3):
    """Program text: write(t, s, z, W) -> page image, ink = 1. Weight rows: 21 state, time, 55 labels, 21 outputs."""
    m = ck["meta"]; k = consts(ck, P); vec = lambda v: "[" + ",".join(fmt(t, 2) for t in v) + "]"; S = pm.SUB
    marks = "{" + ",".join(f"{ord(a)}:({cx(b[0])},{cx(b[1])})" for a, b in MARKS.items()) + "}"
    hs = "[" + ",".join(fmt(v) for v in k["hs"]) + "]"; gi = pm.times(k["gi"])
    JOIN = f";a=q[1]-q[0]+1e-9;v=q[0]+a*clip(((q[2]-q[0])/a).real,0,1)\n   if{'(n<3)&(abs(q[2]-v)<' + fmt(k['join']) + ')' if k['join'] < 9 else ' n<3'}:q[2]=v" if k["join"] else ""
    UP = f"e[0]+={fmt(P['up'])};" if P.get("up") else ""
    return f"""from numpy import*
def write(t,s,z={z},W={P['width']}):
 w={pm.weights_src(ck)}
 M={marks};N=lambda g:g.normal(0,r_[5*[{fmt(k['sd'][0])}],16*[{fmt(k['sd'][1])}]])
 g=random.default_rng(s);e=g.normal(size=6);{UP}X=9;Y=0;r={fmt(k['r0'])};S=[]
 t=t.encode()
 for o,c in enumerate(t):
  d=b'{tpl.CHARS}'.find(c-32*(c in b'{ALIAS}'));h=c in M
  if(d<0)>h:
   X+={fmt(P['space'])}
   if(c==10)|(X+{P['est']}*len((t[o+1:].split()+[b''])[0])>W):X=9+{fmt(P['margin'])}*abs(g.normal());Y+={P['pitch']}
   continue
  if X>W+{P['over']}:X=9;Y+={P['pitch']}
  if h:p=r_[linspace(*M[c],33),0][:33+(c<34)];b=p.imag.max();j=zeros(6)
  else:
   j=N(g);x=j*{fmt(k['fa'], 2)}+N(random.default_rng([s,c]))*{fmt(k['fb'], 2)};x[:3]=x[:3]*{vec(k['ca'])}+e[:3]*{vec(k['cb'])};k=1
   if c>96:k=b'{KIND}'[c-97]-48
   {pm.step_src(ck)}
   x[1:3]=x[1:3].clip(-{fmt(k['lim'][0])},{fmt(k['lim'][1])});q=x[5::2]*(x[1]{gi}+{fmt(k['b0'])})+x[6::2]*(x[0]{gi}+1j);n=2+4*(x[4]<0);q[abs(q-q[8-n//2])<{fmt(k['snap'])}]=q[8-n//2]{JOIN}
   p=convolve(interp(r_[{-S}:{10 * S + 1}]/{S},r_[:10],q[r_[:n,n-1,n,n:8]]),ones({S}))[{S - 1}:{1 - S}];p=p[r_[:{S}*n+2,{S}*n+{2 * S}:{S}*n+{2 * S}+({8 * S + 2}-{S}*n)*((x[3]>0)|(n<3))]]
   p*={hs}[k]/ptp(p.imag)*(1+{fmt(P['size_j'])}*j[3])*(1+{fmt(P['size_w'])}*e[5]);b={k['drop']}*(k//2==1);r={fmt(k['r0'])}+{fmt(k['rs'])}*x[2]
  u,v=p.real,p.imag;p+=X-u.min()+1j*({P['base']}+b+Y+{fmt(P['slope'])}*e[3]*X+{fmt(P['base_j'])}*j[4]-v.max());S+=[(p,r)];X=u.max()+2*r+{fmt(P['gap'])}+{fmt(P['gap_s'])}*e[4]+{fmt(P['gap_j'])}*j[5]
 I=zeros((z*(Y+{P['base'] + 12}),z*(W+{P['pad']})))
 for p,r in S:a=int(p.real.min()-9)*z;b=int(p.imag.min()-9)*z;q=I[b:b+{P['win']}*z,a:a+{P['win']}*z];maximum(q,(r*z-abs(c_[b:b+len(q)]*1j+r_[a:a+len(q[0])]-z*p[:,None,None]).min(0))/{fmt(m['soft'])},q)
 return I.clip(0,1)"""


def check(src, ck, texts, seeds, P=PAGE, z=3):
    """Run the program text unchanged; largest pixel difference to the reference."""
    assert all(b == 10 or 32 <= b < 127 for b in src.encode()) and not src.endswith("\n"); ns = {}; exec(src, ns); worst = 0.
    for t in texts:
        for s in seeds: worst = max(worst, float(np.abs(ns["write"](t, s, z, P["width"]) - page(ck, t, s, P, z)).max()))
    return worst


def ink(img, paper=(250, 247, 240), pen=(28, 32, 74)):
    """Ink image in [0,1] -> RGB picture for showing (not part of the program)."""
    a = img[..., None]; return (np.array(paper) * (1 - a) + np.array(pen) * a).astype(np.uint8)


def sheet(pages, cols=2, pad=30, paper=(250, 247, 240)):
    """Several page images (RGB arrays) on one sheet, in order, left to right then down."""
    rows = [pages[i:i + cols] for i in range(0, len(pages), cols)]; w = max(p.shape[1] for p in pages)
    hs = [max(p.shape[0] for p in r) for r in rows]; out = np.full((sum(hs) + pad * (len(rows) + 1), cols * w + pad * (cols + 1), 3), paper, np.uint8); y = pad
    for r, h in zip(rows, hs):
        for i, p in enumerate(r): out[y:y + p.shape[0], pad + i * (w + pad):pad + i * (w + pad) + p.shape[1]] = p
        y += h + pad
    return out

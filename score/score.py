"""Score a model with both classifiers.  python score.py ../model.py [samples] [seed]   (needs numpy and torch)"""
import os
import string
import sys
import numpy as np
import judgelib as lib

here = os.path.dirname(os.path.abspath(__file__))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "model.py")
n = int(sys.argv[2]) if len(sys.argv) > 2 else 400
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 5150123
src = open(path).read()
g = {}
exec(src, g)
chars = lib.KEEP if "full" in os.path.basename(path) else [c for c in lib.KEEP if c not in string.ascii_uppercase]

G = {}
for c in chars:
    np.random.seed(seed + ord(c))
    s = [np.c_[p.real, -p.imag] for p in g["f"](c * n)]
    k = len(s) // n
    G[c] = [s[i:i + k] for i in range(0, len(s), k)]
G, _, _ = lib.normalise(G)
print(os.path.basename(path), len(src.encode()), "bytes,", len(chars), "characters,", n, "samples each")
for name in "judge.pt", "judge_b.pt":
    J = lib.load_judge(os.path.join(here, name))
    acc = {}
    for c in chars:
        pred = [lib.KEEP[i] for i in lib.read(J, np.stack([lib.pack(q) for q in G[c]]))]
        acc[c] = np.mean([p in lib.SAME[c] for p in pred])
    worst = ", ".join(f"{c} {acc[c]:.1%}" for c in sorted(acc, key=acc.get)[:5])
    print(f"{name}: {np.mean(list(acc.values())):.2%}   worst: {worst}")

"""Integer weights -> model.py: the readable reference (page.py) written out as program text, then shortened.

    python pack.py [weights.npz] [out.py]
"""
import re, sys
import numpy as np
import page, pm

# Text X would turn into a mention, tag or link if the code is pasted into a post
BAD = r"(?<![A-Za-z0-9_!#$%&*@])@\w|(?<![\w&])[#$][A-Za-z]|[A-Za-z0-9]\.[A-Za-z]{2,4}(?![A-Za-z0-9])"
STYLE = ".3,.15,.19"        # how far a page's slant, width and pen weight can move. The net itself does not depend on these.


def build(ck):
    s = page.export(ck)

    def r(a, b, n=1):
        nonlocal s
        assert s.count(a) == n, (a, s.count(a)); s = s.replace(a, b)

    r("range(32)", "r_[:32]"); r("S=[]\n t=t.encode()", "S=[];t=t.encode()"); r("S+=[(p,r)]", "S+=(p,r),"); r("size=6", "0,1,6"); r("[b'']", "[[]]")
    r("random.default_rng", "R", 2); r(" M={46", " R=random.default_rng;M={46"); r("(r_[x,i*.105]@w[:22]+", "(w[:22].T@r_[x,i*.105]+")
    r("e[:3]*[.11,.085,.19]", f"e[:3]*[{STYLE}]")
    # hidden units can sit in any order: pick one whose text is safe to paste
    i = s.index("rb'") + 3; j = s.index("','b')", i); blob = np.frombuffer(s[i:j].encode(), "u1").reshape(-1, 40); g = np.random.default_rng(0)
    while True:
        t = blob[:, g.permutation(40)].tobytes().decode()
        if not re.search(BAD, t) and "\\'" not in t and t[-1] != "\\": break
    return s[:i] + t + s[j:] + "\nmatch=lambda X,c:argmin([abs(write(c,i,1)-X).sum()for i in r_[:999]])"


if __name__ == "__main__":
    src = build(pm.read(sys.argv[1] if len(sys.argv) > 1 else "weights.npz"))
    if len(sys.argv) > 2: open(sys.argv[2], "w").write(src)
    print(len(src.encode()), "bytes")

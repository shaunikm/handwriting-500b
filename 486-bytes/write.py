"""python write.py "hello world" [out.png] [--full]   (needs numpy and matplotlib)"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

args = [a for a in sys.argv[1:] if a != "--full"]
if "--full" in sys.argv:
    from model_full import f
else:
    from model import f
text = args[0] if args else "happy new year 2027!"
out = args[1] if len(args) > 1 else "out.png"
if "--full" not in sys.argv:
    text = text.lower()
bad = set(text) - set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!',-.? ")
if bad:
    sys.exit("unsupported characters: " + " ".join(sorted(bad)))
fig, ax = plt.subplots(figsize=(max(3, len(text) * 0.55), 2))
for s in f(text):
    ax.plot(s.real, s.imag, "k", lw=2.5, solid_capstyle="round")
ax.set_aspect("equal")
ax.axis("off")
fig.savefig(out, dpi=150, bbox_inches="tight")
print("wrote", out)

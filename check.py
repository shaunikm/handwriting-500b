"""Checks: size, printable text, model_readable.py draws the same pages, and train/weights.npz packs to exactly model.py."""
import os, sys
import numpy as np
import model, model_readable as readable

here = os.path.dirname(os.path.abspath(__file__)); src = open(os.path.join(here, "model.py"), "rb").read()
assert len(src) == 3746 and all(b == 10 or 32 <= b < 127 for b in src); print("ok  3746 bytes, printable ASCII")
for text in ["The quick brown fox jumps over the lazy dog.", "ABCDEFGHIJKLMNOPQRSTUVWXYZ 0123456789", "it's a page,\nwith lines - yes!"]:
    for seed in range(5): assert np.abs(model.write(text, seed) - readable.write(text, seed)).max() < 1e-9
print("ok  model_readable.py draws the same pages")
assert model.match(model.write("4", 7, 1), "4") == readable.match(readable.write("4", 7, 1), "4") == 7; print("ok  match finds the hand a character came from")
sys.path.insert(0, os.path.join(here, "train")); import pack, pm
assert pack.build(pm.read(os.path.join(here, "train", "weights.npz"))).encode() == src; print("ok  train/weights.npz packs to model.py, byte for byte")

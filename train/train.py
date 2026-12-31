"""Train the network on pen paths and save its integer weights.

    python train.py [--out weights_new.npz] [--seed 1] [--steps 22000] [--epochs 12]
    python pack.py weights_new.npz model_new.py

The defaults are the settings of the released model. pack.py's shortening steps expect the released constants, so a
retrained network can need small edits there.
"""
import argparse
import numpy as np, torch
import pm, tpl

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits", default="pen_paths.npz"); ap.add_argument("--out", default="weights_new.npz"); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=22000); ap.add_argument("--epochs", type=int, default=12, help="integer polish passes")
    ap.add_argument("--hidden", type=int, default=40); ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    Z, Y, meta = pm.load(a.fits); print("pen paths", len(Z), "characters", len(tpl.CLS))
    net = pm.train(Z, Y, pm.Net(len(tpl.CLS), a.hidden), sigma=.2, nq=.5, N=32, w=4., steps=a.steps, seed=a.seed, log=True)
    ck = pm.checkpoint(net, meta, .2, .5, 32, 4.)
    if a.epochs: ck, before, after = pm.polish(ck, Z, Y, a.epochs, seed=a.seed); print("loss before and after polish", before, after)
    pm.save(a.out, ck); print("saved", a.out, "with", ck["A"].size + ck["B"].size, "weights")

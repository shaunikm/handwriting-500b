"""Write text with the model.

    python write.py "Hello, world!" out.png               a random hand
    python write.py "Hello, world!" out.png --seed 7      one fixed hand
    python write.py "Hello, world!" out.png --like my4.png 4
                                                          the hand closest to your picture of a handwritten 4
"""
import argparse
import numpy as np
from PIL import Image
from model import match, write


def place(path):
    """Picture of one character -> the same character where the model would draw it (62 x 540, 1 = ink)."""
    a = np.asarray(Image.open(path).convert("L"), float); a = (a - a.min()) / max(np.ptp(a), 1)
    if np.median(a) > .5: a = 1 - a                        # dark ink on light paper
    y, x = np.where(a > .4); a = a[y.min():y.max() + 1, x.min():x.max() + 1]
    h, w = 23, min(60, max(3, round(a.shape[1] * 23 / a.shape[0])))
    a = np.asarray(Image.fromarray((a * 255).astype("u1")).resize((w, h), Image.BICUBIC), float) / 255
    page = np.zeros((62, 540)); page[29:29 + h, 7:7 + w] = a
    return page


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Write text with a 3.7 KB diffusion model.")
    p.add_argument("text"); p.add_argument("out"); p.add_argument("--seed", type=int)
    p.add_argument("--like", nargs=2, metavar=("PICTURE", "CHARACTER"), help="copy the lean, width and thickness of one handwritten character")
    a = p.parse_args(); seed = a.seed
    if a.like: seed = int(match(place(a.like[0]), a.like[1]))
    if seed is None: seed = int(np.random.default_rng().integers(10 ** 6))
    page = write(a.text.replace("\\n", "\n"), seed); ink = np.where(page.max(0) > 0)[0]
    if len(ink): page = page[:, :ink[-1] + 30]
    Image.fromarray((255 - 255 * page).astype("u1")).save(a.out); print("seed", seed)

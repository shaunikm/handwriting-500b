# A handwriting diffusion model in 3.7 KB

It writes every letter and digit by hand, starting from random noise, and it can match your style from a single character. [`model.py`](model.py) is the whole thing: 3,746 bytes of Python, trained weights included. NumPy is the only import.

Made by [Shaunik Musukula](https://github.com/shaunikm) and [Vivan Doshi](https://github.com/vivandoshi08).

![Four lines written by the model, each in a different hand](images/hands.png)

## Try it

```sh
pip install numpy pillow
python write.py "Hello, world!" out.png                                  # a random hand
python write.py "Hello, world!" out.png --seed 7                         # one fixed hand
python write.py "Hello, world!" out.png --like images/4_leans_back.png 4 # copy the style of this 4
```

Or from Python:

```python
from model import write
page = write("Hello, world!", 7)   # text, seed -> image as an array, 1 = ink
```

## Matching a style

![Two handwritten 4s, and a sentence written in the style of each](images/style.png)

Give it a picture of one handwritten character. It writes that character in 999 different hands, keeps the closest one, and writes everything else in that hand. This takes a second or two on a laptop.

It picks up **lean, width and thickness**. It is not a copy of your exact handwriting. On digits from 60 people, the lean of the output followed the lean of the input with a correlation of 0.69, and the width with 0.67.

## How it works

### It draws pen strokes, not pixels

![An R and the 21 numbers that describe it](images/pen_points.png)

A letter is 21 numbers: 8 points for the pen to pass through (x and y), plus slant, width, thickness, whether the pen lifts, and which stroke comes first. A 28×28 image of the same letter would be 784 numbers.

### Noise to letter in 32 steps

![R, a and 4 forming from noise](images/noise_to_letter.png)

The 21 numbers start as random noise. One small network runs 32 times, and each pass moves them closer to a letter:

$$x \leftarrow x + g_i \, B \, \mathrm{relu}(A x + c_{\text{letter}} + a \, i)$$

It has one hidden layer of 40 units and no biases. The step size $g_i$ includes a separate clock for each pen point, so the points settle in the order a pen would reach them.

The training is variance-preserving diffusion with a velocity-style target: the network sees $z = a\,x + \sqrt{1-a^2}\,\sigma\epsilon$ and learns $dz/da$. Sampling adds no fresh noise, as in DDIM.

### 3,920 weights in 1,960 characters

![How one character unpacks to two weights](images/weights.png)

Every weight is a whole number from -4 to 4. The rounding is part of training, not applied afterwards. Nine options per weight means 81 combinations for two, so one printable character can store both. For example, `P` is character 80, and 80 = 8 × 9 + 8, which gives 4 and 4.

### Training data

[EMNIST](https://arxiv.org/abs/1702.05373) stores handwriting as images, with no record of how the pen moved. So [`train/fit.py`](train/fit.py) first finds a likely pen path for each image, by adjusting the points until the drawn letter matches. The order of the strokes comes from templates we wrote, not from recorded pens. After dropping bad fits, 17,694 paths were used for training.

## Does it work?

A separate classifier, trained on real handwriting, reads **99.4%** of the generated capitals and **98.6%** of the digits correctly. That is for single letters drawn with these weights, before the range of slants and widths was widened for style matching. Lowercase was not scored.

## What is learned and what isn't

- **Learned:** the shape of every letter and digit, and how it varies.
- **Ordinary code:** spacing, line breaks, letter heights and the punctuation marks `. , ' - !`.
- `c o s v w x z` are drawn as small versions of their capitals.
- Any other character becomes a space.

## Files

| File | What it is |
|---|---|
| [`model.py`](model.py) | The model, 3,746 bytes |
| [`model_readable.py`](model_readable.py) | The same program with full names and comments |
| [`write.py`](write.py) | Command-line tool |
| [`check.py`](check.py) | Tests the size, that both versions draw the same pages, and that the trained weights pack to exactly `model.py` |
| [`train/`](train) | Data prep, pen-path fitting, training and packing |
| [`486-bytes/`](486-bytes) | Our earlier model: a stroke table with noise, not a neural network |

## Train it yourself

The fitted pen paths are included, so you can skip the data prep:

```sh
pip install numpy scipy torch
cd train
python train.py                           # trains on pen_paths.npz, saves weights_new.npz
python pack.py weights.npz model_new.py   # the released weights -> model.py
```

To start from the images, run `prep.py` (downloads EMNIST), `prep_lower.py`, then `fit.py`. The included paths for most capitals came from an earlier version of the same fitter.

## Credits

Inspired by [Miles Cranmer](https://github.com/MilesCranmer)'s 154-byte MNIST classifier. The letters were learned from EMNIST, which is derived from NIST Special Database 19. Much of the code was written with Claude. [MIT license](LICENSE).

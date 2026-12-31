> This is our earlier model. The current one is [in the main folder](..).

# A handwriting model in 486 bytes of Python

Text in, pen strokes out, weights included. It writes a little differently every time.

![Everyday sentences written by the model](images/other_text.png)

This is the whole model ([`model.py`](model.py)):

```python
from numpy import*
def f(s,x=0):
 for c in s:
  o=x;x+=5
  for w in b'2L MB~`1TT1~N:ALC 4J~NN:~2L h:0~N^LF NJ~NC:F~WIDL1~DB2 XA~1C~<0] ON~W< N`~D^g<~~DC:^A~_:~OOLML]~OWD]W~E9U<V~NN~NJM:~E/C<J~~^L~NM:J~N^N:~~~VTL)B~FEUo`~~EK0NU~W9U2V iN~N^_F~:^ hL~DV^~NN;V~VgC(V<~~NhDDS~N^LI~`1K^3CN~iL <:S~NgKLJ~EgD <N~N8D2~~D9D O:~NNL^M'.split(b'~')[ord(c)*4%161%49].split():i=1;yield(p:=o+sum([(b%9-4+8j-b//9*1j+random.randn()/(3+3j))*cos(r_[:32]*(i:=i-1)/10)/(1+i*i/9)for b in w],0));x=max(p.real)+1
```

`f(text)` yields one complex array of 32 pen positions per stroke (real is x, imaginary is y). Drawing them is up to you:

```python
from matplotlib.pyplot import *
for s in f("hello world"): plot(s.real, s.imag, "k")
axis("equal"); show()
```

Or from the command line:

```sh
pip install numpy matplotlib
python write.py "hello world" out.png
```

## How it works

The same program, spread out:

```python
from numpy import *
from numpy.random import randn

weights = b"2L MB~`1TT1~N:ALC 4J~ ... ~NNL^M".split(b"~")   # shortened here
t = arange(32) / 10

def f(text):
    x = 0
    for c in text:
        o = x; x += 5
        glyph = weights[ord(c)*4 % 161 % 49]
        for b in glyph.split():
            b = array(list(b)); i = arange(len(b))
            a = b%9 - 4 + 1j*(8 - b//9)
            a = a + randn(len(b)) / (3+3j)
            p = o + (a / (1 + i*i/9)) @ cos(outer(i, t))
            yield p
            x = max(p.real) + 1
```

**1. Lookup.** `ord(c)*4 % 161 % 49` is a collision-free hash. The 42 characters and space land in 43 different slots out of 49, so there is no character table to store.

**2. Unpacking.** Each printable byte $b$ is one complex weight:

$$a = (b \bmod 9 - 4) + j\,(8 - \lfloor b/9 \rfloor)$$

The letter `e` is 4 bytes, `N^_F`, which unpack to $2,\ -2j,\ 1-2j,\ 3+j$.

**3. Curves.** Each stroke is a short cosine series in the complex plane:

$$p(t) = o + \sum_i \frac{a_i \cos(i\,t)}{1 + i^2/9}, \qquad 0 \le t \le 3.1$$

The $1/(1+i^2/9)$ factor damps the high frequencies, so coarse integer weights still give smooth curves.

**4. Sampling.** Noise $\varepsilon_i/(3+3j)$ with $\varepsilon_i \sim \mathcal N(0,1)$ is added to the weights, not to the points. The whole stroke bends smoothly instead of jittering.

The 486 bytes include a 251-byte table (191 weights, 48 separators, 12 pen lifts) and 235 bytes of code.

### How we saved 14 bytes

The original 500-byte model used the same table. The shorter version counts frequencies down from zero. Since cosine is even and the damping term squares the frequency, using `0, -1, -2, …` gives the same curves. This lets us replace `enumerate` with a counter inside the comprehension. We also use `r_[:32]` for the sample grid, NumPy’s `sum(..., 0)` to add the terms point by point, a default argument for the starting position, and fewer line breaks.

## How it was found

A larger model was fitted to the pen strokes of 30 writers. GPT-6.3 Astra then distilled its average strokes into this basis: least squares, rounding to integers, and dynamic programming to share the bytes out between letters. This is a small statistical model, not a neural network.

Things that lost at this size:

- **One low-rank decoder shared by all letters.** At rank 3 the classifiers read about 45% of its letters. Rank 4 was already over 500 bytes.
- **DEFLATE plus base85.** 538 bytes once the decoder is counted.

## Other versions

| File | Bytes | Characters | Notes |
|---|---:|---|---|
| [`model.py`](model.py) | 486 | a-z, 0-9, `!',-.?` | needs numpy |
| [`model_full.py`](model_full.py) | 689 | adds A-Z | needs numpy, less variation |
| [`standalone.py`](standalone.py) | 500 | a-z, 0-9, `!,.` | no numpy, draws its own SVG, rougher curves |
| [`happy_new_year.py`](happy_new_year.py) | 354 | only "Happy New Year 2027!" | no numpy, draws its own SVG |

The standalone ones read a line and print SVG for an HTML page:

```sh
echo 'Happy New Year 2027!' | python happy_new_year.py > out.html
```

## Scores

Two small classifiers trained on real handwriting read the model's output:

| | Classifier A | Classifier B | Weakest letters |
|---|---:|---:|---|
| `model.py` | 98.8% | 98.8% | g and o, about 90-92% |
| `model_full.py` | 99.9% | 99.9% | K, g and x, about 97% |

**These are not held-out scores.** Both classifiers were used while searching for the weights. They also measure whether a letter can be recognised, not whether it looks natural. 0/O and I/l count as the same letter.

```sh
pip install numpy torch
cd score && python score.py ../model.py
```

## What counts as 486 bytes

- The whole source file, including the import and the weights
- Printable ASCII and newlines only
- The NumPy library itself is external
- The file has no trailing newline. Check with `wc -c model.py`.
- Drawing the strokes isn't counted

## Limits

- Lowercase, digits and `!',-.?` only. Anything else can draw the wrong letter or crash.
- One handwriting style, no joined-up writing.
- `b`, `f` and the comma can be hard to read.

For scale, the handwriting model in [PenGPT](https://github.com/greydanus/pengpt) is 6 MB, about 12,000 times bigger. It also does far more, including cursive and 1,192 different hands.

## Credits

[Vivan Doshi](https://github.com/vivandoshi08) reduced the model from 500 to 486 bytes while preserving its sampled strokes.

The letter shapes and the classifiers were learned from [UJI Pen Characters (Version 2)](https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2), licensed CC BY 4.0. The code is under the [MIT license](LICENSE).

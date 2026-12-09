# mcmcart

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/mcmc_name_dark.svg">
  <img alt="ZACH, drawn by 12 MCMC chains" src="assets/mcmc_name.svg">
</picture>

The animation on my GitHub profile is a name drawn by a sampling algorithm. Nobody placed the dots on the letters. Twelve random walkers were dropped onto a blank canvas and told one rule: *go where the probability is high*. The letters are where the probability is high, so after a few hundred steps the walkers have traced them out.

This README walks through how that works, from turning text into a probability distribution to running Markov chain Monte Carlo (MCMC) on it and turning the result into an animated SVG. Instructions for running it yourself are at the end.

## The pipeline at a glance

```
"ZACH"
  │  1. rasterize text into a black/white mask            src/density.py
  ▼
mask (330 × 860 pixels of 0s and 1s)
  │  2. blur it twice and add the results                 src/density.py
  ▼
target density p(x, y)
  │  3. run 12 Metropolis-Hastings chains on p            src/sampler.py
  ▼
accepted moves + some rejected proposals
  │  4. lay them out on a timeline as CSS animations      src/svg_renderer.py
  ▼
assets/mcmc_name.svg
```

The entry point that ties these together is [src/generate_mcmc.py](src/generate_mcmc.py).

## Step 1: Turn the name into a mask

MCMC needs a function it can evaluate: give it a point `(x, y)` and it says how likely that point is. The first job is to get the letters into a form where "is this point on a letter?" has an answer.

[`rasterize_text_mask`](src/density.py) draws the name in white on an 860 × 330 black image using Pillow, in a heavy font (Arial Black on macOS, falling back to DejaVu Sans Bold or Liberation Sans Bold on Linux). A binary search picks the largest font size that fits the text inside 80% of the width and 56% of the height. Letters are placed one at a time with extra letter spacing (14% of the font size) so that each letter is a separate region rather than one blob.

The image is then thresholded into a **mask**: `1` inside a letter, `0` everywhere else.

## Step 2: Turn the mask into a probability density

The mask can't be the target distribution as it stands. It has two problems:

1. **It is flat.** Inside a letter every pixel is 1, and outside every pixel is 0. A walker sitting in the black background sees 0 in every direction and has no way to tell which way the letters are.
2. **It has hard zeros.** A walker that starts on a 0 can never compute a sensible "how much better is this move?" ratio, because it would be dividing by zero.

[`build_target_density`](src/density.py) fixes both by blurring the mask twice with a Gaussian filter and adding the results:

$$
p(x, y) \;=\; \underbrace{(G_{2.5} * M)(x, y)}_{\text{core}} \;+\; 0.16\,\underbrace{(G_{22} * M)(x, y)}_{\text{halo}} \;+\; 6\times10^{-4}
$$

where $M$ is the mask and $G_\sigma$ is a Gaussian blur with standard deviation $\sigma$ pixels.

- **Core** ($\sigma = 2.5$): a light blur that keeps the letter shapes crisp but softens the edges. This term is where nearly all the probability mass lives, so it decides what the finished picture looks like.
- **Halo** ($\sigma = 22$, weight 0.16): a heavy blur that spreads a faint glow around every letter. It gives a walker in the background a gentle slope to climb toward the nearest letter.
- **Floor** ($6\times10^{-4}$): a tiny constant so the density is never exactly zero anywhere on the canvas.

The density is **unnormalized**: it doesn't integrate to 1. That's fine, and it's part of why MCMC is used here: the algorithm only ever looks at *ratios* of the density, so the normalizing constant cancels out.

The density is stored as a grid of pixels, but walkers move in continuous space. `_bilinear_eval` in [src/sampler.py](src/sampler.py) reads the grid at fractional coordinates by interpolating between the four nearest pixels, and returns 0 for anything outside the canvas.

## Step 3: Sample it with Metropolis-Hastings

### The basic idea

Metropolis-Hastings is a recipe for wandering around a space so that, in the long run, the time you spend in each region is proportional to the probability of that region. Each chain does this on every step:

1. **Propose** a move: from the current point $x$, pick a nearby point $x'$ by adding random Gaussian noise.
2. **Compare** the density there to the density here: $r = p(x') / p(x)$.
3. **Accept** the move with probability $\min(1, r)$. Otherwise **reject** it and stay put.

So uphill moves are always taken, and downhill moves are taken only sometimes, in proportion to how far downhill they go. A walker therefore spends most of its time on the letters but can still wander down their edges and across the gaps between them.

Because the proposal noise is symmetric (moving from $x$ to $x'$ is exactly as likely as moving from $x'$ to $x$), the general Hastings correction term cancels and the acceptance ratio is just $p(x')/p(x)$. That's the form used in `run_mixture_mh`.

### Mixture proposals: small steps and occasional jumps

A single step size has a problem with a name. Small steps trace the letter shapes in fine detail, but a walker that lands in the "Z" may never cross the gap to the "H". Large steps cross gaps, but most of them land in the background and get rejected.

The sampler uses both. On each step, each chain independently flips a weighted coin:

| | Probability | Step size (std. dev.) | Purpose |
|---|---|---|---|
| Local move | 95% | 7.5 px on the landing page (5.5 px default) | Trace the strokes of the current letter |
| Global jump | 5% | 100 px | Leap to a different letter |

The mixing probability doesn't depend on where the chain is, so the mixture of two symmetric Gaussians is still symmetric and the simple acceptance ratio above still holds.

### Many chains, spread out from the start

Twelve chains run in parallel, all vectorized with NumPy, so one loop iteration moves all of them. Rather than starting at random, chains are **stratified**: their starting x positions are spaced evenly from 10% to 90% of the canvas width (plus a little noise), and their y positions are random in the middle band. Every letter has a chain starting near it, so the picture fills in evenly from the first frame instead of one letter at a time.

### What gets recorded

The sampler runs 900 steps per chain. For each step it records:

- **Every accepted move** as an `AcceptedSample`: where the chain came from, where it went, which chain it was, the step number, and whether it was a global jump.
- **A thinned subset of rejected proposals** (at most 350) as `RejectedProposal`, kept purely so the animation can show the sampler "trying and failing".

On the landing page run, 8,766 of 10,800 proposals were accepted (81.2%). That's high for MCMC, where 20–50% is common advice for efficiency. Here the small local step is chosen for looks: short steps draw clean strokes inside a letter.

> **A note on rigor.** This is a visualization, so it bends a couple of textbook rules. A proper MCMC sample counts a rejected step as a repeat of the current point; here only accepted positions are drawn and histogrammed. There's also no burn-in period, because watching the chains find the letters is the point of the animation.

## Step 4: Draw it as an animated SVG

[`render_animated_svg`](src/svg_renderer.py) turns the sampler output into a single self-contained SVG file. It has to work inside a GitHub README, which displays SVGs through an `<img>` tag. That rules out JavaScript, external files and web fonts, so everything is done with plain SVG shapes and CSS animations.

**Time.** Step number maps to time: a sample from step `s` appears at `s / 899 × 12` seconds. Every element is in the file from the start, hidden, with an `animation-delay` that reveals it at the right moment.

**Layers**, back to front:

- **Grid**: faint lines every 50 px, in the density's own coordinates.
- **Contour**: one hairline outline at 25% of the peak density, extracted with scikit-image's `find_contours`. This is the "true answer" the chains are converging to.
- **Rejected proposals**: grey lines from a chain's position to where it tried to go, flickering in and out over half a second.
- **Trajectories**: faint coloured lines for each accepted local move. Global jumps are left out so long lines don't cut across the picture.
- **Samples**: a dot at each accepted position. Each one lands with a small "pop" (scales from 2.6× down to normal size). To keep the file under ~400 KB, the 8,766 accepted samples are thinned to 1,500 evenly spaced ones for drawing.
- **Marginal histograms** along the left and bottom edges. These show how the samples are distributed along each axis, and they grow as the chains run. Each bar's growth is precomputed at 11 checkpoints and played back as a `scaleX`/`scaleY` keyframe animation. Unlike the dots, the histograms count *all* accepted samples.
- **Stats box**: sampler name, target, chains, samples and acceptance rate.

**Colour.** Each chain gets its own colour from a ramp: warm reds and ambers on the light theme, blues and teals on the dark theme. The background is transparent so it sits on whatever colour GitHub uses. The `<picture>` element at the top of this file serves the dark version to readers in dark mode.

**Font.** The stats box uses JetBrains Mono. Since an `<img>` SVG can't load fonts, the renderer uses fontTools to cut the font down to just the characters in the stats box and embeds it as base64. The licence notice is kept in the subset, as the SIL Open Font License requires.

**Accessibility.** Under `prefers-reduced-motion`, all animation is switched off and the finished picture is shown straight away.

## The interactive explorer

[assets/mcmc_interactive.html](assets/mcmc_interactive.html) is a playground for the same algorithm. It's a single HTML file with no dependencies, written by [src/interactive_html.py](src/interactive_html.py). It re-implements steps 1–3 in JavaScript, so it runs live in the browser instead of replaying a recording.

It opens with the target `NAME`. You can:

- Type any text (up to 18 characters) and press **Apply** to rebuild the density and restart.
- Change the **proposal σ** to see the trade-off from Step 3: small σ gives high acceptance and slow exploration, large σ gives lots of rejections.
- Set the **global jump** probability to 0% to watch chains get stuck on one letter.
- Change the number of **chains** and the **speed** (MH steps per frame).
- **Click** the canvas to teleport a random chain to that spot. Click somewhere empty to watch it climb back.
- Toggle the density glow, trails, rejected proposals (shown in red) and chain heads.

## Running it

### Requirements

- Python 3.11 or later
- [uv](https://docs.astral.sh/uv/) (recommended), or pip

Dependencies are NumPy, SciPy, scikit-image, Pillow and fontTools, listed in [pyproject.toml](pyproject.toml).

### Install

```bash
git clone <this repo>
cd mcmcart
uv sync
```

Without uv:

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy scipy scikit-image pillow fonttools
```

### Generate the images

Run the generator as a module from the repo root:

```bash
uv run python -m src.generate_mcmc --open
```

This writes `assets/mcmc_name.svg` and `assets/mcmc_interactive.html`, prints the acceptance rate, and opens the explorer in your browser.

To reproduce the landing page images exactly:

```bash
# light SVG + interactive HTML
uv run python -m src.generate_mcmc --name ZACH --chains 12 --sigma-local 7.5

# dark SVG only
uv run python -m src.generate_mcmc --name ZACH --chains 12 --sigma-local 7.5 \
  --theme dark --svg-out assets/mcmc_name_dark.svg --no-html
```

The run uses a fixed seed (42), so the dots come out identical every time. Only the embedded font bytes differ between runs, because fontTools stamps a timestamp into the font subset.

To make your own:

```bash
uv run python -m src.generate_mcmc --name ADA --theme dark --svg-out assets/ada_dark.svg
```

### Options

| Flag | Default | What it does |
|---|---|---|
| `--name` | `ZACHARY` | Text drawn in the SVG |
| `--html-name` | `NAME` | Starting text in the interactive explorer |
| `--width`, `--height` | `860`, `330` | Canvas size in pixels |
| `--chains` | `10` | Number of parallel chains |
| `--steps` | `900` | MH steps per chain |
| `--sigma-local` | `5.5` | Std. dev. of local moves (px) |
| `--sigma-global` | `100` | Std. dev. of global jumps (px) |
| `--jump-prob` | `0.05` | Chance that a step is a global jump |
| `--seed` | `42` | Random seed |
| `--duration` | `12` | SVG animation length (seconds) |
| `--font` | system bold font | Path to a `.ttf`/`.ttc` used to draw the letters |
| `--theme` | `light` | `light` or `dark` colours for the SVG |
| `--svg-out` | `assets/mcmc_name.svg` | Where to write the SVG |
| `--html-out` | `assets/mcmc_interactive.html` | Where to write the explorer |
| `--no-html` | off | Skip writing the explorer |
| `--open` | off | Open the explorer in your browser when done |

Tips:

- Long names get a smaller font and thinner strokes. Give them more `--steps` or `--chains` so the letters fill in.
- Raising `--steps` also raises file size. Drawn dots are capped at 1,500, but trajectory lines and histogram data grow with the run.
- If letters come out in an unexpected font, pass `--font` explicitly. The default search list is in `FONT_CANDIDATES` in [src/density.py](src/density.py).

### Putting it on your GitHub profile

Commit both SVGs to your profile repository and use a `<picture>` element so light and dark mode each get the right one:

```html
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/mcmc_name_dark.svg">
  <img alt="My name, drawn by MCMC chains" src="assets/mcmc_name.svg">
</picture>
```

## Project layout

```
src/
  density.py           Step 1–2: text → mask → target density
  sampler.py           Step 3: multi-chain mixture Metropolis-Hastings
  svg_renderer.py      Step 4: animated SVG with marginal histograms
  interactive_html.py  Browser explorer (JS port of steps 1–3)
  generate_mcmc.py     Command-line entry point
assets/                Generated SVGs and HTML
fonts/                 JetBrains Mono (SIL OFL 1.1), embedded in the SVG
```

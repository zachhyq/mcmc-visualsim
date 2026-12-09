"""Pure-CSS animated SVG renderer for the MCMC name visualization.

The SVG is laid out like a figure from a statistics paper: the sampled name
is the only loud element, set on a faint grid, with marginal histograms on
the left and bottom that grow as the chains sample and a box of run
statistics underneath. The
background is transparent so it sits on whatever page colour GitHub uses.
"""

from __future__ import annotations

from html import escape
from pathlib import Path

import numpy as np
from skimage.measure import find_contours

from .density import TargetDensity
from .sampler import SamplerResult

THEMES: dict[str, dict] = {
    "light": {
        # Warm ramp across chains: crimson -> red -> orange -> amber -> ochre
        "ramp": ["#9f1239", "#dc2626", "#ea580c", "#d97706", "#ca8a04"],
        "bar": "#a8a29e",
        "spine": "#d6d3d1",
        "contour": "#a8a29e",
        "contour_opacity": 0.45,
        "grid": "#e7e5e4",
        "caption": "#78716c",
        "value": "#292524",
        "box_fill": "#fafaf9",
        "box_stroke": "#e7e5e4",
        "rejection": "#57534e",
        "dot_opacity": 0.6,
        "line_opacity": 0.14,
    },
    "dark": {
        # Cool ramp across chains: indigo -> blue -> sky -> cyan -> teal
        "ramp": ["#818cf8", "#60a5fa", "#38bdf8", "#22d3ee", "#5eead4"],
        "bar": "#6e7681",
        "spine": "#30363d",
        "contour": "#8b949e",
        "contour_opacity": 0.35,
        "grid": "#21262d",
        "caption": "#8b949e",
        "value": "#e6edf3",
        "box_fill": "#161b22",
        "box_stroke": "#30363d",
        "rejection": "#8b949e",
        "dot_opacity": 0.65,
        "line_opacity": 0.16,
    },
}

# JetBrains Mono is embedded (subset to the glyphs used) because SVGs shown
# through <img> on GitHub cannot load web fonts or rely on local installs.
FONT_DIR = Path(__file__).resolve().parent.parent / "fonts"
FONT_FILES = {400: "JetBrainsMono-Regular.ttf", 600: "JetBrainsMono-SemiBold.ttf"}
MONO = "'JBMono', 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
STAT_FONT_PX = 11
MONO_ADVANCE = 0.6  # JetBrains Mono advance width, in em

# Layout constants (px)
GRID_PX = 50  # grid spacing in density coordinates
STATS_GAP = 12  # space between bottom histogram and the stats box
STATS_H = 30

# Layout constants (px)
PAD_X = 32  # breathing room around the letters inside the plot
PAD_Y = 30
HIST_GAP = 6  # gap between plot edge and histogram bars
HIST_DEPTH = 34  # longest histogram bar
BIN_PX = 9  # approximate histogram bin width
HIST_CHECKPOINTS = 10  # keyframe stops used to grow each histogram bar


def _font_faces(text: str) -> str:
    """Return @font-face rules embedding JetBrains Mono subset to `text`."""
    import base64
    import io

    from fontTools import subset
    from fontTools.ttLib import TTFont

    rules = []
    for weight, fname in FONT_FILES.items():
        path = FONT_DIR / fname
        if not path.exists():
            continue  # fall back to the system monospace stack
        font = TTFont(path)
        opts = subset.Options()
        opts.flavor = "woff"
        opts.layout_features = []  # no ligatures needed for these labels
        # Keep copyright (0), family (1), trademark (7) and licence (13, 14)
        # records: the OFL requires the notice to travel with every copy
        opts.name_IDs = [0, 1, 7, 13, 14]
        sub = subset.Subsetter(opts)
        sub.populate(text=text)
        sub.subset(font)
        buf = io.BytesIO()
        font.flavor = "woff"
        font.save(buf)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        rules.append(
            f"@font-face {{ font-family: 'JBMono'; font-weight: {weight}; "
            f"src: url(data:font/woff;base64,{b64}) format('woff'); }}"
        )
    return "\n    ".join(rules)


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _ramp(stops: list[str], n: int) -> list[str]:
    """Interpolate n colours evenly along a list of hex stops."""
    rgb = np.array([_hex_to_rgb(s) for s in stops], dtype=float)
    out = []
    for i in range(n):
        t = 0.0 if n == 1 else i / (n - 1) * (len(stops) - 1)
        lo = min(int(t), len(stops) - 2)
        f = t - lo
        c = rgb[lo] * (1 - f) + rgb[lo + 1] * f
        out.append("#{:02x}{:02x}{:02x}".format(*(int(round(v)) for v in c)))
    return out


def _num(v: float) -> str:
    return f"{v:.3g}"


def render_animated_svg(
    target: TargetDensity,
    result: SamplerResult,
    output_path: str | Path,
    duration_sec: float = 12.0,
    max_rendered_samples: int = 1500,
    theme: str = "light",
) -> Path:
    """Render an animated, GitHub-compatible SVG to output_path."""
    if theme not in THEMES:
        raise ValueError(f"Unknown theme {theme!r}; choose from {sorted(THEMES)}")
    th = THEMES[theme]
    colors = _ramp(th["ramp"], max(1, result.n_chains))

    # Crop the plot to the letters so the name fills the banner
    ys_m, xs_m = np.nonzero(target.mask > 0.5)
    if len(xs_m):
        cx0 = max(0.0, float(xs_m.min()) - PAD_X)
        cx1 = min(float(target.width), float(xs_m.max()) + PAD_X)
        cy0 = max(0.0, float(ys_m.min()) - PAD_Y)
        cy1 = min(float(target.height), float(ys_m.max()) + PAD_Y)
    else:
        cx0, cy0, cx1, cy1 = 0.0, 0.0, float(target.width), float(target.height)
    pw = cx1 - cx0
    ph = cy1 - cy0

    margin_left = 8 + HIST_DEPTH + HIST_GAP
    margin_top = 8
    margin_right = 8
    margin_bottom = HIST_GAP + HIST_DEPTH + STATS_GAP + STATS_H + 2
    svg_w = int(round(margin_left + pw + margin_right))
    svg_h = int(round(margin_top + ph + margin_bottom))
    ox = margin_left - cx0  # density coords -> svg coords
    oy = margin_top - cy0
    left = margin_left
    top = margin_top
    right = margin_left + pw
    bottom = margin_top + ph

    max_step = max(1, result.n_steps - 1)

    def delay_of(step_idx: int) -> float:
        return (step_idx / max_step) * duration_sec

    # Samples to draw (thinned) and to histogram (all, inside the crop)
    samples = result.samples
    if len(samples) > max_rendered_samples:
        idx = np.linspace(0, len(samples) - 1, max_rendered_samples, dtype=int)
        samples = [samples[i] for i in idx]

    all_x = np.array([s.x for s in result.samples], dtype=float)
    all_y = np.array([s.y for s in result.samples], dtype=float)
    all_step = np.array([s.step_idx for s in result.samples], dtype=int)

    # Single hairline outline of the target density
    contour_paths: list[str] = []
    level = 0.25 * float(target.density.max())
    for c in find_contours(target.density, level=level):
        if len(c) < 8:
            continue
        step = max(1, len(c) // 120)
        pts = c[::step]
        d = "M" + " L".join(f"{p[1] + ox:.1f},{p[0] + oy:.1f}" for p in pts) + "Z"
        contour_paths.append(f'<path d="{d}"/>')

    # Marginal histograms that grow as the chains sample
    checkpoints = [round(k / HIST_CHECKPOINTS * max_step) for k in range(HIST_CHECKPOINTS + 1)]
    keyframes: list[str] = []
    bars: list[str] = []

    def add_hist(values: np.ndarray, lo: float, hi: float, axis: str) -> None:
        n_bins = max(8, int(round((hi - lo) / BIN_PX)))
        final, edges = np.histogram(values, bins=n_bins, range=(lo, hi))
        peak = max(1, int(final.max()))
        cum = [np.histogram(values[all_step <= s], bins=n_bins, range=(lo, hi))[0] for s in checkpoints]
        scale_fn = "scaleY" if axis == "x" else "scaleX"
        for i in range(n_bins):
            if final[i] == 0:
                continue
            name = f"h{axis}{i}"
            stops = " ".join(
                f"{k / HIST_CHECKPOINTS * 100:.0f}%{{transform:{scale_fn}({_num(cum[k][i] / final[i])})}}"
                for k in range(HIST_CHECKPOINTS + 1)
            )
            keyframes.append(f"@keyframes {name}{{{stops}}}")
            length = final[i] / peak * HIST_DEPTH
            a = float(edges[i]) + 1.0
            span = max(1.0, float(edges[i + 1] - edges[i]) - 2.0)
            if axis == "x":
                bars.append(
                    f'<rect class="bx" x="{a + ox:.1f}" y="{bottom + HIST_GAP:.1f}" '
                    f'width="{span:.1f}" height="{length:.1f}" rx="1" style="animation-name:{name}"/>'
                )
            else:
                bars.append(
                    f'<rect class="by" x="{left - HIST_GAP - length:.1f}" y="{a + oy:.1f}" '
                    f'width="{length:.1f}" height="{span:.1f}" rx="1" style="animation-name:{name}"/>'
                )

    add_hist(all_x, cx0, cx1, "x")
    add_hist(all_y, cy0, cy1, "y")

    # Rejected proposals: brief neutral flicker, gone once resolved
    rej_lines = [
        f'<line class="r" x1="{r.from_x + ox:.1f}" y1="{r.from_y + oy:.1f}" '
        f'x2="{r.to_x + ox:.1f}" y2="{r.to_y + oy:.1f}" style="animation-delay:{delay_of(r.step_idx):.2f}s"/>'
        for r in result.rejections
    ]

    # Accepted moves and samples
    traj_lines: list[str] = []
    sample_dots: list[str] = []
    for s in samples:
        delay = delay_of(s.step_idx)
        color = colors[s.chain_id % len(colors)]
        if not s.is_global_jump:
            traj_lines.append(
                f'<line class="t" x1="{s.prev_x + ox:.1f}" y1="{s.prev_y + oy:.1f}" '
                f'x2="{s.x + ox:.1f}" y2="{s.y + oy:.1f}" stroke="{color}" '
                f'style="animation-delay:{delay:.2f}s"/>'
            )
        sample_dots.append(
            f'<circle class="d" cx="{s.x + ox:.1f}" cy="{s.y + oy:.1f}" r="2.4" fill="{color}" '
            f'style="animation-delay:{delay:.2f}s"/>'
        )

    # Grid behind the points, aligned to the density's own coordinates
    grid_lines: list[str] = []
    for gx in np.arange(np.ceil(cx0 / GRID_PX) * GRID_PX, cx1, GRID_PX):
        x = gx + ox
        grid_lines.append(f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" y2="{bottom:.1f}"/>')
    for gy in np.arange(np.ceil(cy0 / GRID_PX) * GRID_PX, cy1, GRID_PX):
        y = gy + oy
        grid_lines.append(f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{right:.1f}" y2="{y:.1f}"/>')

    # Run statistics in a box under the bottom histogram
    safe_name = escape(target.text)
    stats = [
        ("Sampler", "Random-walk MH"),
        ("Target", target.text),
        ("Chains", str(result.n_chains)),
        ("Samples", f"{result.total_accepted:,}"),
        ("Acceptance", f"{result.acceptance_rate * 100:.1f}%"),
    ]
    char_w = STAT_FONT_PX * MONO_ADVANCE
    kv_gap = char_w  # one space between label and value
    box_x = left
    box_y = bottom + HIST_GAP + HIST_DEPTH + STATS_GAP
    box_w = pw
    inner_pad = 14
    widths = [len(k) * char_w + kv_gap + len(v) * char_w for k, v in stats]
    spare = max(0.0, box_w - 2 * inner_pad - sum(widths))
    gap = spare / max(1, len(stats) - 1)
    text_y = box_y + STATS_H / 2 + STAT_FONT_PX * 0.36
    stat_items: list[str] = []
    x = box_x + inner_pad
    for i, ((k, v), w) in enumerate(zip(stats, widths)):
        stat_items.append(
            f'<text x="{x:.1f}" y="{text_y:.1f}"><tspan class="k">{escape(k)}</tspan>'
            f'<tspan class="v" dx="{kv_gap:.1f}">{escape(v)}</tspan></text>'
        )
        x += w
        if i < len(stats) - 1:
            dx = x + gap / 2
            stat_items.append(
                f'<line class="sep" x1="{dx:.1f}" y1="{box_y + 8:.1f}" x2="{dx:.1f}" y2="{box_y + STATS_H - 8:.1f}"/>'
            )
            x += gap
    font_css = _font_faces("".join(k + v for k, v in stats) + " ")
    do = th["dot_opacity"]

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {svg_w} {svg_h}" width="{svg_w}" height="{svg_h}" role="img" aria-label="{safe_name}, drawn by {result.n_chains} MCMC chains">
  <!-- Generated by mcmcart. Embeds a subset of JetBrains Mono, Copyright 2020 The JetBrains Mono
       Project Authors (https://github.com/JetBrains/JetBrainsMono), licensed under the SIL Open
       Font License, Version 1.1 (https://openfontlicense.org). JetBrains Mono is a trademark of
       JetBrains s.r.o. -->
  <style>
    .d {{ opacity: 0; fill-opacity: {do}; transform-box: fill-box; transform-origin: center; animation: land 0.9s cubic-bezier(.2,.7,.3,1) forwards; }}
    .t {{ opacity: 0; stroke-opacity: {th["line_opacity"]}; stroke-width: 0.8; animation: show 0.3s ease-out forwards; }}
    .r {{ opacity: 0; stroke: {th["rejection"]}; stroke-width: 0.7; animation: flicker 0.5s ease-out forwards; }}
    .bx, .by {{ fill: {th["bar"]}; fill-opacity: 0.45; transform-box: fill-box; animation-duration: {duration_sec}s; animation-timing-function: linear; animation-fill-mode: forwards; }}
    .bx {{ transform-origin: 50% 0; transform: scaleY(0); }}
    .by {{ transform-origin: 100% 50%; transform: scaleX(0); }}
    .spine {{ stroke: {th["spine"]}; stroke-width: 1; }}
    .contour path {{ fill: none; stroke: {th["contour"]}; stroke-opacity: {th["contour_opacity"]}; stroke-width: 0.8; }}
    .grid line {{ stroke: {th["grid"]}; stroke-width: 0.7; }}
    {font_css}
    .stats rect {{ fill: {th["box_fill"]}; stroke: {th["box_stroke"]}; stroke-width: 1; }}
    .stats text {{ font-family: {MONO}; font-size: {STAT_FONT_PX}px; }}
    .stats .k {{ font-weight: 400; fill: {th["caption"]}; }}
    .stats .v {{ font-weight: 600; fill: {th["value"]}; }}
    .stats .sep {{ stroke: {th["box_stroke"]}; stroke-width: 1; }}
    @keyframes land {{ 0% {{ opacity: 0; transform: scale(2.6); fill-opacity: 1; }} 12% {{ opacity: 1; }} 100% {{ opacity: 1; transform: scale(1); fill-opacity: {do}; }} }}
    @keyframes show {{ to {{ opacity: 1; }} }}
    @keyframes flicker {{ 0% {{ opacity: 0; }} 30% {{ opacity: 0.5; }} 100% {{ opacity: 0; }} }}
    {"".join(keyframes)}
    @media (prefers-reduced-motion: reduce) {{
      .d, .t, .bx, .by {{ animation: none; opacity: 1; transform: none; }}
      .r {{ display: none; }}
    }}
  </style>
  <defs>
    <clipPath id="plot"><rect x="{left:.1f}" y="{top:.1f}" width="{pw:.1f}" height="{ph:.1f}"/></clipPath>
  </defs>

  <g class="grid">{"".join(grid_lines)}</g>

  <g class="contour" clip-path="url(#plot)">{"".join(contour_paths)}</g>

  <g id="marginals">
    <line class="spine" x1="{left - 0.5:.1f}" y1="{top:.1f}" x2="{left - 0.5:.1f}" y2="{bottom:.1f}"/>
    <line class="spine" x1="{left:.1f}" y1="{bottom + 0.5:.1f}" x2="{right:.1f}" y2="{bottom + 0.5:.1f}"/>
    {"".join(bars)}
  </g>

  <g clip-path="url(#plot)">
    <g id="rejections">{"".join(rej_lines)}</g>
    <g id="trajectories">{"".join(traj_lines)}</g>
    <g id="samples">{"".join(sample_dots)}</g>
  </g>

  <g class="stats">
    <rect x="{box_x + 0.5:.1f}" y="{box_y + 0.5:.1f}" width="{box_w - 1:.1f}" height="{STATS_H - 1}" rx="6"/>
    {"".join(stat_items)}
  </g>
</svg>
"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg, encoding="utf-8")
    return out

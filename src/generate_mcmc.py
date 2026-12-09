"""CLI entrypoint to generate animated MCMC SVG and interactive HTML."""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

from .density import build_target_density
from .interactive_html import render_interactive_html
from .sampler import run_mixture_mh
from .svg_renderer import render_animated_svg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate an animated MCMC name visualization (SVG + interactive HTML)."
    )
    parser.add_argument("--name", default="ZACHARY", help="Target text to sample (default: ZACHARY)")
    parser.add_argument(
        "--html-name",
        default="NAME",
        help="Starting target text in the interactive HTML explorer (default: NAME)",
    )
    parser.add_argument("--width", type=int, default=860, help="Plot width in pixels")
    parser.add_argument("--height", type=int, default=330, help="Plot height in pixels")
    parser.add_argument("--chains", type=int, default=10, help="Number of parallel MCMC chains")
    parser.add_argument("--steps", type=int, default=900, help="MCMC steps per chain")
    parser.add_argument("--sigma-local", type=float, default=5.5, help="Local proposal std dev (px)")
    parser.add_argument("--sigma-global", type=float, default=100.0, help="Global jump std dev (px)")
    parser.add_argument("--jump-prob", type=float, default=0.05, help="Probability of global jump")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--duration", type=float, default=12.0, help="SVG animation duration (s)")
    parser.add_argument("--font", default=None, help="Optional path to a TTF/TTC font")
    parser.add_argument(
        "--svg-out",
        default="assets/mcmc_name.svg",
        help="Output path for animated SVG",
    )
    parser.add_argument(
        "--html-out",
        default="assets/mcmc_interactive.html",
        help="Output path for interactive HTML explorer",
    )
    parser.add_argument(
        "--theme",
        choices=["light", "dark"],
        default="light",
        help="Colour theme for the animated SVG (default: light)",
    )
    parser.add_argument(
        "--no-html",
        action="store_true",
        help="Skip writing the interactive HTML explorer",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the interactive HTML visualization in your default browser",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target = build_target_density(
        text=args.name,
        width=args.width,
        height=args.height,
        font_path=args.font,
    )
    result = run_mixture_mh(
        target=target,
        n_chains=args.chains,
        n_steps=args.steps,
        sigma_local=args.sigma_local,
        sigma_global=args.sigma_global,
        global_jump_prob=args.jump_prob,
        seed=args.seed,
    )

    svg_path = render_animated_svg(
        target=target,
        result=result,
        output_path=args.svg_out,
        duration_sec=args.duration,
        theme=args.theme,
    )
    html_path = None if args.no_html else render_interactive_html(
        name=args.html_name,
        output_path=args.html_out,
        width=args.width,
        height=args.height,
        n_chains=args.chains,
        sigma_local=args.sigma_local,
        sigma_global=args.sigma_global,
        global_jump_prob=args.jump_prob,
    )

    svg_kb = Path(svg_path).stat().st_size / 1024.0
    print(
        f"Target='{args.name}' | Chains={result.n_chains} | "
        f"Accepted={result.total_accepted:,}/{result.total_proposals:,} "
        f"({result.acceptance_rate * 100:.1f}%)"
    )
    print(f"SVG  -> {svg_path} ({svg_kb:.1f} KB)")
    if html_path is not None:
        print(f"HTML -> {html_path}")

    if args.open and html_path is not None:
        webbrowser.open(Path(html_path).resolve().as_uri())


if __name__ == "__main__":
    main()

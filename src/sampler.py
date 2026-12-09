"""Multi-chain Mixture Random Walk Metropolis-Hastings sampler."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .density import TargetDensity


@dataclass
class AcceptedSample:
    """A single accepted MCMC state transition."""

    x: float
    y: float
    prev_x: float
    prev_y: float
    chain_id: int
    step_idx: int
    is_global_jump: bool


@dataclass
class RejectedProposal:
    """A rejected proposal recorded for visual telemetry."""

    from_x: float
    from_y: float
    to_x: float
    to_y: float
    chain_id: int
    step_idx: int


@dataclass
class SamplerResult:
    """Complete output of a multi-chain MCMC run."""

    samples: list[AcceptedSample]
    rejections: list[RejectedProposal]
    n_chains: int
    n_steps: int
    total_proposals: int
    total_accepted: int
    sigma_local: float
    sigma_global: float
    global_jump_prob: float
    seed: int

    @property
    def acceptance_rate(self) -> float:
        if self.total_proposals == 0:
            return 0.0
        return self.total_accepted / self.total_proposals


def _bilinear_eval(grid: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Evaluate 2D grid at floating-point (x, y) coordinates; 0 outside bounds."""
    h, w = grid.shape
    in_bounds = (x >= 0.0) & (x <= w - 1.0) & (y >= 0.0) & (y <= h - 1.0)

    xc = np.clip(x, 0.0, w - 1.000001)
    yc = np.clip(y, 0.0, h - 1.000001)

    x0 = np.floor(xc).astype(np.int32)
    y0 = np.floor(yc).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    dx = xc - x0
    dy = yc - y0

    v00 = grid[y0, x0]
    v10 = grid[y0, x1]
    v01 = grid[y1, x0]
    v11 = grid[y1, x1]

    vals = (
        v00 * (1.0 - dx) * (1.0 - dy)
        + v10 * dx * (1.0 - dy)
        + v01 * (1.0 - dx) * dy
        + v11 * dx * dy
    )
    return np.where(in_bounds, vals, 0.0)


def run_mixture_mh(
    target: TargetDensity,
    n_chains: int = 10,
    n_steps: int = 900,
    sigma_local: float = 5.5,
    sigma_global: float = 100.0,
    global_jump_prob: float = 0.05,
    seed: int = 42,
    max_rejections_kept: int = 350,
) -> SamplerResult:
    """Run K parallel Mixture Metropolis-Hastings chains on target density."""
    rng = np.random.default_rng(seed)
    w, h = target.width, target.height
    grid = target.density

    # Stratified initialization across canvas width so all letters are discovered
    xs = np.linspace(w * 0.10, w * 0.90, n_chains) + rng.normal(0.0, 8.0, size=n_chains)
    ys = rng.uniform(h * 0.22, h * 0.78, size=n_chains)
    xs = np.clip(xs, 1.0, w - 2.0)
    ys = np.clip(ys, 1.0, h - 2.0)

    curr_p = _bilinear_eval(grid, xs, ys)

    samples: list[AcceptedSample] = []
    rejections: list[RejectedProposal] = []
    total_proposals = 0
    total_accepted = 0

    # Keep a thin sample of rejections for aesthetic fidelity without SVG bloat
    rej_stride = max(1, (n_chains * n_steps) // max(1, max_rejections_kept * 2))
    rej_counter = 0

    for step in range(n_steps):
        is_global = rng.random(n_chains) < global_jump_prob
        sigmas = np.where(is_global, sigma_global, sigma_local)
        prop_x = xs + rng.normal(0.0, 1.0, size=n_chains) * sigmas
        prop_y = ys + rng.normal(0.0, 1.0, size=n_chains) * sigmas

        prop_p = _bilinear_eval(grid, prop_x, prop_y)
        ratios = np.minimum(1.0, prop_p / np.maximum(curr_p, 1e-12))
        accept = rng.random(n_chains) < ratios

        total_proposals += n_chains
        total_accepted += int(np.sum(accept))

        for k in range(n_chains):
            if accept[k]:
                samples.append(
                    AcceptedSample(
                        x=float(prop_x[k]),
                        y=float(prop_y[k]),
                        prev_x=float(xs[k]),
                        prev_y=float(ys[k]),
                        chain_id=k,
                        step_idx=step,
                        is_global_jump=bool(is_global[k]),
                    )
                )
            else:
                rej_counter += 1
                if (
                    len(rejections) < max_rejections_kept
                    and rej_counter % rej_stride == 0
                    and 0.0 <= prop_x[k] <= w
                    and 0.0 <= prop_y[k] <= h
                ):
                    rejections.append(
                        RejectedProposal(
                            from_x=float(xs[k]),
                            from_y=float(ys[k]),
                            to_x=float(prop_x[k]),
                            to_y=float(prop_y[k]),
                            chain_id=k,
                            step_idx=step,
                        )
                    )

        xs = np.where(accept, prop_x, xs)
        ys = np.where(accept, prop_y, ys)
        curr_p = np.where(accept, prop_p, curr_p)

    return SamplerResult(
        samples=samples,
        rejections=rejections,
        n_chains=n_chains,
        n_steps=n_steps,
        total_proposals=total_proposals,
        total_accepted=total_accepted,
        sigma_local=sigma_local,
        sigma_global=sigma_global,
        global_jump_prob=global_jump_prob,
        seed=seed,
    )

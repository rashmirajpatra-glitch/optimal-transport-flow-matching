"""ODE / Euler sampling from a trained velocity field.

A 1-rectified flow defines an ODE dx/dt = v(x, t) from t=0 (source) to t=1 (target).
Integrating with N Euler steps costs N function evaluations (NFE). With N=1 this is
the paper's "one-step" generation.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def euler_sample(model, x0: torch.Tensor, n_steps: int = 1,
                 t_start: float = 0.0, t_end: float = 1.0) -> tuple[torch.Tensor, int]:
    """Euler-integrate dx/dt = v(x,t) from t_start to t_end.

    Returns (x_final, nfe) where nfe = number of model evaluations.

    For n_steps=1 we use the one-step generator x0 -> x0 + v(x0, t_mid)*(t_end-t_start)
    evaluated at the interval midpoint t_mid = (t_start+t_end)/2 (=0.5 for [0,1]), which
    is the standard "one-step" rectified-flow generator.
    """
    nfe = 0
    if n_steps <= 1:
        t = torch.full((x0.shape[0],), 0.5 * (t_start + t_end), device=x0.device)
        v = model(x0, t)
        nfe += 1
        return x0 + v * (t_end - t_start), nfe
    ts = torch.linspace(t_start, t_end, n_steps + 1, device=x0.device)
    x = x0
    dt = (t_end - t_start) / n_steps
    for i in range(n_steps):
        t = ts[i].expand(x.shape[0])
        v = model(x, t)
        nfe += 1
        x = x + v * dt
    return x, nfe


@torch.no_grad()
def sample_trajectories(model, x0: torch.Tensor, n_steps: int = 16,
                        t_start: float = 0.0, t_end: float = 1.0,
                        record_all: bool = False):
    """Integrate and optionally record the full trajectory for straightness metrics.

    Returns (x_final, trajectory, nfe); trajectory is (n_steps+1, N, d) if
    record_all else (2, N, d) with just endpoints.
    """
    nfe = 0
    ts = torch.linspace(t_start, t_end, n_steps + 1, device=x0.device)
    dt = (t_end - t_start) / n_steps
    x = x0
    traj = [x.clone()]
    for i in range(n_steps):
        t = ts[i].expand(x.shape[0])
        v = model(x, t)
        nfe += 1
        x = x + v * dt
        if record_all:
            traj.append(x.clone())
    traj_t = torch.stack(traj if record_all else [traj[0], traj[-1]], dim=0)
    return x, traj_t, nfe

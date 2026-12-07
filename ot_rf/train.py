"""Rectified Flow and Reflow training with pluggable coupling.

Training objective (unchanged across coupling methods), per the paper:
    x_t = (1 - t) x0 + t x1,   dx_t/dt = x1 - x0,
    loss = || v_theta(x_t, t) - (x1 - x0) ||^2  (mean over batch & dims).

Only the pairing (x0[i], x1[pi(i)]) changes with the coupling method.

Reflow (paper Algorithm 1): given a trained model v, generate (x0, x0->v->x1_gen)
pairs by integrating the ODE, then re-train on those pairs. This straightens the
marginal trajectories. We implement the same procedure; for Reflow+OT we apply the
OT coupling to the (x0, x1_gen) pairs, which is consistent because Reflow still
requires a coupling between source samples and the model's generated targets — OT
just chooses a different (lower-cost) coupling of the same two empirical sets.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field

import torch

from .coupling import couple
from .sampling import sample_trajectories


@dataclass
class TrainConfig:
    target: str = "eight_gaussians"
    coupling: str = "random"          # random | exact_ot | sinkhorn
    arch: str = "mlp"                 # mlp | icnn
    hidden_dim: int = 128
    dim: int = 2
    batch_size: int = 256
    steps: int = 5000
    lr: float = 1e-3
    weight_decay: float = 0.0
    seed: int = 0
    device: str = "cpu"
    # OT options
    sinkhorn_eps: float = 0.05
    sinkhorn_iters: int = 100
    ot_on_cpu: bool = True            # run OT assignment on CPU for small problems
    # Phase-8 batch-size-aware coupling: recompute the OT pairing only every
    # `ot_every` steps (amortises OT cost). At ot_every=1 (default) behaviour is
    # identical to plain OT-RF. Valid because a coupling is a per-minibatch pairing
    # choice; reusing a recent pairing on intermediate steps preserves marginals.
    ot_every: int = 1
    ot_max_batch: int = 1024          # above this, exact OT is O(n^3)-slow -> warn/skip
    # checkpointing
    ckpt_dir: str = "checkpoints/exp"
    ckpt_every: int = 1000            # save every N steps (0 disables periodic)
    log_every: int = 500
    # profile label (quick/standard/extended)
    profile: str = "quick"

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)


def _ot_device(x0: torch.Tensor, x1: torch.Tensor, cfg: TrainConfig):
    if cfg.ot_on_cpu and x0.device.type == "cuda":
        return x0.detach().cpu(), x1.detach().cpu()
    return x0.detach(), x1.detach()


class RFTrainer:
    """Trains a velocity field with a chosen coupling; supports resume."""

    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        os.makedirs(cfg.ckpt_dir, exist_ok=True)
        from .models import make_model
        self.model = make_model(cfg.arch, dim=cfg.dim, hidden_dim=cfg.hidden_dim).to(cfg.device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=cfg.steps)
        self.step = 0
        self.best_loss = float("inf")
        self.history: list[dict] = []
        # timing accumulators (seconds)
        self.train_time = 0.0
        self.ot_time = 0.0

    # ---------------- checkpointing ----------------
    def save(self, tag: str = "latest", extra: dict | None = None):
        state = {
            "step": self.step,
            "best_loss": self.best_loss,
            "history": self.history[-200:],
            "train_time": self.train_time,
            "ot_time": self.ot_time,
            "model": self.model.state_dict(),
            "opt": self.opt.state_dict(),
            "sched": self.sched.state_dict(),
            # RNG state for reproducible resume
            "rng_torch": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "cfg": json.loads(self.cfg.to_json()),
            "extra": extra or {},
        }
        path = os.path.join(self.cfg.ckpt_dir, f"ckpt_{tag}.pt")
        tmp = path + ".tmp"
        torch.save(state, tmp)
        os.replace(tmp, path)  # atomic
        return path

    def load(self, tag: str = "latest") -> bool:
        path = os.path.join(self.cfg.ckpt_dir, f"ckpt_{tag}.pt")
        if not os.path.exists(path):
            return False
        state = torch.load(path, map_location=self.cfg.device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(state["opt"])
        self.sched.load_state_dict(state["sched"])
        self.step = state["step"]
        self.best_loss = state["best_loss"]
        self.history = state.get("history", [])
        self.train_time = state.get("train_time", 0.0)
        self.ot_time = state.get("ot_time", 0.0)
        if state.get("rng_torch") is not None:
            torch.set_rng_state(state["rng_torch"].cpu())
        if state.get("rng_cuda") is not None and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state_all(state["rng_cuda"])
            except Exception:
                pass
        return True

    # ---------------- training ----------------
    def train(self, resume: bool = True):
        from .data import get_target, source_gaussian
        target_fn = get_target(self.cfg.target)
        gen = torch.Generator().manual_seed(self.cfg.seed)
        if resume:
            self.load("latest")
        self.model.train()
        t_train_start = time.perf_counter()
        cached_perm = None  # Phase-8: reuse pairing between OT recomputes
        while self.step < self.cfg.steps:
            # sample batch (CPU generator, then move)
            x0 = source_gaussian(self.cfg.batch_size, self.cfg.dim, generator=gen).to(self.cfg.device)
            x1 = target_fn(self.cfg.batch_size, self.cfg.dim, generator=gen).to(self.cfg.device)
            is_ot = self.cfg.coupling in ("exact_ot", "sinkhorn")
            recompute = (not is_ot) or (self.step % max(1, self.cfg.ot_every) == 0) or cached_perm is None
            if is_ot and self.cfg.batch_size > self.cfg.ot_max_batch and self.cfg.coupling == "exact_ot":
                # fall back to sinkhorn for very large batches (exact OT is O(n^3))
                self.cfg.coupling = "sinkhorn"
            if recompute:
                t_ot0 = time.perf_counter()
                xo, xp = _ot_device(x0, x1, self.cfg)
                if is_ot:
                    from .coupling import exact_ot_coupling, sinkhorn_coupling, random_coupling
                    if self.cfg.coupling == "exact_ot":
                        pi = exact_ot_coupling(xo, xp)
                    elif self.cfg.coupling == "sinkhorn":
                        pi = sinkhorn_coupling(xo, xp, eps=self.cfg.sinkhorn_eps,
                                               n_iters=self.cfg.sinkhorn_iters)
                    else:
                        pi = random_coupling(xo, xp)
                    cached_perm = pi
                    x1_paired = x1[pi] if pi.device == x1.device else x1[pi.cpu().to(x1.device)]
                else:
                    _, x1_paired = couple(xo, xp, self.cfg.coupling, generator=None,
                                          eps=self.cfg.sinkhorn_eps, n_iters=self.cfg.sinkhorn_iters)
                if self.cfg.ot_on_cpu and x0.device.type == "cuda":
                    x1_paired = x1_paired.to(self.cfg.device)
                self.ot_time += time.perf_counter() - t_ot0
            else:
                # reuse the previous OT pairing on this step (amortise OT cost)
                pi = cached_perm
                x1_paired = x1[pi] if pi.device == x1.device else x1[pi.cpu().to(x1.device)]

            # 1-RF objective
            t = torch.rand(self.cfg.batch_size, device=self.cfg.device)
            xt = (1 - t[:, None]) * x0 + t[:, None] * x1_paired
            target = x1_paired - x0
            pred = self.model(xt, t)
            loss = ((pred - target) ** 2).mean()

            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            self.sched.step()

            self.step += 1
            lv = float(loss.detach())
            self.best_loss = min(self.best_loss, lv)
            if self.step % max(1, self.cfg.log_every) == 0 or self.step == 1:
                self.history.append({"step": self.step, "loss": lv})
            if self.cfg.ckpt_every and self.step % self.cfg.ckpt_every == 0:
                self.save("latest")
        self.train_time += time.perf_counter() - t_train_start
        self.save("latest")
        self.save("final")
        return self

def build_config(**kwargs) -> TrainConfig:
    return TrainConfig(**kwargs)


@torch.no_grad()
def generate_reflow_pairs(base_ckpt_dir: str, device: str, n: int, dim: int = 2,
                          n_steps: int = 2, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Load a trained base RF and generate (x0, x1_gen) pairs for Reflow."""
    from .data import source_gaussian
    from .models import make_model
    ckpt = torch.load(os.path.join(base_ckpt_dir, "ckpt_final.pt"), map_location=device, weights_only=False)
    mc = ckpt["cfg"]
    model = make_model(mc["arch"], dim=dim, hidden_dim=mc["hidden_dim"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    x0 = source_gaussian(n, dim, generator=gen).to(device)
    x1_gen, _, _ = sample_trajectories(model, x0, n_steps=n_steps, record_all=False)
    # Keep the Reflow dataset on CPU to avoid GPU memory bloat; move per-batch in loop.
    return x0.cpu(), x1_gen.cpu()


def train_reflow(cfg: TrainConfig, base_ckpt_dir: str, n_steps: int = 2,
                 resume: bool = True) -> RFTrainer:
    """Reflow: train a fresh model on (x0, x1_gen) pairs from a base RF, with the
    configured coupling (random => plain Reflow; exact_ot/sinkhorn => Reflow+OT)."""
    from .data import source_gaussian
    self = RFTrainer(cfg)
    gen = torch.Generator().manual_seed(cfg.seed + 4242)
    # Generate the full Reflow dataset ONCE from the base RF (deterministic).
    if resume:
        self.load("latest")
    x0_all, x1_all = generate_reflow_pairs(base_ckpt_dir, cfg.device, cfg.steps * cfg.batch_size,
                                           dim=cfg.dim, n_steps=n_steps, seed=cfg.seed + 4242)
    # If OT coupling: pre-pair the whole dataset once (OT over the full set is too big;
    # we instead pair per mini-batch during training to bound memory — see loop below).
    self.model.train()
    t0 = time.perf_counter()
    use_ot = cfg.coupling in ("exact_ot", "sinkhorn")
    while self.step < cfg.steps:
        s = self.step * cfg.batch_size
        e = s + cfg.batch_size
        x0 = x0_all[s:e].to(cfg.device)
        x1_gen = x1_all[s:e].to(cfg.device)
        if use_ot:
            t_ot0 = time.perf_counter()
            xo, xp = _ot_device(x0, x1_gen, cfg)
            _, x1_paired = couple(xo, xp, cfg.coupling, generator=None,
                                  eps=cfg.sinkhorn_eps, n_iters=cfg.sinkhorn_iters)
            if cfg.ot_on_cpu and x0.device.type == "cuda":
                x1_paired = x1_paired.to(cfg.device)
            self.ot_time += time.perf_counter() - t_ot0
        else:
            x1_paired = x1_gen
        t = torch.rand(cfg.batch_size, device=cfg.device)
        xt = (1 - t[:, None]) * x0 + t[:, None] * x1_paired
        targetv = x1_paired - x0
        pred = self.model(xt, t)
        loss = ((pred - targetv) ** 2).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        self.sched.step()
        self.step += 1
        lv = float(loss.detach())
        self.best_loss = min(self.best_loss, lv)
        if self.step % max(1, cfg.log_every) == 0 or self.step == 1:
            self.history.append({"step": self.step, "loss": lv})
        if cfg.ckpt_every and self.step % cfg.ckpt_every == 0:
            self.save("latest")
    self.train_time += time.perf_counter() - t0
    self.save("latest")
    self.save("final")
    return self

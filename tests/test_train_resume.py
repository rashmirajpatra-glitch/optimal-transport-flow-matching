"""Tests for training, checkpointing, and resume."""

import os

import torch

from ot_rf.train import TrainConfig, RFTrainer


def _tiny_cfg(tmp_path, coupling="random", steps=6):
    return TrainConfig(
        target="two_gaussians", coupling=coupling, arch="mlp", hidden_dim=16,
        batch_size=32, steps=steps, lr=1e-3, seed=0, device="cpu",
        ckpt_dir=str(tmp_path / "ckpt"), ckpt_every=2, log_every=1,
        profile="test",
    )


def test_train_runs_and_saves(tmp_path):
    cfg = _tiny_cfg(tmp_path)
    tr = RFTrainer(cfg).train(resume=False)
    assert tr.step == cfg.steps
    assert os.path.exists(os.path.join(cfg.ckpt_dir, "ckpt_final.pt"))
    assert len(tr.history) > 0


def test_resume_from_checkpoint(tmp_path):
    cfg = _tiny_cfg(tmp_path, steps=6)
    tr = RFTrainer(cfg)
    tr.train(resume=False)
    final_step = tr.step
    # new trainer resumes from latest -> should not redo steps
    tr2 = RFTrainer(cfg)
    loaded = tr2.load("latest")
    assert loaded
    assert tr2.step == final_step


def test_resume_continues_not_restarts(tmp_path):
    cfg = _tiny_cfg(tmp_path, steps=4)
    RFTrainer(cfg).train(resume=False)
    # resume with same cfg (already at 4 steps) -> train() should return immediately
    tr2 = RFTrainer(cfg)
    tr2.train(resume=True)
    assert tr2.step == 4


def test_ot_training_runs(tmp_path):
    for coupling in ("exact_ot", "sinkhorn"):
        cfg = _tiny_cfg(tmp_path / coupling, coupling=coupling, steps=3)
        tr = RFTrainer(cfg).train(resume=False)
        assert tr.step == 3
        assert tr.ot_time >= 0.0
        assert tr.train_time >= 0.0

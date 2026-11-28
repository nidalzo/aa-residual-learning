"""Solver-independent flux supervision. No time integrator enters training."""

import copy
import time
import numpy as np
import pandas as pd
import torch
from .spatial import FluxNetwork


class SharedTrainer:
    def __init__(self, config, spatial, train, validation):
        self.config, self.spatial = config, spatial
        self.train, self.validation = train, validation

    def arrays(self, cases):
        X, Y = [], []
        s = self.spatial
        for case in cases:
            u = torch.tensor(case["u"][::8], dtype=torch.float64)
            nu = torch.full((len(u),), case["nu"], dtype=torch.float64)
            coarse = (
                s.base_advective_flux(u) - nu[:, None] * (torch.roll(u, -1, -1) - u) / self.config.h
            )
            X.append(s.features(u, nu).reshape(-1, 7))
            Y.append((torch.tensor(case["flux"][::8]) - coarse).reshape(-1, 1))
        return torch.cat(X), torch.cat(Y)

    def fit(self, seed):
        c, s = self.config, self.spatial
        start = time.perf_counter()
        torch.manual_seed(seed)
        x, y = self.arrays(self.train)
        xv, yv = self.arrays(self.validation)
        s.set_normalization(x.mean(0), x.std(0).clamp_min(1e-8), y.mean(), y.std().clamp_min(1e-8))
        x = (x - s.x_mean) / s.x_scale
        xv = (xv - s.x_mean) / s.x_scale
        y = (y - s.y_mean) / s.y_scale
        yv = (yv - s.y_mean) / s.y_scale
        model = FluxNetwork()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
        rng = torch.Generator().manual_seed(seed)
        history = []
        best = np.inf
        best_state = None
        best_epoch = 0
        for epoch in range(1, c.pretrain_epochs + 1):
            for ids in torch.randperm(len(x), generator=rng).split(c.pretrain_batch_size):
                optimizer.zero_grad()
                loss = (model(x[ids]) - y[ids]).square().mean()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                tr = (model(x) - y).square().mean().item()
                va = (model(xv) - yv).square().mean().item()
            history.append(
                {"training_seed": seed, "epoch": epoch, "training_loss": tr, "validation_loss": va}
            )
            if va < best:
                best, best_epoch, best_state = va, epoch, copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return (
            model,
            pd.DataFrame(history),
            {
                "training_seed": seed,
                "seconds": time.perf_counter() - start,
                "best_epoch": best_epoch,
                "best_validation_loss": best,
            },
        )

    @staticmethod
    def save(path, model, spatial, config, seed):
        torch.save(
            {
                "model": model.state_dict(),
                "normalization": {
                    k: getattr(spatial, k) for k in ("x_mean", "x_scale", "y_mean", "y_scale")
                },
                "config": config.to_dict(),
                "training_seed": seed,
            },
            path,
        )

    @staticmethod
    def load(path, spatial):
        data = torch.load(path, map_location="cpu", weights_only=True)
        model = FluxNetwork()
        model.load_state_dict(data["model"])
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        spatial.set_normalization(**data["normalization"])
        return model

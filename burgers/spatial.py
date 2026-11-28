"""Conservative Godunov flux, centered diffusion, and one shared neural flux.

The fixed-speed flux is an unlearned ablation. No reconstruction scheme or
local wave-speed control belongs to the final protocol.
"""

import torch
from torch import nn


class FluxNetwork(nn.Module):
    """A 7 -> 32 -> 32 -> 1 MLP; all solvers use identical frozen weights."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(7, 32, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(32, 32, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(32, 1, dtype=torch.float64),
        )

    def forward(self, z):
        return self.layers(z)


class SpatialOperator:
    def __init__(self, config, flux="godunov"):
        if flux not in ("godunov", "fixed_rusanov"):
            raise ValueError(flux)
        self.config, self.flux = config, flux
        n = config.num_cells
        self.cell_index = (torch.arange(n)[:, None] + torch.arange(-2, 4)) % n
        self.eye = torch.eye(n, dtype=torch.float64)
        self.diffusion_matrix = (
            torch.roll(self.eye, 1, 1) - 2 * self.eye + torch.roll(self.eye, -1, 1)
        ) / config.h**2
        self.sin_squared = (
            torch.sin(torch.pi * torch.arange(n // 2 + 1, dtype=torch.float64) / n) ** 2
        )
        self.x_mean = self.x_scale = self.y_mean = self.y_scale = None

    @staticmethod
    def count(counter, key):
        if counter is not None:
            counter[key] += 1

    def set_normalization(self, x_mean, x_scale, y_mean, y_scale):
        self.x_mean, self.x_scale, self.y_mean, self.y_scale = x_mean, x_scale, y_mean, y_scale

    def features(self, u, nu):
        return torch.cat(
            (u[:, self.cell_index], torch.log(nu)[:, None, None].expand(-1, u.shape[1], 1)), dim=-1
        )

    def flux_and_partials(self, u):
        """Flux and its left/right partial derivatives, away from branch switches.

        Godunov's flux is min f on a rarefaction interval and max f on a shock
        interval. For f(u)=u^2/2 this gives the exact scalar Riemann flux.
        At a stationary shock the flux is continuous but its Jacobian is not
        unique. Newton uses the indicated one-sided branch; audits avoid ties.
        """
        left, right = u, torch.roll(u, -1, -1)
        if self.flux == "fixed_rusanov":
            a = self.config.fixed_speed
            return (
                0.25 * (left**2 + right**2) - 0.5 * a * (right - left),
                0.5 * left + 0.5 * a,
                0.5 * right - 0.5 * a,
            )
        rare = left <= right
        take_left = torch.where(rare, left >= 0, left + right >= 0)
        take_right = torch.where(rare, (right <= 0) & ~take_left, ~take_left)
        zero = torch.zeros_like(left)
        flux = torch.where(take_left, 0.5 * left**2, torch.where(take_right, 0.5 * right**2, zero))
        return flux, torch.where(take_left, left, zero), torch.where(take_right, right, zero)

    def base_advective_flux(self, u):
        return self.flux_and_partials(u)[0]

    def diffusion(self, u, nu):
        return (
            nu[:, None] * (torch.roll(u, -1, -1) - 2 * u + torch.roll(u, 1, -1)) / self.config.h**2
        )

    def learned_flux(self, u, nu, model):
        if self.x_mean is None:
            raise RuntimeError("Training normalization has not been fitted.")
        z = (self.features(u, nu) - self.x_mean) / self.x_scale
        return self.y_mean + self.y_scale * model(z).squeeze(-1)

    def rate(self, u, nu, model=None, include_diffusion=True, counter=None):
        self.count(counter, "rhs")
        flux = self.base_advective_flux(u)
        if model is not None:
            self.count(counter, "network")
            flux = flux + self.learned_flux(u, nu, model)
        value = -(flux - torch.roll(flux, 1, -1)) / self.config.h
        return value + self.diffusion(u, nu) if include_diffusion else value

    def rate_and_jacobian(self, u, nu, model=None, counter=None):
        self.count(counter, "rhs")
        n, batch = self.config.num_cells, len(u)
        rows = torch.arange(n)
        flux, jleft, jright = self.flux_and_partials(u)
        jf = torch.zeros(batch, n, n, dtype=u.dtype)
        jf[:, rows, rows] = jleft
        jf[:, rows, (rows + 1) % n] = jright
        if model is not None:
            self.count(counter, "network")
            z = (self.features(u, nu) - self.x_mean) / self.x_scale
            layers = model.layers
            h1 = torch.tanh(layers[0](z))
            h2 = torch.tanh(layers[2](h1))
            flux = flux + self.y_mean + self.y_scale * layers[4](h2).squeeze(-1)
            derivative = (layers[4].weight.squeeze(0) * (1 - h2**2)) @ layers[2].weight
            derivative = (
                ((derivative * (1 - h1**2)) @ layers[0].weight) * self.y_scale / self.x_scale
            )
            jf.scatter_add_(2, self.cell_index[None].expand(batch, -1, -1), derivative[..., :6])
        rate = -(flux - torch.roll(flux, 1, -1)) / self.config.h + self.diffusion(u, nu)
        jac = (
            -(jf - torch.roll(jf, 1, -2)) / self.config.h
            + nu[:, None, None] * self.diffusion_matrix
        )
        return rate, jac

    def solve_diffusion(self, b, nu, dt, counter=None):
        self.count(counter, "linear_solves")
        denom = 1 + 4 * nu[:, None] * dt / self.config.h**2 * self.sin_squared
        return torch.fft.irfft(torch.fft.rfft(b, dim=-1) / denom, n=b.shape[-1], dim=-1)

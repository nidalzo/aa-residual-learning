"""Conservative finite-volume spatial operator and learned flux correction."""
import torch
from torch import nn


class FluxNetwork(nn.Module):
    """7 -> 32 -> 32 -> 1 MLP. Inputs/outputs are normalized by the caller."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(7, 32, dtype=torch.float64), nn.Tanh(),
            nn.Linear(32, 32, dtype=torch.float64), nn.Tanh(),
            nn.Linear(32, 1, dtype=torch.float64),
        )

    def forward(self, normalized_features):
        return self.layers(normalized_features)


class SpatialOperator:
    """Rusanov transport, centered diffusion, and optional learned correction."""
    def __init__(self, config):
        self.config = config
        n = config.num_cells
        self.cell_index = (torch.arange(n)[:, None] + torch.arange(-2, 4)) % n
        self.eye = torch.eye(n, dtype=torch.float64)
        self.diffusion_matrix = (torch.roll(self.eye, 1, 1)-2*self.eye
                                 + torch.roll(self.eye, -1, 1))/config.h**2
        self.sin_squared = torch.sin(torch.pi*torch.arange(n//2+1, dtype=torch.float64)/n)**2
        # Set after fitting normalization on the training split only.
        self.x_mean = self.x_scale = self.y_mean = self.y_scale = None

    def set_normalization(self, x_mean, x_scale, y_mean, y_scale):
        self.x_mean, self.x_scale = x_mean, x_scale
        self.y_mean, self.y_scale = y_mean, y_scale

    @staticmethod
    def _count(counter, name):
        if counter is not None:
            counter[name] += 1

    def features(self, u, nu):
        """Each interface gets six neighboring cell averages and log(viscosity)."""
        stencil = u[:, self.cell_index]
        log_nu = torch.log(nu).reshape(-1, 1, 1).expand(u.shape[0], self.config.num_cells, 1)
        return torch.cat([stencil, log_nu], dim=-1)

    def base_advective_flux(self, u):
        right = torch.roll(u, -1, dims=-1)
        return .25*(u**2+right**2)-.5*self.config.rusanov_speed*(right-u)

    def muscl_flux(self, u):
        """Untrained minmod reconstruction used as a classical control."""
        dl, dr = u-torch.roll(u, 1, -1), torch.roll(u, -1, -1)-u
        slope = torch.where(dl*dr > 0, torch.sign(dl)*torch.minimum(abs(dl), abs(dr)), 0.)
        left = u+.5*slope
        right = torch.roll(u-.5*slope, -1, -1)
        return .25*(left**2+right**2)-.5*self.config.rusanov_speed*(right-left)

    def diffusion(self, u, nu):
        return nu[:, None]*(torch.roll(u, -1, -1)-2*u+torch.roll(u, 1, -1))/self.config.h**2

    def learned_flux(self, u, nu, model):
        if self.x_mean is None:
            raise RuntimeError('Set training normalization before using a learned flux.')
        z = (self.features(u, nu)-self.x_mean)/self.x_scale
        return self.y_mean + self.y_scale*model(z).squeeze(-1)

    def rate(self, u, nu, model=None, include_diffusion=True, counter=None, classical=False):
        self._count(counter, 'rhs')
        flux = self.muscl_flux(u) if classical else self.base_advective_flux(u)
        if model is not None:
            self._count(counter, 'network')
            flux = flux + self.learned_flux(u, nu, model)
        value = -(flux-torch.roll(flux, 1, -1))/self.config.h
        return value+self.diffusion(u, nu) if include_diffusion else value

    def rate_and_jacobian(self, u, nu, model=None, counter=None):
        """Analytic derivatives of Rusanov flux and the MLP for implicit Newton steps."""
        self._count(counter, 'rhs')
        n, batch = self.config.num_cells, len(u)
        rows = torch.arange(n)
        right = torch.roll(u, -1, -1)
        flux = self.base_advective_flux(u)
        jflux = torch.zeros(batch, n, n, dtype=u.dtype, device=u.device)
        jflux[:, rows, rows] = .5*u+.5*self.config.rusanov_speed
        jflux[:, rows, (rows+1) % n] = .5*right-.5*self.config.rusanov_speed
        if model is not None:
            self._count(counter, 'network')
            z = (self.features(u, nu)-self.x_mean)/self.x_scale
            layers = model.layers
            hidden1 = torch.tanh(layers[0](z))
            hidden2 = torch.tanh(layers[2](hidden1))
            flux = flux+self.y_mean+self.y_scale*layers[4](hidden2).squeeze(-1)
            # Apply the chain rule through both tanh layers.
            dr_dx = (layers[4].weight.squeeze(0)*(1-hidden2**2)) @ layers[2].weight
            dr_dx = ((dr_dx*(1-hidden1**2)) @ layers[0].weight)*self.y_scale/self.x_scale
            jflux.scatter_add_(2, self.cell_index[None].expand(batch, -1, -1), dr_dx[..., :6])
        value = -(flux-torch.roll(flux, 1, -1))/self.config.h + self.diffusion(u, nu)
        jac = -(jflux-torch.roll(jflux, 1, -2))/self.config.h + nu[:, None, None]*self.diffusion_matrix
        return value, jac

    def solve_diffusion(self, b, nu, dt, counter=None):
        """Invert periodic constant-coefficient diffusion with an FFT."""
        self._count(counter, 'linear_solves')
        denom = 1+4*nu[:, None]*dt/self.config.h**2*self.sin_squared
        return torch.fft.irfft(torch.fft.rfft(b, dim=-1)/denom, n=self.config.num_cells, dim=-1)

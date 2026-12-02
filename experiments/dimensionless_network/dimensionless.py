"""Scale-equivariant ("dimensionless") learned flux for the viscous Burgers equation.

Why a dimensionless network
---------------------------
On a fixed grid of spacing h, the map

    (u, nu, t)  ->  (a u, a nu, t / a),        a > 0,

sends exact solutions of  u_t + (u^2 / 2)_x = nu u_xx  to exact solutions. The
exact face flux u^2/2 - nu u_x then scales by a^2, and so do the two parts of the
coarse flux: the Godunov flux (its upwind choice depends only on signs) and the
centred diffusion flux nu (u_{i+1} - u_i) / h. The closure target that the network
learns, exact face flux minus coarse face flux, therefore obeys exactly

    y(a s, a nu) = a^2 y(s, nu),        s = the six-cell stencil of one face.

The main study's network sees the raw stencil and log(nu), so it has to learn this
dependence from three viscosities and cannot extrapolate it. Here the network is
written as

    y = U^2 g( s / U ,  log(U h / nu) ),        U = max_j |s_j|,

which has the symmetry exactly, whatever the network g learns: g sees only the
stencil's shape (entries in [-1, 1]) and the local cell Reynolds number U h / nu.
Data from different viscosities then share one input space, so a viscosity whose
Reynolds numbers lie inside the training range is an interpolation.

Loss weighting is a separate choice (see `training_arrays`):
  * "physical": squared error of the flux itself, as in the main study. The weight
    U^4 makes  sum U^4 (g_pred - g)^2  equal to  sum (y_pred - y)^2.
  * "balanced": squared error of g. Every face counts by its relative error, so
    strong gradients, low viscosity and early times no longer dominate the loss.
"""

import copy
import time
import numpy as np
import torch
from burgers.spatial import FluxNetwork, SpatialOperator

# Floor on the local scale U. A stencil this flat has a correction of order U^2,
# i.e. essentially zero, so the floor only avoids dividing by zero.
EPS = 1e-12


def dimensionless_inputs(stencil, nu, h):
    """Network inputs [s / U, log(U h / nu)] and the local scale U.

    stencil: (..., 6) cell averages u_{i-2}, ..., u_{i+3} around face i + 1/2.
    nu:      viscosity, broadcastable to stencil.shape[:-1].
    """
    U = stencil.abs().amax(dim=-1).clamp_min(EPS)  # homogeneous of degree one in s
    shape = stencil / U.unsqueeze(-1)  # invariant under s -> a s
    log_reynolds = torch.log(U * h / nu)  # invariant under (s, nu) -> (a s, a nu)
    return torch.cat((shape, log_reynolds.unsqueeze(-1)), dim=-1), U


def local_reynolds(stencil, nu, h):
    """Local cell Reynolds number U h / nu of each face (for diagnostics)."""
    return stencil.abs().amax(dim=-1) * h / nu


class DimensionlessOperator(SpatialOperator):
    """The main study's spatial operator with the dimensionless learned flux.

    Only `learned_flux` differs, so `rate` (and with it the explicit and
    semi-implicit integrators) works unchanged. Backward Euler needs the network's
    Jacobian, which this experiment does not provide.
    """

    def learned_flux(self, u, nu, model):
        z, U = dimensionless_inputs(u[:, self.cell_index], nu[:, None], self.config.h)
        g = self.y_mean + self.y_scale * model((z - self.x_mean) / self.x_scale).squeeze(-1)
        return U.square() * g

    def rate_and_jacobian(self, *args, **kwargs):
        raise NotImplementedError("Implicit integration is not part of this experiment.")


def face_samples(cases, operator):
    """Stencils, viscosities and closure targets at every face, as in the main study.

    Every 8th stored state (0.01 time units apart) of every case is used. The target
    is the exact face flux of the resolved reference minus the coarse flux
    (Godunov advection plus centred diffusion) evaluated on the exact cell averages.
    """
    stencils, viscosities, targets = [], [], []
    h = operator.config.h
    for case in cases:
        u = torch.tensor(case["u"][::8])
        nu = torch.full((len(u),), case["nu"])
        coarse = operator.base_advective_flux(u) - nu[:, None] * (torch.roll(u, -1, -1) - u) / h
        stencils.append(u[:, operator.cell_index].reshape(-1, 6))
        viscosities.append(nu.repeat_interleave(u.shape[1]))
        targets.append((torch.tensor(case["flux"][::8]) - coarse).reshape(-1))
    return torch.cat(stencils), torch.cat(viscosities), torch.cat(targets)


def training_arrays(formulation, stencils, viscosities, targets, h):
    """Inputs, training target and per-sample loss weight for one formulation."""
    if formulation == "dimensional":
        # The main study's inputs: raw stencil and log(nu); target = flux closure.
        inputs = torch.cat((stencils, torch.log(viscosities)[:, None]), dim=1)
        return inputs, targets, torch.ones_like(targets)
    inputs, U = dimensionless_inputs(stencils, viscosities, h)
    g = targets / U.square()  # dimensionless closure
    if formulation == "dimensionless_physical":
        return inputs, g, U**4  # same loss as the flux error itself
    if formulation == "dimensionless_balanced":
        return inputs, g, torch.ones_like(g)  # every face weighted by relative error
    raise ValueError(formulation)


def fit(formulation, operator, train, validation, config, seed):
    """Train one network; same optimizer, budget and epoch selection as the main study.

    train, validation: (stencils, viscosities, targets) from `face_samples`.
    The input and output standardization is fitted on the training samples and stored
    on `operator`, which is then ready for evaluation and rollouts.
    Returns the network at the epoch with the lowest validation loss, and a summary.
    """
    start = time.perf_counter()
    x, t, w = training_arrays(formulation, *train, config.h)
    xv, tv, wv = training_arrays(formulation, *validation, config.h)
    operator.set_normalization(
        x.mean(0), x.std(0).clamp_min(1e-8), t.mean(), t.std().clamp_min(1e-8)
    )
    x, xv = (x - operator.x_mean) / operator.x_scale, (xv - operator.x_mean) / operator.x_scale
    t, tv = (t - operator.y_mean) / operator.y_scale, (tv - operator.y_mean) / operator.y_scale
    w, wv = w / w.mean(), wv / wv.mean()  # weights of mean one: same loss scale for every arm

    torch.manual_seed(seed)
    model = FluxNetwork()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    order = torch.Generator().manual_seed(seed)
    best_loss, best_epoch, best_state = np.inf, 0, None
    for epoch in range(1, config.pretrain_epochs + 1):
        for ids in torch.randperm(len(x), generator=order).split(config.pretrain_batch_size):
            optimizer.zero_grad()
            loss = (w[ids] * (model(x[ids]).squeeze(-1) - t[ids]).square()).mean()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            validation_loss = (wv * (model(xv).squeeze(-1) - tv).square()).mean().item()
        if validation_loss < best_loss:
            best_loss, best_epoch, best_state = (
                validation_loss,
                epoch,
                copy.deepcopy(model.state_dict()),
            )
    model.load_state_dict(best_state)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    summary = {
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "seconds": time.perf_counter() - start,
    }
    return model, summary

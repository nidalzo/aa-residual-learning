"""Function definitions for the learned-flux study of the viscous Burgers equation.

    u_t + (u^2 / 2)_x = nu * u_xx   on the periodic unit interval, 32 finite-volume cells.

A coarse Godunov scheme is corrected by a small neural network that predicts the error
of its face fluxes. The network works in dimensionless variables, so it respects the
exact scaling symmetry of the equation. run_experiments.py calls these functions; this
file only defines them.

Sections
    1. Settings
    2. Initial profiles and the resolved reference solution
    3. The coarse scheme: Godunov flux, diffusion and the learned correction
    4. Time integrators: explicit Euler, semi-implicit Euler, backward Euler
    5. Training data and network training
    6. Stability screen and time-step selection
    7. Statistics
    8. Plots and the Excel export
"""

from dataclasses import dataclass
from pathlib import Path
import copy
import time

import numpy as np
import pandas as pd
import torch
from scipy import stats

torch.set_default_dtype(torch.float64)
SOLVERS = ("Explicit", "Semi-implicit", "Backward Euler")


# ---------------------------------------------------------------------------
# 1. Settings
# ---------------------------------------------------------------------------
@dataclass
class Settings:
    """Every number that defines the study. The defaults are the full study."""

    n_cells: int = 32  # coarse finite-volume cells on [0, 1)
    reference_modes: int = 512  # Fourier modes of the resolved reference
    reference_dt: float = 3.125e-4  # time step of the reference solver
    sample_dt: float = 1.25e-3  # spacing of stored reference states
    output_dt: float = 0.04  # errors are measured every 0.04
    final_time: float = 0.32
    viscosities: tuple = (0.005, 0.02, 0.12)
    held_out_nu: float = 0.02  # left out of training in the held-out test

    # Initial profiles are drawn from a random generator; each split uses its own seeds.
    train_profiles: tuple = tuple(range(0, 32))
    validation_profiles: tuple = tuple(range(100, 116))
    test_profiles: tuple = tuple(range(2000, 2128))

    # Network training (one network per training seed).
    training_seeds: tuple = tuple(range(314, 324))
    training_state_spacing: float = 0.01  # training uses reference states 0.01 apart
    epochs: int = 600
    batch_size: int = 2048
    learning_rate: float = 3e-3

    # Time-step selection. Candidate steps divide the output interval 0.04.
    step_divisors: tuple = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64)
    error_target: float = 0.10  # relative error allowed over the 8 output times
    noise_level: float = 1e-3  # stability screen: 0.1% initial noise ...
    noise_gain_limit: float = 10.0  # ... may grow at most 10 times
    noise_seed: int = 50_000

    bootstrap_samples: int = 10_000
    statistics_seed: int = 20_261_202

    @property
    def h(self):
        return 1.0 / self.n_cells

    @property
    def candidate_steps(self):
        """Candidate time steps, smallest first."""
        return sorted(self.output_dt / m for m in self.step_divisors)


def quick_settings():
    """A small version of the study that runs in a few minutes, for checking the code."""
    return Settings(
        train_profiles=tuple(range(0, 8)),
        validation_profiles=tuple(range(100, 104)),
        test_profiles=tuple(range(2000, 2008)),
        training_seeds=(314, 315),
        epochs=20,
        step_divisors=(1, 2, 4, 8, 16),
        bootstrap_samples=500,
    )


# ---------------------------------------------------------------------------
# 2. Initial profiles and the resolved reference solution
# ---------------------------------------------------------------------------
def initial_profile(seed, x):
    """Smooth random periodic profile: four Fourier modes, peak 0.65-1, small mean.

    The modes decay like 1/k^1.3. The profile is scaled by its maximum on a fine grid,
    so the same continuous function is used at every resolution.
    """
    rng = np.random.default_rng(seed)
    k = np.arange(1, 5)
    a = rng.normal(size=4) / k**1.3
    b = rng.normal(size=4) / k**1.3
    amplitude, mean = rng.uniform(0.65, 1.0), rng.uniform(-0.08, 0.08)

    def shape(points):
        phase = 2 * np.pi * k[:, None] * points[None, :]
        return (a[:, None] * np.sin(phase) + b[:, None] * np.cos(phase)).sum(axis=0)

    peak = np.abs(shape(np.arange(8192) / 8192)).max()
    return mean + amplitude * shape(np.asarray(x)) / peak


def reference_solution(seed, nu, s, n_modes=None, dt=None):
    """Resolved solution, returned as exact coarse cell averages and exact face fluxes.

    Fourier pseudo-spectral method with 2/3 dealiasing; the stiff diffusion term is
    integrated exactly by ETDRK4 (Kassam and Trefethen, 2005), whose coefficients are
    evaluated with a 32-point contour integral. States are stored every sample_dt.

    Returns u[t, i]    = average of the solution over coarse cell i, and
            flux[t, i] = exact flux u^2/2 - nu u_x at the right face of cell i.
    """
    n = s.reference_modes if n_modes is None else n_modes
    dt = s.reference_dt if dt is None else dt
    k = 2 * np.pi * np.fft.fftfreq(n, d=1.0 / n)
    keep = np.abs(np.fft.fftfreq(n) * n) < n / 3  # 2/3 dealiasing
    linear = -nu * k**2
    E, E2 = np.exp(dt * linear), np.exp(dt * linear / 2)
    z = dt * linear[:, None] + np.exp(1j * np.pi * (np.arange(32) + 0.5) / 32)[None, :]
    Q = dt * np.real(np.mean((np.exp(z / 2) - 1) / z, axis=1))
    f1 = dt * np.real(np.mean((-4 - z + np.exp(z) * (4 - 3 * z + z * z)) / z**3, axis=1))
    f2 = dt * np.real(np.mean((2 + z + np.exp(z) * (-2 + z)) / z**3, axis=1))
    f3 = dt * np.real(np.mean((-4 - 3 * z - z * z + np.exp(z) * (4 - z)) / z**3, axis=1))

    def nonlinear(v):  # Fourier transform of -(u^2/2)_x
        return -0.5j * k * np.fft.fft(np.fft.ifft(v).real ** 2) * keep

    fine_width = 1.0 / n
    exact_cell_integral = np.sinc(k * fine_width / (2 * np.pi)) * np.exp(1j * k * fine_width / 2)
    faces = ((np.arange(s.n_cells) + 1) * (n // s.n_cells)) % n  # coarse faces on the fine grid

    averages, fluxes = [], []

    def store(v):
        fine_averages = np.fft.ifft(v * exact_cell_integral).real
        averages.append(fine_averages.reshape(s.n_cells, -1).mean(axis=1))
        u = np.fft.ifft(v).real
        flux = np.fft.ifft(0.5 * np.fft.fft(u**2) * keep - nu * 1j * k * v).real
        fluxes.append(flux[faces])

    v = np.fft.fft(initial_profile(seed, np.arange(n) / n)) * keep
    store(v)
    store_every = round(s.sample_dt / dt)
    for step in range(1, round(s.final_time / dt) + 1):
        Nv = nonlinear(v)
        a = E2 * v + Q * Nv
        Na = nonlinear(a)
        b = E2 * v + Q * Na
        Nb = nonlinear(b)
        c = E2 * a + Q * (2 * Nb - Nv)
        Nc = nonlinear(c)
        v = (E * v + f1 * Nv + 2 * f2 * (Na + Nb) + f3 * Nc) * keep
        if step % store_every == 0:
            store(v)
    return {"u": np.array(averages), "flux": np.array(fluxes)}


def load_case(seed, nu, s, cache_folder):
    """Reference solution for one profile and viscosity, cached on disk after the first call."""
    path = Path(cache_folder) / f"profile{seed}_nu{nu:g}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **reference_solution(seed, nu, s))
    with np.load(path) as data:
        return {"seed": seed, "nu": nu, "u": data["u"], "flux": data["flux"]}


def output_states(case, s):
    """Reference cell averages at the output times t = 0, 0.04, ..., 0.32."""
    return case["u"][:: round(s.output_dt / s.sample_dt)]


# ---------------------------------------------------------------------------
# 3. The coarse scheme: Godunov flux, diffusion and the learned correction
# ---------------------------------------------------------------------------
def godunov_flux(ul, ur):
    """Exact Godunov flux of f(u) = u^2/2 between left state ul and right state ur."""
    fl, fr = 0.5 * ul**2, 0.5 * ur**2
    shock = torch.where(ul + ur >= 0, fl, fr)
    rarefaction = torch.where(ul >= 0, fl, torch.where(ur <= 0, fr, torch.zeros_like(fl)))
    return torch.where(ul > ur, shock, rarefaction)


def godunov_derivatives(ul, ur):
    """Derivatives of the Godunov flux with respect to ul and ur (used by backward Euler)."""
    zero = torch.zeros_like(ul)
    shock_left = ul + ur >= 0
    d_left_shock, d_right_shock = torch.where(shock_left, ul, zero), torch.where(shock_left, zero, ur)
    d_left_rare = torch.where(ul >= 0, ul, zero)  # sonic point: both derivatives are zero
    d_right_rare = torch.where((ul < 0) & (ur <= 0), ur, zero)
    is_shock = ul > ur
    return (
        torch.where(is_shock, d_left_shock, d_left_rare),
        torch.where(is_shock, d_right_shock, d_right_rare),
    )


def stencils(u):
    """Six cells around every face: for face i+1/2 the cells i-2, ..., i+3 (periodic)."""
    n = u.shape[-1]
    index = (torch.arange(n)[:, None] + torch.arange(-2, 4)[None, :]) % n
    return u[..., index]


class FluxNetwork(torch.nn.Module):
    """Multilayer perceptron 7 -> 32 -> 32 -> 1 with tanh activations (1,345 parameters)."""

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(7, 32), torch.nn.Tanh(),
            torch.nn.Linear(32, 32), torch.nn.Tanh(),
            torch.nn.Linear(32, 1),
        )  # fmt: skip

    def forward(self, z):
        return self.layers(z)


def network_inputs(kind, stencil, nu, h):
    """Network inputs and output scale for one formulation.

    "raw":           inputs (six cell values, log nu); the output is the flux correction.
    "dimensionless": inputs (six cell values / U, log of the cell Reynolds number U h / nu),
                     with U = largest |cell value| in the stencil; the output is multiplied
                     by U^2. Scaling u and nu by the same factor a scales the correction by
                     a^2, exactly as for the true flux error, whatever the network learns.
    """
    if kind == "raw":
        return torch.cat([stencil, torch.log(nu)[..., None]], dim=-1), torch.ones_like(nu)
    U = stencil.abs().amax(dim=-1).clamp_min(1e-12)
    inputs = torch.cat([stencil / U[..., None], torch.log(U * h / nu)[..., None]], dim=-1)
    return inputs, U**2


class LearnedCorrection:
    """A trained network with its normalization: the flux correction at every face."""

    def __init__(self, kind, model, x_mean, x_std, y_mean, y_std, h):
        self.kind, self.model, self.h = kind, model, h
        self.x_mean, self.x_std, self.y_mean, self.y_std = x_mean, x_std, y_mean, y_std

    def __call__(self, stencil, nu):
        """Correction for stencils of shape (..., 6) and viscosities of shape (...)."""
        inputs, scale = network_inputs(self.kind, stencil, nu, self.h)
        output = self.model((inputs - self.x_mean) / self.x_std)[..., 0]
        return scale * (self.y_mean + self.y_std * output)

    def stencil_derivative(self, stencil, nu):
        """d(correction)/d(stencil) for every face, by automatic differentiation."""
        batch, n, _ = stencil.shape
        one_face = torch.func.grad(lambda cells, viscosity: self(cells, viscosity))
        flat = torch.func.vmap(one_face)(stencil.reshape(-1, 6), nu.reshape(-1))
        return flat.reshape(batch, n, 6)

    def state(self):
        """Everything needed to rebuild the correction later (for saving)."""
        return {"kind": self.kind, "model": self.model.state_dict(), "x_mean": self.x_mean,
                "x_std": self.x_std, "y_mean": self.y_mean, "y_std": self.y_std, "h": self.h}  # fmt: skip


def rebuild_correction(state):
    model = FluxNetwork()
    model.load_state_dict(state["model"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    keys = ("x_mean", "x_std", "y_mean", "y_std", "h")
    return LearnedCorrection(state["kind"], model, *(state[key] for key in keys))


def face_fluxes(u, nu, s, correction=None, diffusion=True):
    """Numerical flux at every right face: Godunov + centred diffusion + learned correction.

    u has shape (batch, cells); nu has shape (batch,).
    """
    right = torch.roll(u, -1, dims=-1)
    flux = godunov_flux(u, right)
    if diffusion:
        flux = flux - nu[:, None] * (right - u) / s.h
    if correction is not None:
        flux = flux + correction(stencils(u), nu[:, None].expand_as(u))
    return flux


def rate(u, nu, s, correction=None, diffusion=True):
    """du/dt of the finite-volume scheme: minus the flux difference across each cell."""
    flux = face_fluxes(u, nu, s, correction, diffusion)
    return -(flux - torch.roll(flux, 1, dims=-1)) / s.h


def rate_jacobian(u, nu, s, correction=None, diffusion=True):
    """Jacobian d(rate_i)/d(u_j), shape (batch, cells, cells)."""
    batch, n = u.shape
    rows = torch.arange(n)
    right = (rows + 1) % n
    # dF[b, i, j] = d(flux at face i+1/2) / d(u_j)
    dF = torch.zeros(batch, n, n)
    d_left, d_right = godunov_derivatives(u, torch.roll(u, -1, dims=-1))
    dF[:, rows, rows] += d_left
    dF[:, rows, right] += d_right
    if diffusion:
        dF[:, rows, rows] += nu[:, None] / s.h
        dF[:, rows, right] -= nu[:, None] / s.h
    if correction is not None:
        d_net = correction.stencil_derivative(stencils(u), nu[:, None].expand_as(u))
        for k, offset in enumerate(range(-2, 4)):
            dF[:, rows, (rows + offset) % n] += d_net[:, :, k]
    return -(dF - torch.roll(dF, 1, dims=1)) / s.h


# ---------------------------------------------------------------------------
# 4. Time integrators
# ---------------------------------------------------------------------------
def explicit_step(u, nu, dt, s, correction=None):
    """Explicit (forward) Euler for the whole right-hand side."""
    return u + dt * rate(u, nu, s, correction)


def implicit_diffusion_solve(b, nu, dt, s):
    """Solve (I - dt nu D2) u = b, with D2 the periodic three-point Laplacian, by FFT."""
    n = b.shape[-1]
    sin2 = torch.sin(torch.pi * torch.arange(n // 2 + 1) / n) ** 2
    denominator = 1 + 4 * nu[:, None] * dt / s.h**2 * sin2
    return torch.fft.irfft(torch.fft.rfft(b, dim=-1) / denominator, n=n, dim=-1)


def semi_implicit_step(u, nu, dt, s, correction=None):
    """Advection and learned correction explicit, diffusion implicit."""
    explicit_part = u + dt * rate(u, nu, s, correction, diffusion=False)
    return implicit_diffusion_solve(explicit_part, nu, dt, s)


def backward_euler_step(u, nu, dt, s, correction=None, max_iterations=30):
    """Backward Euler: solve v - u - dt * rate(v) = 0 by Newton's method.

    Each Newton step is damped (halved up to 13 times) until the residual decreases.
    Returns the new state, which rows converged, and the Newton iterations per row.
    """
    v = u.clone()
    tolerance = 1e-11 * (1 + u.abs().amax(dim=1))
    residual = v - u - dt * rate(v, nu, s, correction)
    iterations = torch.zeros(len(u))
    stuck = torch.zeros(len(u), dtype=torch.bool)
    identity = torch.eye(u.shape[1])
    for _ in range(max_iterations):
        size = residual.abs().amax(dim=1)
        active = (size > tolerance) & ~stuck
        if not active.any():
            break
        ua, va, ra, na = u[active], v[active], residual[active], nu[active]
        matrix = identity - dt * rate_jacobian(va, na, s, correction)
        direction = torch.linalg.solve(matrix, -ra.unsqueeze(-1)).squeeze(-1)
        accepted = torch.zeros(len(va), dtype=torch.bool)
        new_v, new_r = va.clone(), ra.clone()
        for k in range(14):
            damping = 0.5**k
            trial = va + damping * direction
            trial_residual = trial - ua - dt * rate(trial, na, s, correction)
            limit = (1 - 1e-4 * damping) * size[active] + tolerance[active]
            good = ~accepted & (trial_residual.abs().amax(dim=1) <= limit)
            new_v[good], new_r[good] = trial[good], trial_residual[good]
            accepted |= good
            if accepted.all():
                break
        v[active], residual[active] = new_v, new_r
        iterations[active] += 1
        stuck[active.nonzero().squeeze(1)[~accepted]] = True
    converged = residual.abs().amax(dim=1) <= tolerance
    return v, converged, iterations


def run_solver(u0, nu, dt, solver, s, correction=None):
    """Integrate a batch of initial states to the final time with a fixed step dt.

    Returns
        states:  array (batch, 9, cells) at the output times 0, 0.04, ..., 0.32
        ok:      True where the run completed (finite, |u| <= 5, Newton converged)
        newton:  total Newton iterations per run (zero for the other solvers)
    A failed row is frozen at zero so that it cannot produce overflow; it is reported
    through ok and never counted as accurate.
    """
    steps, every = round(s.final_time / dt), round(s.output_dt / dt)
    if not (np.isclose(steps * dt, s.final_time) and np.isclose(every * dt, s.output_dt)):
        raise ValueError("The step must divide the output interval.")
    u = torch.as_tensor(u0, dtype=torch.float64).clone()
    nu = torch.as_tensor(nu, dtype=torch.float64)
    ok = torch.ones(len(u), dtype=torch.bool)
    newton = torch.zeros(len(u))
    states = [u.clone()]
    with torch.no_grad():
        for step in range(1, steps + 1):
            if solver == "Explicit":
                u = explicit_step(u, nu, dt, s, correction)
            elif solver == "Semi-implicit":
                u = semi_implicit_step(u, nu, dt, s, correction)
            else:
                u, converged, iterations = backward_euler_step(u, nu, dt, s, correction)
                ok &= converged
                newton += iterations
            ok &= torch.isfinite(u).all(dim=1) & (u.abs().amax(dim=1) <= 5)
            u = torch.where(ok[:, None], u, torch.zeros_like(u))
            if step % every == 0:
                states.append(u.clone())
    return torch.stack(states, dim=1).numpy(), ok.numpy(), newton.numpy()


def relative_errors(states, reference):
    """Relative error over the 8 output times after t = 0, one number per run."""
    difference = states[:, 1:] - reference[:, 1:]
    return np.linalg.norm(difference, axis=(1, 2)) / np.linalg.norm(reference[:, 1:], axis=(1, 2))


def step_matrix(u, nu, dt, solver, s, correction=None):
    """Jacobian of one time step u_n -> u_{n+1}, linearised at the state u."""
    n = u.shape[1]
    identity = torch.eye(n)
    if solver == "Explicit":
        return identity + dt * rate_jacobian(u, nu, s, correction)
    if solver == "Backward Euler":
        return torch.linalg.inv(identity - dt * rate_jacobian(u, nu, s, correction))
    laplacian = (torch.roll(identity, 1, 0) - 2 * identity + torch.roll(identity, -1, 0)) / s.h**2
    implicit = identity - dt * nu[:, None, None] * laplacian
    explicit = identity + dt * rate_jacobian(u, nu, s, correction, diffusion=False)
    return torch.linalg.solve(implicit, explicit)


def largest_amplification(states, nu, dt, solver, s, correction=None):
    """Largest |eigenvalue| of the one-step Jacobian over the given states, per run.

    states: (batch, times, cells). A value above 1 means some small disturbance grows
    at that step. The eigenvalue 1 of the conserved mean is always present.
    """
    batch, times, n = states.shape
    flat = torch.as_tensor(states.reshape(-1, n))
    viscosity = torch.as_tensor(nu).repeat_interleave(times)
    with torch.no_grad():
        matrices = step_matrix(flat, viscosity, dt, solver, s, correction)
    radius = torch.linalg.eigvals(matrices).abs().amax(dim=1).numpy()
    return radius.reshape(batch, times).max(axis=1)


# ---------------------------------------------------------------------------
# 5. Training data and network training
# ---------------------------------------------------------------------------
def training_samples(cases, s):
    """Stencils, viscosities and flux-error targets at every face of every stored state.

    Target = exact face flux - (Godunov flux + centred diffusion flux), both evaluated
    on the exact cell averages, at states training_state_spacing apart.
    """
    every = round(s.training_state_spacing / s.sample_dt)
    all_stencils, all_nu, all_targets = [], [], []
    for case in cases:
        u = torch.tensor(case["u"][::every])
        nu = torch.full((len(u),), case["nu"])
        coarse = face_fluxes(u, nu, s)
        all_targets.append((torch.tensor(case["flux"][::every]) - coarse).reshape(-1))
        all_stencils.append(stencils(u).reshape(-1, 6))
        all_nu.append(nu.repeat_interleave(u.shape[1]))
    return torch.cat(all_stencils), torch.cat(all_nu), torch.cat(all_targets)


def training_arrays(kind, stencil, nu, target, h):
    """Inputs, training target and loss weight for one formulation.

    Raw network: target = flux error, weight 1. Dimensionless network: target =
    flux error / U^2 and weight U^4, so the loss is still the squared flux error.
    """
    inputs, scale = network_inputs(kind, stencil, nu, h)
    return inputs, target / scale, scale**2


def train_network(kind, train_cases, validation_cases, seed, s):
    """Fit one network; keep the weights of the epoch with the lowest validation loss.

    Adam with a cosine learning-rate decay to 1% of the initial rate, mini-batches in a
    seeded random order. Returns the correction, the loss history and a summary.
    """
    start = time.perf_counter()
    x, t, w = training_arrays(kind, *training_samples(train_cases, s), s.h)
    xv, tv, wv = training_arrays(kind, *training_samples(validation_cases, s), s.h)
    x_mean, x_std = x.mean(0), x.std(0).clamp_min(1e-8)
    y_mean, y_std = t.mean(), t.std()
    x, xv = (x - x_mean) / x_std, (xv - x_mean) / x_std
    t, tv = (t - y_mean) / y_std, (tv - y_mean) / y_std
    w, wv = w / w.mean(), wv / wv.mean()

    torch.manual_seed(seed)
    model = FluxNetwork()
    optimizer = torch.optim.Adam(model.parameters(), lr=s.learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=s.epochs, eta_min=s.learning_rate / 100
    )
    order = torch.Generator().manual_seed(seed)
    best_loss, best_epoch, best_weights, history = np.inf, 0, None, []
    for epoch in range(1, s.epochs + 1):
        batch_losses = []
        for batch in torch.randperm(len(x), generator=order).split(s.batch_size):
            optimizer.zero_grad()
            loss = (w[batch] * (model(x[batch])[:, 0] - t[batch]) ** 2).mean()
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())
        schedule.step()
        with torch.no_grad():
            validation_loss = (wv * (model(xv)[:, 0] - tv) ** 2).mean().item()
        history.append({"epoch": epoch, "train_loss": np.mean(batch_losses),
                        "validation_loss": validation_loss})  # fmt: skip
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_weights = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_weights)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    correction = LearnedCorrection(kind, model, x_mean, x_std, y_mean, y_std, s.h)
    info = {"best_epoch": best_epoch, "best_validation_loss": best_loss,
            "train_samples": len(x), "seconds": time.perf_counter() - start}  # fmt: skip
    return correction, pd.DataFrame(history), info


def flux_errors(correction, cases, s):
    """Relative error of the predicted flux correction, one number per case (profile)."""
    errors = []
    for case in cases:
        stencil, nu, target = training_samples([case], s)
        with torch.no_grad():
            predicted = correction(stencil, nu)
        errors.append(float((predicted - target).norm() / target.norm()))
    return np.array(errors)


# ---------------------------------------------------------------------------
# 6. Stability screen and time-step selection
# ---------------------------------------------------------------------------
def initial_noise(u0, s, profile):
    """Zero-mean Gaussian disturbance with norm noise_level * ||u0||, seeded per profile."""
    direction = np.random.default_rng(s.noise_seed + profile).normal(size=u0.shape)
    direction -= direction.mean()
    return s.noise_level * np.linalg.norm(u0) * direction / np.linalg.norm(direction)


def noise_gains(clean_states, clean_ok, noisy_states, noisy_ok, noise):
    """max over output times of ||noisy - clean|| / ||initial noise||; infinite on failure."""
    difference = np.linalg.norm(noisy_states[:, 1:] - clean_states[:, 1:], axis=2).max(axis=1)
    gains = difference / np.linalg.norm(noise, axis=1)
    gains[~(clean_ok & noisy_ok)] = np.inf
    return gains


def amplification_limit(dt, s):
    """Largest one-step amplification allowed: compounded over all steps it may not exceed
    the noise-gain limit, i.e. radius ** (number of steps) <= noise_gain_limit."""
    return s.noise_gain_limit ** (dt / s.final_time)


def select_step(table, s):
    """Frozen time step for one scheme, from its validation table.

    A candidate step is accurate if every validation run completes within the error
    target, and stable if every noisy run stays within the noise-gain limit and the
    one-step amplification stays below amplification_limit. The selected step is the
    largest step for which this step and every smaller candidate are accurate and
    stable. Requiring the smaller steps too excludes a large step that is accurate only
    because time and space errors cancel.
    """
    rows = []
    for dt, g in table.groupby("dt"):
        accurate = bool(g.ok.all() and (g.error <= s.error_target).all())
        stable = bool((g.noise_gain <= s.noise_gain_limit).all()
                      and (g.amplification <= amplification_limit(dt, s)).all())  # fmt: skip
        rows.append({"dt": dt, "accurate": accurate, "stable": stable})
    rows = pd.DataFrame(rows).sort_values("dt")
    selected = np.nan
    for row in rows.itertuples():
        if not (row.accurate and row.stable):
            break
        selected = row.dt
    good = rows[rows.accurate & rows.stable]
    return {
        "dt": selected,
        "largest_accurate_and_stable_dt": good.dt.max() if len(good) else np.nan,
        "accurate_steps": int(rows.accurate.sum()),
        "stable_steps": int(rows.stable.sum()),
    }


# ---------------------------------------------------------------------------
# 7. Statistics
# ---------------------------------------------------------------------------
def crossed_bootstrap(matrix, statistic, s, rng):
    """95% percentile interval of a statistic of a (seeds x profiles) matrix.

    Training seeds and test profiles are resampled independently with replacement, so
    the interval includes both sources of variation. Returns (low, high).
    """
    matrix = np.asarray(matrix, dtype=float)
    seeds, profiles = matrix.shape
    values = []
    for start in range(0, s.bootstrap_samples, 1000):
        n = min(1000, s.bootstrap_samples - start)
        rows = rng.integers(0, seeds, (n, seeds))
        cols = rng.integers(0, profiles, (n, profiles))
        values.append(statistic(matrix[rows[:, :, None], cols[:, None, :]]))
    return tuple(np.quantile(np.concatenate(values), [0.025, 0.975]))


def summarize_errors(matrix, s, rng):
    """Mean, median and pass rate of a (seeds x profiles) error matrix, with 95% intervals."""
    matrix = np.asarray(matrix, dtype=float)
    failures = int((~np.isfinite(matrix)).sum())
    result = {"runs": matrix.size, "failures": failures,
              "pass_rate": float((matrix <= s.error_target).mean())}  # fmt: skip
    result["pass_rate_low"], result["pass_rate_high"] = crossed_bootstrap(
        matrix <= s.error_target, lambda m: m.mean(axis=(1, 2)), s, rng
    )
    if failures:
        result.update(mean_error=np.nan, mean_low=np.nan, mean_high=np.nan,
                      median_error=np.nan, p90_error=np.nan)  # fmt: skip
        return result
    result["mean_error"] = float(matrix.mean())
    result["mean_low"], result["mean_high"] = crossed_bootstrap(
        matrix, lambda m: m.mean(axis=(1, 2)), s, rng
    )
    result["median_error"] = float(np.median(matrix))
    result["p90_error"] = float(np.quantile(matrix, 0.9))
    return result


def paired_comparison(errors_a, errors_b, s, rng):
    """Compare two methods on the same test profiles.

    errors_a, errors_b: (seeds x profiles) matrices; a matrix with one row (an unlearned
    scheme) is paired with every seed of the other. Effect size: geometric-mean ratio
    GMR = exp(mean of log(a / b)); below 1 means a has the smaller error. Interval:
    crossed bootstrap. Test: Wilcoxon signed-rank on the per-profile mean log ratio.
    """
    a, b = np.asarray(errors_a, float), np.asarray(errors_b, float)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return {"gmr": np.nan, "gmr_low": np.nan, "gmr_high": np.nan,
                "profiles_a_better": np.nan, "p_value": np.nan}  # fmt: skip
    log_ratio = np.log(a) - np.log(b)  # broadcasting pairs a single row with every seed
    per_profile = log_ratio.mean(axis=0)
    low, high = crossed_bootstrap(log_ratio, lambda m: m.mean(axis=(1, 2)), s, rng)
    return {
        "gmr": float(np.exp(log_ratio.mean())),
        "gmr_low": float(np.exp(low)),
        "gmr_high": float(np.exp(high)),
        "profiles_a_better": int((per_profile < 0).sum()),
        "p_value": float(stats.wilcoxon(per_profile).pvalue),
    }


def holm_adjust(p_values):
    """Holm's step-down correction for a family of tests (NaN entries are skipped)."""
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(order) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


# ---------------------------------------------------------------------------
# 8. Plots and the Excel export
# ---------------------------------------------------------------------------
import matplotlib  # noqa: E402

matplotlib.use("Agg")  # write files only; no window
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

COLORS = {"unlearned": "#D55E00", "learned": "#0072B2", "held-out dimensionless": "#009E73",
          "held-out raw": "#E69F00", "reference": "#000000"}  # fmt: skip
LABELS = {"unlearned": "unlearned Godunov", "learned": "learned (dimensionless network)",
          "held-out dimensionless": "dimensionless network, 0.02 held out",
          "held-out raw": "raw-input network, 0.02 held out"}  # fmt: skip
NU = r"$\nu$"
TRAINING_TITLES = {"learned": f"dimensionless network, all three {NU}",
                   "held-out dimensionless": "dimensionless network, 0.02 held out",
                   "held-out raw": "raw-input network, 0.02 held out"}  # fmt: skip


def use_plot_style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
    })  # fmt: skip


def plain_log_axis(ax, axis="y", subs=(1.0, 2.0, 5.0)):
    """Logarithmic axis with plain numbers (0.01, 0.1, 1) as tick labels."""
    getattr(ax, f"set_{axis}scale")("log")
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_locator(LogLocator(base=10, subs=subs))
    target.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    target.set_minor_formatter(NullFormatter())


def solver_grid(s, title, height=6.2):
    """3 x 3 panels: rows are viscosities, columns are solvers."""
    fig, axes = plt.subplots(3, 3, figsize=(7.2, height), sharex=True, sharey="row")
    for i, nu in enumerate(s.viscosities):
        for j, solver in enumerate(SOLVERS):
            axes[i, j].set_title(f"{solver}, {NU} = {nu:g}", fontsize=8)
    fig.suptitle(title, x=0.0, ha="left", fontsize=9)
    return fig, axes


def step_axis(ax):
    """Time-step axis: logarithmic, ticks at 0.001, 0.003, 0.01, 0.03."""
    plain_log_axis(ax, "x", subs=(1.0, 3.0))
    ax.set_xlim(5e-4, 5e-2)


def mark_frozen_steps(ax, frozen, solver, nu, y):
    """Small triangles at the frozen steps (learned: one per seed; unlearned: one)."""
    for method, size, fill in (("unlearned", 7, "none"), ("learned", 4, COLORS["learned"])):
        steps = sorted(set(frozen[(frozen.method == method) & (frozen.solver == solver)
                                  & (frozen.nu == nu)].dt.dropna()))  # fmt: skip
        if steps:
            ax.plot(steps, [y] * len(steps), "v", color=COLORS[method], mfc=fill, ms=size,
                    clip_on=False, zorder=5)  # fmt: skip


def plot_training_curves(history, path):
    """Training and validation loss of every network, by epoch."""
    groups = list(history.groupby("network", sort=False))
    fig, axes = plt.subplots(1, len(groups), figsize=(7.2, 2.4), sharey=True)
    for ax, (name, g) in zip(np.atleast_1d(axes), groups):
        for seed, run in g.groupby("seed"):
            ax.plot(run.epoch, run.train_loss, color="#999999", lw=0.6, alpha=0.7)
            ax.plot(run.epoch, run.validation_loss, color=COLORS["learned"], lw=0.8, alpha=0.8)
        ax.set_title(TRAINING_TITLES.get(name, name), fontsize=8)
        ax.set_xlabel("epoch")
        plain_log_axis(ax, "y", subs=(1,))
    np.atleast_1d(axes)[0].set_ylabel("weighted MSE (standardized units)")
    np.atleast_1d(axes)[0].plot([], [], color="#999999", label="training loss")
    np.atleast_1d(axes)[0].plot([], [], color=COLORS["learned"], label="validation loss")
    np.atleast_1d(axes)[0].legend(loc="upper right")
    fig.suptitle("Training of every network (one line per training seed)", x=0.0, ha="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _band(ax, x, values, color, label):
    """Median over seeds with the range over seeds as a shaded band."""
    ax.fill_between(x, values.min(axis=0), values.max(axis=0), color=color, alpha=0.2, lw=0)
    ax.plot(x, np.median(values, axis=0), "-o", color=color, ms=2.5, lw=1.0, label=label)


def plot_stability_screen(by_step, frozen, s, path, quantity):
    """Worst noise gain or largest one-step amplification against the time step."""
    ceiling = 1e4
    if quantity == "noise_gain":
        title = ("Stability screen 1: growth of a 0.1% initial disturbance, worst validation "
                 "profile (dashed: limit 10; top edge: blow-up)")  # fmt: skip
        ylabel = "worst noise gain"
    else:
        title = ("Stability screen 2: largest one-step amplification on the exact states, "
                 "worst validation profile (dashed: limit; axis cut at 2)")  # fmt: skip
        ylabel = "largest |eigenvalue|"
    fig, axes = solver_grid(s, title)
    for i, nu in enumerate(s.viscosities):
        for j, solver in enumerate(SOLVERS):
            ax = axes[i, j]
            sel = by_step[(by_step.solver == solver) & (by_step.nu == nu)]
            for method in ("learned", "unlearned"):
                g = sel[sel.method == method].pivot(index="seed", columns="dt", values=quantity)
                values = np.minimum(g.to_numpy(dtype=float), ceiling)
                _band(ax, g.columns.to_numpy(), values, COLORS[method], LABELS[method])
            steps = np.array(s.candidate_steps)
            if quantity == "noise_gain":
                ax.axhline(s.noise_gain_limit, color="#555555", ls="--", lw=0.8)
                ax.set_ylim(0.1, ceiling * 1.5)
                plain_log_axis(ax, subs=(1.0,))
            else:
                ax.plot(steps, [amplification_limit(dt, s) for dt in steps], "--", color="#555555", lw=0.8)
                ax.set_ylim(0.98, 2.0)
            mark_frozen_steps(ax, frozen, solver, nu, ax.get_ylim()[0])
            step_axis(ax)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 2:
                ax.set_xlabel("time step")
    finish_grid(fig, axes)
    fig.savefig(path)
    plt.close(fig)


def finish_grid(fig, axes):
    """Shared legend below a 3 x 3 grid, including the frozen-step markers."""
    handles, labels = axes[0, 0].get_legend_handles_labels()
    for method, size, fill in (("unlearned", 7, "none"), ("learned", 4, COLORS["learned"])):
        handles.append(plt.Line2D([], [], ls="none", marker="v", color=COLORS[method], mfc=fill, ms=size))
        labels.append(f"frozen step, {method}")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))


def plot_error_against_step(curves, frozen, s, path, title, ylabel):
    """Error against time step: mean (learned: with 95% interval) and the target."""
    fig, axes = solver_grid(s, title)
    for i, nu in enumerate(s.viscosities):
        for j, solver in enumerate(SOLVERS):
            ax = axes[i, j]
            sel = curves[(curves.solver == solver) & (curves.nu == nu)]
            for method in ("learned", "unlearned"):
                g = sel[sel.method == method].sort_values("dt")
                ok = np.isfinite(g.error)
                ax.plot(g.dt[ok], g.error[ok], "-o", ms=2.5, lw=1.0, color=COLORS[method], label=LABELS[method])
                if "low" in g:
                    ax.fill_between(g.dt[ok], g.low[ok], g.high[ok], color=COLORS[method], alpha=0.25, lw=0)
            ax.axhline(s.error_target, color="#555555", ls="--", lw=0.8)
            ax.set_ylim(1e-3, 1.0)
            plain_log_axis(ax)
            step_axis(ax)
            mark_frozen_steps(ax, frozen, solver, nu, 1e-3)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 2:
                ax.set_xlabel("time step")
    finish_grid(fig, axes)
    fig.savefig(path)
    plt.close(fig)


def plot_frozen_step_errors(frozen_errors, comparisons, s, path):
    """Test errors at the frozen steps: one dot per test profile (mean over seeds for the
    learned scheme), with the mean and its 95% interval, and the Holm-adjusted test."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), sharey=True)
    for ax, solver in zip(axes, SOLVERS):
        for i, nu in enumerate(s.viscosities):
            for k, method in enumerate(("unlearned", "learned")):
                x = i + (k - 0.5) * 0.36
                g = frozen_errors[(frozen_errors.solver == solver) & (frozen_errors.nu == nu)
                                  & (frozen_errors.method == method)]  # fmt: skip
                if g.empty or g.dt.isna().all():
                    ax.text(x, 1.3e-3, "no\nqualifying\nstep", ha="center", va="bottom", fontsize=6,
                            color=COLORS[method])  # fmt: skip
                    continue
                per_profile = g.groupby("profile").error.mean()
                jitter = np.random.default_rng(0).uniform(-0.1, 0.1, len(per_profile))
                ax.scatter(x + jitter, per_profile, s=3, color=COLORS[method], alpha=0.35, lw=0)
                row = g.iloc[0]
                ax.errorbar(x, row["mean_error"], yerr=[[row["mean_error"] - row["mean_low"]],
                            [row["mean_high"] - row["mean_error"]]], fmt="o", color="black",
                            ms=3.5, capsize=2, lw=1)  # fmt: skip
            c = comparisons[(comparisons.solver == solver) & (comparisons.nu == nu)
                            & (comparisons.comparison == "own frozen steps")]  # fmt: skip
            if len(c) and np.isfinite(c.gmr.iloc[0]):
                p = c.p_holm.iloc[0]
                ptext = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
                ax.text(i, 0.75, f"×{c.gmr.iloc[0]:.2f}\n{ptext}", ha="center", fontsize=6)
        ax.axhline(s.error_target, color="#555555", ls="--", lw=0.8)
        ax.set_xticks(range(len(s.viscosities)))
        ax.set_xticklabels([f"{NU} = {nu:g}" for nu in s.viscosities])
        ax.set_xlim(-0.6, len(s.viscosities) - 0.4)
        ax.set_ylim(1e-3, 1.2)
        plain_log_axis(ax)
        ax.set_title(solver, fontsize=8)
    axes[0].set_ylabel("relative error on a test profile")
    for method in ("unlearned", "learned"):
        axes[0].scatter([], [], s=8, color=COLORS[method], label=LABELS[method])
    axes[0].errorbar([], [], yerr=[], fmt="o", color="black", ms=3.5, capsize=2, label="mean, 95% interval")
    fig.suptitle("Test errors at each scheme's frozen time step (dashed: 10% target; "
                 "×: learned / unlearned geometric-mean ratio, Holm-adjusted p)", x=0.0, ha="left",
                 fontsize=8)  # fmt: skip
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(path)
    plt.close(fig)


def plot_snapshots(examples, s, path):
    """Final-time solution of one test profile per viscosity, for every solver."""
    fig, axes = solver_grid(s, "Example test profiles at t = 0.32: exact cell averages and "
                               "the three solvers, learned and unlearned at the same step", 6.4)  # fmt: skip
    x = (np.arange(s.n_cells) + 0.5) * s.h
    for i, nu in enumerate(s.viscosities):
        for j, solver in enumerate(SOLVERS):
            ax = axes[i, j]
            e = examples[(solver, nu)]
            ax.plot(x, e["reference"][-1], "o", mfc="none", mec="black", ms=4, mew=0.7, label="exact")
            ax.plot(x, e["unlearned"][-1], "-", color=COLORS["unlearned"], lw=1.0, label=LABELS["unlearned"])
            ax.plot(x, e["learned"][-1], "-", color=COLORS["learned"], lw=1.0, label=LABELS["learned"])
            ax.set_title(f"{solver}, {NU} = {nu:g}, step {e['dt']:.4g}\nerror: unlearned "
                         f"{100 * e['error_unlearned']:.1f}%, learned {100 * e['error_learned']:.1f}%", fontsize=7)  # fmt: skip
            if j == 0:
                ax.set_ylabel(f"u (test profile {e['profile']})")
            if i == 2:
                ax.set_xlabel("x")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(path)
    plt.close(fig)


def plot_run(run, s, path):
    """One run from the initial profile to the final time, learned against unlearned."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    x = (np.arange(s.n_cells) + 0.5) * s.h
    times = np.arange(run["reference"].shape[0]) * s.output_dt
    shades = plt.cm.viridis(np.linspace(0.0, 0.85, len(times)))
    for ax, method in zip(axes[:2], ("learned", "unlearned")):
        for k in range(0, len(times), 2):
            ax.plot(x, run["reference"][k], color=shades[k], lw=1.0)
            ax.plot(x, run[method][k], "o", color=shades[k], ms=2.2)
        ax.set_title(f"{LABELS[method]}", fontsize=8)
        ax.set_xlabel("x")
    axes[0].set_ylabel("u")
    time_handles = [plt.Line2D([], [], color=shades[k]) for k in range(0, len(times), 2)]
    time_labels = [f"t = {times[k]:.2f}" for k in range(0, len(times), 2)]
    for method, style in (("learned", "-"), ("unlearned", "--")):
        errors = np.linalg.norm(run[method] - run["reference"], axis=1) / np.linalg.norm(run["reference"], axis=1)
        axes[2].plot(times[1:], errors[1:], style, marker="o", ms=2.5, color=COLORS[method], label=method)
    axes[2].set_xlabel("time")
    axes[2].set_ylabel("relative error at that time")
    axes[2].set_title("error along the run", fontsize=8)
    axes[2].legend(loc="upper left")
    fig.suptitle(f"One run from the initial profile to t = 0.32: {run['solver']}, {NU} = {run['nu']:g}, "
                 f"step {run['dt']:.4g}, test profile {run['profile']} (lines: exact; dots: scheme)",
                 x=0.0, ha="left", fontsize=8)  # fmt: skip
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(time_handles, time_labels, loc="lower center", ncol=len(time_labels), bbox_to_anchor=(0.5, 0.0))
    fig.savefig(path)
    plt.close(fig)


def plot_held_out(flux_table, rollout_summary, s, path):
    """Held-out viscosity: flux error per viscosity, and rollout error at the held-out one."""
    arms = ("learned", "held-out dimensionless", "held-out raw")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.2]})
    for i, nu in enumerate(s.viscosities):
        for k, arm in enumerate(arms):
            per_seed = flux_table[(flux_table.arm == arm) & (flux_table.nu == nu)].groupby("seed").flux_error.median()
            x = i + (k - 1) * 0.25
            ax1.scatter(x + np.linspace(-0.06, 0.06, len(per_seed)), per_seed, s=7, color=COLORS[arm], lw=0)
            ax1.plot([x - 0.09, x + 0.09], [per_seed.median()] * 2, color=COLORS[arm], lw=1.5)
    ax1.set_xticks(range(len(s.viscosities)))
    ax1.set_xticklabels([f"{NU} = {nu:g}" + ("\n(held out)" if nu == s.held_out_nu else "") for nu in s.viscosities])
    ax1.set_ylabel("relative flux-correction error")
    plain_log_axis(ax1)
    ax1.set_title("a   flux error: median over test profiles (dot: seed)", fontsize=8)
    for k, arm in enumerate(arms + ("unlearned",)):
        for j, solver in enumerate(SOLVERS):
            g = rollout_summary[(rollout_summary.arm == arm) & (rollout_summary.solver == solver)]
            if g.empty:
                continue
            row, x = g.iloc[0], j + (k - 1.5) * 0.18
            if np.isfinite(row.mean_error):
                ax2.errorbar(x, row.mean_error, yerr=[[row.mean_error - row.mean_low], [row.mean_high - row.mean_error]],
                             fmt="o", color=COLORS[arm], ms=4, capsize=2, lw=1)  # fmt: skip
            else:
                ax2.text(x, 0.3, f"{int(row.failures)}\nfailed", ha="center", fontsize=6, color=COLORS[arm])
    ax2.axhline(s.error_target, color="#555555", ls="--", lw=0.8)
    ax2.set_xticks(range(3))
    ax2.set_xticklabels(SOLVERS)
    ax2.set_ylabel(f"rollout error at {NU} = {s.held_out_nu:g}")
    plain_log_axis(ax2)
    ax2.set_title(f"b   rollouts at {NU} = {s.held_out_nu:g}: mean and 95% interval", fontsize=8)
    names = {**LABELS, "learned": "dimensionless network, trained on all three viscosities"}
    for arm in arms + ("unlearned",):
        ax2.plot([], [], "o", color=COLORS[arm], label=names[arm])
    fig.legend(*ax2.get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.0), fontsize=7)
    fig.suptitle(f"Held-out viscosity: networks trained without {NU} = {s.held_out_nu:g}, "
                 "compared with the network trained on all three", x=0.0, ha="left", fontsize=9)  # fmt: skip
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_workbook(tables, contents, path):
    """Write every results table to one Excel workbook, with a contents sheet first."""
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        pd.DataFrame(contents, columns=["sheet", "content"]).to_excel(writer, sheet_name="contents", index=False)
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name[:31], index=False)
            sheet = writer.sheets[name[:31]]
            sheet.freeze_panes = "A2"
            for column in sheet.columns:
                width = max(len(str(column[0].value)), 10)
                sheet.column_dimensions[column[0].column_letter].width = min(width + 2, 40)

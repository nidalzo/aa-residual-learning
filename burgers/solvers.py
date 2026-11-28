"""Three first-order integrators with explicit failure and work accounting."""

import time
import numpy as np
import torch

SOLVER_NAMES = ("Explicit", "Semi-implicit", "Implicit")


class BurgersSolver:
    def __init__(self, name, spatial):
        if name not in SOLVER_NAMES:
            raise ValueError(name)
        self.name, self.spatial, self.config = name, spatial, spatial.config

    def implicit_root(self, u, nu, dt, model=None, counter=None):
        s = self.spatial
        v = u.clone()
        tolerance = 1e-11 * (1 + u.abs().max().item())
        # Godunov is piecewise smooth. Damped branchwise Newton is safeguarded
        # by a residual test; a failed solve is retained as a failed trajectory.
        for _ in range(30):
            f, jac = s.rate_and_jacobian(v, nu, model, counter)
            residual = v - u - dt * f
            old_norm = residual.abs().max().item()
            if old_norm <= tolerance:
                if counter is not None:
                    counter["max_newton_residual"] = max(counter["max_newton_residual"], old_norm)
                return v
            s.count(counter, "newton_iterations")
            s.count(counter, "linear_solves")
            direction = torch.linalg.solve(s.eye - dt * jac, -residual.unsqueeze(-1)).squeeze(-1)
            for k in range(14):
                damping = 0.5**k
                candidate = v + damping * direction
                r = candidate - u - dt * s.rate(candidate, nu, model, counter=counter)
                if r.abs().max().item() <= (1 - 1e-4 * damping) * old_norm + tolerance:
                    v = candidate
                    break
            else:
                raise RuntimeError("Newton line search failed")
        raise RuntimeError("Newton iteration limit reached")

    def step(self, u, nu, dt, model=None, counter=None):
        s = self.spatial
        if self.name == "Explicit":
            return u + dt * s.rate(u, nu, model, counter=counter)
        if self.name == "Semi-implicit":
            b = u + dt * s.rate(u, nu, model, include_diffusion=False, counter=counter)
            return s.solve_diffusion(b, nu, dt, counter)
        return self.implicit_root(u, nu, dt, model, counter)

    def rollout(self, u0, nu, dt, model=None, horizon=None, diagnostics=False):
        """Integrate without reference data; this is the timed deployment task.

        Initial tensors are prepared outside benchmarking. Cloning, stepping,
        safety checks, and common-time output snapshots are included. Reference
        comparisons and optional detailed diagnostics are excluded from timing.
        """
        c = self.config
        horizon = c.final_time if horizon is None else horizon
        stride = round(c.output_dt / dt)
        steps = round(horizon / dt)
        if (
            stride < 1
            or not np.isclose(stride * dt, c.output_dt)
            or not np.isclose(steps * dt, horizon)
        ):
            raise ValueError("The step must land on observation times and the horizon.")
        counter = {k: 0 for k in ("rhs", "network", "linear_solves", "newton_iterations")}
        counter["max_newton_residual"] = 0.0
        u = u0.clone()
        snapshots = [u[0].detach().numpy().copy()]
        status = "complete"
        internal = []
        start = time.perf_counter()
        with torch.no_grad():
            for step in range(1, steps + 1):
                try:
                    u = self.step(u, nu, dt, model, counter)
                except (RuntimeError, ValueError) as exc:
                    status = "nonlinear solve failed"
                    counter["failure_detail"] = str(exc)
                    break
                if not torch.isfinite(u).all() or u.abs().max().item() > 5:
                    status = "numerical breakdown"
                    break
                if diagnostics:
                    internal.append(
                        (
                            step * dt,
                            float(c.h * u.sum()),
                            float(c.h * (u * u).sum() / 2),
                            float(u.abs().max()),
                        )
                    )
                if step % stride == 0:
                    snapshots.append(u[0].numpy().copy())
        return {
            "status": status,
            "steps": step,
            "seconds": time.perf_counter() - start,
            "trajectory": np.asarray(snapshots),
            "internal": np.asarray(internal),
            **counter,
        }

    def simulate(self, case, dt, model=None, diagnostics=False):
        u0 = torch.as_tensor(case["u"][0:1], dtype=torch.float64)
        nu = torch.tensor([case["nu"]], dtype=torch.float64)
        horizon = (len(case["u"]) - 1) * self.config.sample_dt
        out = self.rollout(u0, nu, dt, model, horizon, diagnostics)
        trajectory = out["trajectory"]
        stride = round(self.config.output_dt / self.config.sample_dt)
        reference = case["u"][::stride]
        complete = out["status"] == "complete"
        diff = trajectory - reference[: len(trajectory)]
        denom = np.linalg.norm(reference[1:])
        out["error"] = float(np.linalg.norm(diff[1:]) / max(denom, 1e-14)) if complete else np.inf
        out["absolute_rmse"] = float(np.sqrt(np.mean(diff[1:] ** 2))) if complete else np.inf
        out["final_rmse"] = float(np.sqrt(np.mean(diff[-1] ** 2))) if complete else np.inf
        out["mass_drift"] = float(
            np.max(abs(self.config.h * trajectory.sum(1) - self.config.h * trajectory[0].sum()))
        )
        out["energy_growth"] = float(
            np.max(np.mean(trajectory**2, axis=1)) / max(np.mean(trajectory[0] ** 2), 1e-28) - 1
        )
        return out

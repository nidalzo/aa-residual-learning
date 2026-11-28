"""Explicit Euler, IMEX Euler, and backward Euler time integration."""
import time

import numpy as np
import torch


SOLVER_NAMES = ('Explicit', 'Semi-implicit', 'Implicit')


class BurgersSolver:
    def __init__(self, name, spatial):
        if name not in SOLVER_NAMES:
            raise ValueError(f'Unknown solver {name!r}; choose one of {SOLVER_NAMES}.')
        self.name = name
        self.spatial = spatial
        self.config = spatial.config

    def implicit_root(self, u, nu, dt, model=None, counter=None):
        """Solve V - U - dt*R(V) = 0 with damped Newton and a residual check."""
        s = self.spatial
        with torch.no_grad():
            v = u.detach().clone()
            tolerance = 1e-11*(1+u.abs().max().item())
            for _ in range(20):
                f, jac = s.rate_and_jacobian(v, nu, model, counter)
                residual = v-u-dt*f
                old_norm = residual.abs().max().item()
                if old_norm <= tolerance:
                    return v, jac
                s._count(counter, 'newton_iterations')
                s._count(counter, 'linear_solves')
                direction = torch.linalg.solve(s.eye-dt*jac, -residual.unsqueeze(-1)).squeeze(-1)
                damping = 1.0
                for _ in range(12):
                    candidate = v+damping*direction
                    candidate_residual = candidate-u-dt*s.rate(candidate, nu, model, counter=counter)
                    if candidate_residual.abs().max().item() <= (1-1e-4*damping)*old_norm+tolerance:
                        v = candidate
                        break
                    damping *= .5
                else:
                    raise RuntimeError('Newton line search failed')
            raise RuntimeError('Newton residual did not reach tolerance')

    def step(self, u, nu, dt, model=None, differentiable=False, counter=None, classical=False):
        s = self.spatial
        if self.name == 'Explicit':
            return u+dt*s.rate(u, nu, model, counter=counter, classical=classical)
        if self.name == 'Semi-implicit':
            b = u+dt*s.rate(u, nu, model, False, counter, classical)
            return s.solve_diffusion(b, nu, dt, counter)
        if classical:
            raise ValueError('MUSCL is implemented here for the explicit and semi-implicit solvers only.')
        v, jac = self.implicit_root(u, nu, dt, model, counter)
        if not differentiable:
            return v
        # Implicit-function derivative at the converged root; do not differentiate
        # through Newton's stopping rule or through the frozen Jacobian.
        residual = v-u-dt*s.rate(v, nu, model)
        return v-torch.linalg.solve((s.eye-dt*jac).detach(), residual.unsqueeze(-1)).squeeze(-1)

    def simulate(self, case, dt, model=None, perturbation=0., classical=False):
        """Simulate one case; unsuccessful runs remain visible with infinite error."""
        c = self.config
        stride, steps = round(c.output_dt/dt), round(c.final_time/dt)
        if stride < 1 or not np.isclose(stride*dt, c.output_dt) or not np.isclose(steps*dt, c.final_time):
            raise ValueError('dt must land on every output time and the final time.')
        counter = {key: 0 for key in ('rhs', 'network', 'linear_solves', 'newton_iterations')}
        start = time.perf_counter()
        u = torch.tensor(case['u'][0:1], dtype=torch.float64)
        if perturbation:
            u = u+perturbation*((-1.)**torch.arange(c.num_cells))
        nu = torch.tensor([case['nu']], dtype=torch.float64)
        snapshots = [u[0].numpy().copy()]
        status = 'complete'
        with torch.no_grad():
            for step in range(1, steps+1):
                try:
                    u = self.step(u, nu, dt, model, counter=counter, classical=classical)
                except (RuntimeError, ValueError):
                    status = 'nonlinear solve failed'
                    break
                if not torch.isfinite(u).all() or u.abs().max() > 5.0:
                    status = 'numerical breakdown'
                    break
                if step % stride == 0:
                    snapshots.append(u[0].numpy().copy())
        seconds = time.perf_counter()-start
        trajectory = np.asarray(snapshots)
        reference = case['u'][c.output_indices]
        error = np.inf
        if status == 'complete':
            error = np.linalg.norm(trajectory[1:]-reference[1:])/np.linalg.norm(reference[1:])
        mass_drift = np.max(np.abs(c.h*trajectory.sum(1)-c.h*trajectory[0].sum()))
        energy_growth = np.max((trajectory**2).mean(1))/np.mean(trajectory[0]**2)-1
        return {'error': error, 'status': status, 'seconds': seconds, 'steps': step,
                'mass_drift': mass_drift, 'energy_growth': energy_growth,
                'trajectory': trajectory, **counter}

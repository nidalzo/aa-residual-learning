"""Small, independent checks for conservation, derivatives, and solver equations."""
import unittest

import numpy as np
import torch

from burgers.config import ExperimentConfig
from burgers.model_io import ModelBundle
from burgers.reference import SpectralReference
from burgers.solvers import BurgersSolver, SOLVER_NAMES
from burgers.spatial import FluxNetwork, SpatialOperator


torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)


class NumericalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.config = ExperimentConfig.quick()
        self.spatial = SpatialOperator(self.config)
        self.spatial.set_normalization(torch.zeros(7), torch.ones(7), torch.tensor(0.), torch.tensor(1.))
        self.model = FluxNetwork()
        self.u = torch.randn(1, self.config.num_cells)*.2
        self.nu = torch.tensor([.12])

    def test_conservative_flux_with_and_without_learning(self):
        for model in (None, self.model):
            rate = self.spatial.rate(self.u, self.nu, model)
            self.assertLess(rate.sum(dim=1).abs().max().item(), 1e-12)

    def test_spatial_jacobian_matches_directional_difference(self):
        direction = torch.randn_like(self.u)
        eps = 1e-6
        for model in (None, self.model):
            _, jac = self.spatial.rate_and_jacobian(self.u, self.nu, model)
            finite = (self.spatial.rate(self.u+eps*direction, self.nu, model)
                      -self.spatial.rate(self.u-eps*direction, self.nu, model))/(2*eps)
            exact = (jac@direction.unsqueeze(-1)).squeeze(-1)
            self.assertTrue(torch.allclose(finite, exact, rtol=1e-6, atol=1e-7))

    def test_each_time_integrator_satisfies_its_equation(self):
        dt = .005
        s = self.spatial
        for name in SOLVER_NAMES:
            v = BurgersSolver(name, s).step(self.u, self.nu, dt, self.model)
            if name == 'Explicit':
                residual = v-self.u-dt*s.rate(self.u, self.nu, self.model)
            elif name == 'Semi-implicit':
                residual = v-self.u-dt*s.rate(self.u, self.nu, self.model, include_diffusion=False)-dt*s.diffusion(v, self.nu)
            else:
                residual = v-self.u-dt*s.rate(v, self.nu, self.model)
            self.assertLess(residual.abs().max().item(), 1e-10, name)
            self.assertLess((v.sum()-self.u.sum()).abs().item(), 1e-10, name)

    def test_implicit_step_parameter_gradient(self):
        solver = BurgersSolver('Implicit', self.spatial)
        self.model.zero_grad()
        loss = solver.step(self.u, self.nu, .005, self.model, differentiable=True).square().mean()
        loss.backward()
        p = self.model.layers[4].weight
        analytic = p.grad[0, 0].item()
        original = p[0, 0].item()
        eps = 1e-5
        vals = []
        with torch.no_grad():
            for delta in (eps, -eps):
                p[0, 0] = original+delta
                vals.append(solver.step(self.u, self.nu, .005, self.model).square().mean().item())
            p[0, 0] = original
        finite = (vals[0]-vals[1])/(2*eps)
        self.assertAlmostEqual(analytic, finite, delta=1e-7)

    def test_reference_returns_cell_averages_at_each_sample_time(self):
        c = self.config
        trajectory = SpectralReference(c).trajectory(0, .12)
        self.assertEqual(trajectory['u'].shape, (len(c.sample_times), c.num_cells))
        self.assertEqual(trajectory['flux'].shape, trajectory['u'].shape)
        mass = trajectory['u'].sum(axis=1)
        np.testing.assert_allclose(mass, mass[0], atol=1e-12)


if __name__ == '__main__':
    unittest.main()

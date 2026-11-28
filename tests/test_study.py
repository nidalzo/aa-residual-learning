"""Independent numerical checks for the computational study."""

import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from burgers.config import ExperimentConfig
from burgers.spatial import SpatialOperator, FluxNetwork
from burgers.solvers import BurgersSolver, SOLVER_NAMES
from burgers.reference import SpectralReference
from burgers.summary import mean_interval, payback_count
from burgers.training import SharedTrainer
from burgers.model_io import ModelBundle
from burgers.noise import initial_noise, perturbation_gain, noise_response
from burgers.study import select_step
import pandas as pd

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.c = ExperimentConfig.quick()
        self.s = SpatialOperator(self.c)
        self.s.set_normalization(
            torch.zeros(7), torch.ones(7), torch.tensor(0.0), torch.tensor(0.01)
        )
        torch.manual_seed(19)
        self.model = FluxNetwork()
        self.u = torch.tensor([[0.31, -0.1, -0.26, 0.17, 0.05, -0.22, 0.27, -0.16]])
        self.nu = torch.tensor([0.12])

    def test_exact_riemann_flux(self):
        for left, right, value in [
            (1, 2, 0.5),
            (2, 1, 2),
            (-2, -1, 0.5),
            (-1, -2, 2),
            (-1, 1, 0),
            (2, -1, 2),
            (1, -2, 2),
        ]:
            u = self.u.clone()
            u[0, :2] = torch.tensor([left, right])
            self.assertAlmostEqual(self.s.base_advective_flux(u)[0, 0].item(), value)

    def test_conservation_and_spatial_jacobian(self):
        direction = torch.randn_like(self.u)
        eps = 1e-6
        for flux in ("godunov", "fixed_rusanov"):
            self.s.flux = flux
            for model in (None, self.model):
                rate, jac = self.s.rate_and_jacobian(self.u, self.nu, model)
                self.assertLess(abs(rate.sum().item()), 1e-12)
                fd = (
                    self.s.rate(self.u + eps * direction, self.nu, model)
                    - self.s.rate(self.u - eps * direction, self.nu, model)
                ) / (2 * eps)
                torch.testing.assert_close(
                    fd, (jac @ direction.T).squeeze(-1), rtol=1e-6, atol=1e-7
                )

    def test_three_discrete_equations(self):
        dt = 0.005
        with torch.no_grad():
            for name in SOLVER_NAMES:
                v = BurgersSolver(name, self.s).step(self.u, self.nu, dt, self.model)
                if name == "Explicit":
                    r = v - self.u - dt * self.s.rate(self.u, self.nu, self.model)
                elif name == "Semi-implicit":
                    r = (
                        v
                        - self.u
                        - dt * self.s.rate(self.u, self.nu, self.model, False)
                        - dt * self.s.diffusion(v, self.nu)
                    )
                else:
                    r = v - self.u - dt * self.s.rate(v, self.nu, self.model)
                self.assertLess(r.abs().max().item(), 1e-10)

    def test_independent_reference_solution(self):
        ref = SpectralReference(self.c)
        nu = 0.12
        q = 0.3
        k = 2 * np.pi
        ref.initial_profile = (
            lambda seed, x: 2 * nu * q * k * np.sin(k * x) / (1 + q * np.cos(k * x))
        )
        case = ref.trajectory(0, nu)
        x = np.arange(self.c.num_cells + 1) * self.c.h
        phi = 1 + q * np.exp(-nu * k * k * self.c.sample_times[:, None]) * np.cos(k * x)
        exact = -2 * nu / self.c.h * np.diff(np.log(phi), axis=1)
        np.testing.assert_allclose(case["u"], exact, rtol=1e-8, atol=1e-9)

    def test_shared_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "network.pt"
            SharedTrainer.save(path, self.model, self.s, self.c, 314)
            bundle = ModelBundle.load(path)
            for name in SOLVER_NAMES:
                self.assertIs(bundle.solver(name).spatial, bundle.spatial)
            torch.testing.assert_close(
                bundle.spatial.learned_flux(self.u, self.nu, bundle.shared),
                self.s.learned_flux(self.u, self.nu, self.model),
            )

    def test_mean_interval_against_manual_calculation(self):
        result = mean_interval([1, 2, 3, 4])
        half = 3.182446305284263 * np.sqrt(5 / 3) / 2
        self.assertAlmostEqual(result["mean"], 2.5)
        self.assertAlmostEqual(result["ci_low"], 2.5 - half)
        self.assertAlmostEqual(result["ci_high"], 2.5 + half)

    def test_failed_observations_are_not_dropped(self):
        self.assertTrue(np.isnan(mean_interval([1, np.inf])["mean"]))

    def test_payback_recovers_data_and_training(self):
        result = payback_count(10, 20, 3, 1)
        self.assertEqual(result["initial_seconds"], 30)
        self.assertEqual(result["payback_rollouts"], 15)
        self.assertEqual(30 + 15 * 1, 15 * 3)
        self.assertGreater(30 + 14 * 1, 14 * 3)

    def test_no_payback_without_saving_or_accuracy(self):
        for base, learned, eligible in [(1, 1, True), (1, 2, True), (3, 1, False)]:
            self.assertTrue(
                np.isnan(payback_count(10, 20, base, learned, eligible)["payback_rollouts"])
            )

    def test_full_sampling_and_timing_counts(self):
        c = ExperimentConfig().validate()
        self.assertEqual(len(c.training_seeds), 5)
        self.assertEqual(len(c.profile_seeds["test"]), 64)
        self.assertEqual(c.timing_repeats, 5)
        self.assertEqual((c.noise_level, c.noise_gain_limit), (1e-3, 10.0))

    def test_initial_noise_is_zero_mean_scaled_and_seeded(self):
        u0 = self.u[0].numpy()
        noise = initial_noise(u0, 1e-3, 7)
        self.assertLess(abs(noise.sum()), 1e-15)
        self.assertAlmostEqual(np.linalg.norm(noise), 1e-3 * np.linalg.norm(u0), places=15)
        np.testing.assert_array_equal(noise, initial_noise(u0, 1e-3, 7))
        self.assertFalse(np.allclose(noise, initial_noise(u0, 1e-3, 8)))

    def test_perturbation_gain_excludes_initial_time(self):
        change = np.array([3.0, -4.0])
        clean = np.zeros((4, 2))
        noisy = np.array([change, 2 * change, 0.5 * change, 10 * change])
        noisy[0] = 100 * change
        self.assertAlmostEqual(perturbation_gain(clean, noisy, change), 10.0)

    def test_noise_check_flags_an_unstable_step_hidden_by_smooth_data(self):
        # Explicit Euler with nu*dt/h^2 = 0.768 violates the diffusion limit.
        # The smooth clean rollout still completes because grid-scale modes
        # start at round-off; the noisy rollout reveals the growth.
        c = self.c
        nu = 0.3
        u0 = 0.5 + 0.1 * np.sin(2 * np.pi * (np.arange(c.num_cells) + 0.5) / c.num_cells)
        u = torch.tensor(u0[None])
        viscosity = torch.tensor([nu])
        gains = {}
        for name, dt in [
            ("Explicit", 0.04),
            ("Explicit", 0.01),
            ("Semi-implicit", 0.04),
            ("Implicit", 0.04),
        ]:
            solver = BurgersSolver(name, self.s)
            clean = solver.rollout(u, viscosity, dt)
            self.assertEqual(clean["status"], "complete")
            status, gain = noise_response(
                solver, u0, nu, dt, None, c.noise_level, 11, clean["trajectory"]
            )
            gains[name, dt] = gain
        self.assertGreater(gains["Explicit", 0.04], c.noise_gain_limit)
        for key in [("Explicit", 0.01), ("Semi-implicit", 0.04), ("Implicit", 0.04)]:
            self.assertLessEqual(gains[key], 1.0)

    def test_selection_rejects_an_accurate_but_noise_unstable_step(self):
        rows = []
        for dt, error, gain in [(0.04, 0.2, 1e3), (0.02, 0.05, 40.0), (0.01, 0.04, 0.6)]:
            for profile in (0, 1):
                rows.append(
                    {
                        "dt": dt,
                        "profile": profile,
                        "status": "complete",
                        "error": error,
                        "noise_status": "complete",
                        "noise_gain": gain,
                    }
                )
        table = pd.DataFrame(rows)
        result = select_step(table, ExperimentConfig())
        self.assertEqual((result["dt"], result["accuracy_only_dt"]), (0.01, 0.02))
        self.assertAlmostEqual(result["max_noise_gain"], 0.6)
        table.loc[table.dt == 0.01, "noise_status"] = "numerical breakdown"
        result = select_step(table, ExperimentConfig())
        self.assertFalse(result["qualified"])
        self.assertTrue(np.isnan(result["dt"]))


if __name__ == "__main__":
    unittest.main()

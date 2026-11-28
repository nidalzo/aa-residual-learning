"""Fourier reference trajectories, conservative averaging, and refinement checks."""

import time

import numpy as np
import pandas as pd


class SpectralReference:
    def __init__(self, config):
        self.config = config

    def initial_profile(self, seed, x):
        """Reuse the same random continuous profile at every reference resolution."""
        rng = np.random.default_rng(seed)
        modes = np.arange(1, 5)
        a = rng.normal(size=4) / modes**1.3
        b = rng.normal(size=4) / modes**1.3
        dense = np.arange(8192) / 8192
        raw_dense = (
            a[:, None] * np.sin(2 * np.pi * modes[:, None] * dense)
            + b[:, None] * np.cos(2 * np.pi * modes[:, None] * dense)
        ).sum(0)
        amplitude, mean = rng.uniform(0.65, 1.0), rng.uniform(-0.08, 0.08)
        x_unit = x / self.config.length
        raw = (
            a[:, None] * np.sin(2 * np.pi * modes[:, None] * x_unit)
            + b[:, None] * np.cos(2 * np.pi * modes[:, None] * x_unit)
        ).sum(0)
        return mean + amplitude * raw / np.max(np.abs(raw_dense))

    def etd_coefficients(self, nf, nu, dt):
        """ETDRK4 coefficients evaluated using the notebook's contour formula."""
        k = 2 * np.pi * np.fft.fftfreq(nf, d=self.config.length / nf)
        linear = -nu * k**2
        E, E2 = np.exp(dt * linear), np.exp(dt * linear / 2)
        roots = np.exp(1j * np.pi * (np.arange(32) + 0.5) / 32)
        z = dt * linear[:, None] + roots[None, :]
        Q = dt * np.real(np.mean((np.exp(z / 2) - 1) / z, axis=1))
        f1 = dt * np.real(np.mean((-4 - z + np.exp(z) * (4 - 3 * z + z * z)) / z**3, axis=1))
        f2 = dt * np.real(np.mean((2 + z + np.exp(z) * (-2 + z)) / z**3, axis=1))
        f3 = dt * np.real(np.mean((-4 - 3 * z - z * z + np.exp(z) * (4 - z)) / z**3, axis=1))
        mask = np.abs(np.fft.fftfreq(nf) * nf) < nf / 3
        return k, linear, E, E2, Q, f1, f2, f3, mask

    def restrict_fourier(self, v, k, nf):
        """Integrate the Fourier interpolant over cells, then average blocks."""
        hf = self.config.length / nf
        multiplier = np.sinc(k * hf / (2 * np.pi)) * np.exp(1j * k * hf / 2)
        fine = np.fft.ifft(v * multiplier).real
        return fine.reshape(self.config.num_cells, nf // self.config.num_cells).mean(axis=1)

    def trajectory(self, seed, nu, nf=None, dt=None):
        c = self.config
        nf = c.reference_cells if nf is None else nf
        dt = c.reference_dt if dt is None else dt
        if nf % c.num_cells:
            raise ValueError("The reference grid must be a multiple of the coarse grid.")
        k, _, E, E2, Q, f1, f2, f3, mask = self.etd_coefficients(nf, nu, dt)
        v = np.fft.fft(self.initial_profile(seed, np.arange(nf) * c.length / nf)) * mask
        save_every = round(c.sample_dt / dt)
        if not np.isclose(save_every * dt, c.sample_dt):
            raise ValueError("Reference step must divide sample_dt.")
        face_indices = ((np.arange(c.num_cells) + 1) * (nf // c.num_cells)) % nf
        values, fluxes = [], []

        def nonlinear(w):
            u = np.fft.ifft(w).real
            return -0.5j * k * np.fft.fft(u**2) * mask

        def save(w):
            values.append(self.restrict_fourier(w, k, nf))
            u = np.fft.ifft(w).real
            flux_hat = 0.5 * np.fft.fft(u**2) * mask - nu * 1j * k * w
            fluxes.append(np.fft.ifft(flux_hat).real[face_indices])

        save(v)
        for step in range(1, round(c.final_time / dt) + 1):
            Nv = nonlinear(v)
            av = E2 * v + Q * Nv
            Na = nonlinear(av)
            bv = E2 * v + Q * Na
            Nb = nonlinear(bv)
            cv = E2 * av + Q * (2 * Nb - Nv)
            Nc = nonlinear(cv)
            v = (E * v + f1 * Nv + 2 * f2 * (Na + Nb) + f3 * Nc) * mask
            if step % save_every == 0:
                save(v)
        return {"seed": seed, "nu": nu, "u": np.asarray(values), "flux": np.asarray(fluxes)}

    def make_dataset(self):
        c = self.config
        start = time.perf_counter()
        data = {
            split: [self.trajectory(seed, nu) for seed in seeds for nu in c.viscosities]
            for split, seeds in c.profile_seeds.items()
        }
        return data, time.perf_counter() - start

    def audit(self, data):
        """Run the combined and separate space/time checks from the notebook."""
        c = self.config
        rows = []
        start = time.perf_counter()

        def compare(base, nf, dt, label):
            refined = self.trajectory(base["seed"], base["nu"], nf, dt)
            idx = c.output_indices[1:]
            state_error = np.linalg.norm(refined["u"][idx] - base["u"][idx]) / np.linalg.norm(
                refined["u"][idx]
            )
            flux_error = np.linalg.norm(refined["flux"] - base["flux"]) / np.linalg.norm(
                refined["flux"]
            )
            rows.append(
                {
                    "seed": base["seed"],
                    "nu": base["nu"],
                    "check": label,
                    "state error": state_error,
                    "flux error": flux_error,
                }
            )

        for case in data["test"]:
            compare(case, 2 * c.reference_cells, c.reference_dt / 2, "double grid + half step")
        for split in ("train", "test"):
            seed = c.profile_seeds[split][0]
            for nu in c.viscosities:
                base = next(x for x in data[split] if x["seed"] == seed and x["nu"] == nu)
                compare(base, 2 * c.reference_cells, c.reference_dt, f"{split}: space only")
                compare(base, c.reference_cells, c.reference_dt / 2, f"{split}: time only")
        refinement = pd.DataFrame(rows)
        if refinement["state error"].max() >= 5e-4:
            raise RuntimeError("Reference state refinement error is too large for this pilot.")
        if refinement["flux error"].max() >= 5e-3:
            raise RuntimeError("Reference flux labels need further refinement.")

        # The derivative averaged over each cell equals its face-flux difference.
        nf = c.reference_cells
        nu = 0.02
        k, _, *_, mask = self.etd_coefficients(nf, nu, c.reference_dt)
        v = np.fft.fft(self.initial_profile(0, np.arange(nf) * c.length / nf)) * mask
        jhat = 0.5 * np.fft.fft(np.fft.ifft(v).real ** 2) * mask - nu * 1j * k * v
        rate_from_integral = self.restrict_fourier(-1j * k * jhat, k, nf)
        faces = np.fft.ifft(jhat).real[((np.arange(c.num_cells) + 1) * (nf // c.num_cells)) % nf]
        rate_from_faces = -(faces - np.roll(faces, 1)) / c.h
        identity_error = np.max(np.abs(rate_from_integral - rate_from_faces))
        if identity_error >= 1e-10:
            raise RuntimeError("Conservative restriction identity failed.")
        return refinement, float(identity_error), time.perf_counter() - start

"""Reference caching, exact re-averaging to several meshes, and audits."""

from dataclasses import replace
from pathlib import Path
import time
import json
import numpy as np
from .reference import SpectralReference


class ReferenceData:
    def __init__(self, config, folder):
        self.config = config
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        # Generate at the largest comparison mesh once. Smaller cell averages
        # are exact block averages; face fluxes are sampled at matching faces.
        self.mesh = max(config.baseline_meshes)
        self.reference = SpectralReference(
            replace(config, num_cells=self.mesh, baseline_meshes=(self.mesh,))
        )
        self.costs = {}

    def case(self, seed, nu, mesh, horizon=None):
        c = self.config
        horizon = c.final_time if horizon is None else horizon
        path = self.folder / f"p{seed}_v{nu:.9g}_T{horizon:.9g}.npz"
        if not path.exists() or not path.with_suffix(".json").exists():
            start = time.perf_counter()
            ref = SpectralReference(
                replace(c, num_cells=self.mesh, baseline_meshes=(self.mesh,), final_time=horizon)
            )
            result = ref.trajectory(seed, nu)
            np.savez_compressed(path, u=result["u"], flux=result["flux"])
            path.with_suffix(".json").write_text(
                json.dumps({"generation_seconds": time.perf_counter() - start})
            )
        with np.load(path, allow_pickle=False) as data:
            q = self.mesh // mesh
            if self.mesh % mesh:
                raise ValueError("Requested mesh must divide cached mesh.")
            u = data["u"].reshape(-1, mesh, q).mean(axis=-1)
            flux = data["flux"][:, q - 1 :: q]
        return {"seed": seed, "nu": nu, "u": u, "flux": flux}

    def split(self, name, mesh):
        return [
            self.case(seed, nu, mesh)
            for seed in self.config.profile_seeds[name]
            for nu in self.config.viscosities
        ]

    def prepare(self):
        for split in ("train", "validation", "test"):
            start = time.perf_counter()
            for seed in self.config.profile_seeds[split]:
                for nu in self.config.viscosities:
                    self.case(seed, nu, self.mesh)
            # Persist original generation charges even after an interrupted run
            # resumes from cached bytes. Cache reads must not erase offline cost.
            self.costs[split] = sum(
                json.loads(
                    (
                        self.folder / f"p{seed}_v{nu:.9g}_T{self.config.final_time:.9g}.json"
                    ).read_text()
                )["generation_seconds"]
                for seed in self.config.profile_seeds[split]
                for nu in self.config.viscosities
            )
        return self.costs

    def audit(self):
        """Refine validation references; no choice is made using final test data."""
        c = self.config
        rows = []
        for seed in c.profile_seeds["validation"][: c.diagnostic_profiles]:
            for nu in c.viscosities:
                base = self.case(seed, nu, c.num_cells)
                for factor_grid, factor_step, label in [
                    (2, 1, "space"),
                    (1, 0.5, "time"),
                    (2, 0.5, "both"),
                ]:
                    ref = SpectralReference(c).trajectory(
                        seed, nu, c.reference_cells * factor_grid, c.reference_dt * factor_step
                    )
                    state = np.linalg.norm(base["u"] - ref["u"]) / np.linalg.norm(ref["u"])
                    flux = np.linalg.norm(base["flux"] - ref["flux"]) / np.linalg.norm(ref["flux"])
                    rows.append(
                        {
                            "profile": seed,
                            "nu": nu,
                            "check": label,
                            "state_relative_error": state,
                            "flux_relative_error": flux,
                        }
                    )
                    if state > 1e-6 or flux > 1e-5:
                        raise RuntimeError("Reference refinement tolerance exceeded.")
        return rows

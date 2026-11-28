"""Settings for a direct computational comparison of learned and unlearned schemes."""

from dataclasses import dataclass, field, asdict
import numpy as np


@dataclass
class ExperimentConfig:
    length: float = 1.0
    num_cells: int = 32
    baseline_meshes: tuple = (32,)
    reference_cells: int = 512
    final_time: float = 0.32
    long_time: float = 0.96
    reference_dt: float = 0.0003125
    sample_dt: float = 0.00125
    output_dt: float = 0.04
    viscosities: tuple = (0.005, 0.02, 0.12)
    substeps: tuple = (1, 2, 4, 8, 16, 32, 64)
    error_target: float = 0.10
    # Step selection also requires a stable response to a small initial noise:
    # zero-mean Gaussian noise with norm noise_level * ||u0|| may grow by at
    # most noise_gain_limit, i.e. 0.1% noise may move the rollout by <= 1%.
    noise_level: float = 1e-3
    noise_gain_limit: float = 10.0
    noise_seed: int = 50_000
    profile_seeds: dict = field(
        default_factory=lambda: {
            "train": tuple(range(32)),
            "validation": tuple(range(100, 116)),
            "test": tuple(range(2000, 2064)),
        }
    )
    training_seeds: tuple = (314, 315, 316, 317, 318)
    pretrain_epochs: int = 200
    pretrain_batch_size: int = 2048
    fixed_speed: float = 1.25
    timing_repeats: int = 5
    timing_seed: int = 901
    diagnostic_profiles: int = 2
    stability_profiles: int = 4
    perturbation_sizes: tuple = (1e-6, 1e-4)
    quick_run: bool = False

    @property
    def h(self):
        return self.length / self.num_cells

    @property
    def sample_times(self):
        return np.arange(round(self.final_time / self.sample_dt) + 1) * self.sample_dt

    @property
    def output_indices(self):
        return np.arange(0, len(self.sample_times), round(self.output_dt / self.sample_dt))

    @property
    def dts(self):
        return tuple(self.output_dt / s for s in self.substeps)

    def validate(self):
        if self.num_cells < 6 or self.num_cells % 2 or self.reference_cells % self.num_cells:
            raise ValueError(
                "The coarse mesh must be even, at least six cells, and divide the reference grid."
            )
        if tuple(self.baseline_meshes) != (self.num_cells,):
            raise ValueError("This study compares schemes on one common coarse mesh.")
        for x, y in [
            (self.sample_dt, self.reference_dt),
            (self.output_dt, self.sample_dt),
            (self.final_time, self.output_dt),
            (self.long_time, self.output_dt),
        ]:
            if x <= 0 or y <= 0 or not np.isclose(x / y, round(x / y)):
                raise ValueError("Time intervals must be positive and aligned.")
        if self.long_time < self.final_time or self.error_target <= 0:
            raise ValueError("Invalid horizon or error target.")
        if not 0 < self.noise_level < 1 or self.noise_gain_limit < 1:
            raise ValueError(
                "The noise level must lie in (0, 1) and the gain limit must be at least one."
            )
        split_names = ("train", "validation", "test")
        groups = [set(self.profile_seeds[k]) for k in split_names]
        if any(not g for g in groups) or any(
            groups[i] & groups[j] for i in range(3) for j in range(i)
        ):
            raise ValueError("The profile splits must be nonempty and disjoint.")
        if any(len(groups[j]) != len(self.profile_seeds[k]) for j, k in enumerate(split_names)):
            raise ValueError("Profile seeds must not be duplicated.")
        if set(self.profile_seeds["test"]) & set(range(200, 204)):
            raise ValueError("The previously inspected test profiles are not final test data.")
        if not self.training_seeds or len(set(self.training_seeds)) != len(self.training_seeds):
            raise ValueError("Independent training seeds must be unique.")
        if any(nu <= 0 for nu in self.viscosities) or len(set(self.viscosities)) != len(
            self.viscosities
        ):
            raise ValueError("Viscosities must be distinct and positive.")
        if any(s < 1 or int(s) != s for s in self.substeps) or len(set(self.substeps)) != len(
            self.substeps
        ):
            raise ValueError("Step divisors must be distinct positive integers.")
        if (
            min(
                self.pretrain_epochs,
                self.pretrain_batch_size,
                self.timing_repeats,
                self.diagnostic_profiles,
                self.stability_profiles,
            )
            < 1
        ):
            raise ValueError("Training, timing and diagnostic counts must be positive.")
        return self

    def to_dict(self):
        return asdict(self)

    @classmethod
    def quick(cls):
        return cls(
            num_cells=8,
            baseline_meshes=(8,),
            reference_cells=128,
            viscosities=(0.12,),
            substeps=(1, 2, 4),
            error_target=0.30,
            profile_seeds={
                "train": (0, 1),
                "validation": (100, 101),
                "test": (2000, 2001, 2002, 2003),
            },
            training_seeds=(314, 315),
            pretrain_epochs=3,
            timing_repeats=2,
            diagnostic_profiles=1,
            stability_profiles=1,
            perturbation_sizes=(1e-6,),
            quick_run=True,
        )

"""Experiment settings. The defaults reproduce the supplied notebook's setup."""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ExperimentConfig:
    length: float = 1.0
    num_cells: int = 32
    reference_cells: int = 512
    final_time: float = 0.32
    reference_dt: float = 0.0003125
    sample_dt: float = 0.00125
    output_dt: float = 0.04
    viscosities: tuple = (0.005, 0.02, 0.12)
    rusanov_speed: float = 1.25
    substeps: tuple = (1, 2, 4, 8, 16, 32, 64)
    targets: tuple = (0.05, 0.10, 0.20)
    primary_target: float = 0.10
    profile_seeds: dict = field(default_factory=lambda: {
        'train': tuple(range(12)),
        'validation': tuple(range(100, 104)),
        'test': tuple(range(200, 204)),
    })
    seed: int = 314
    window: float = 0.02
    training_steps: dict = field(default_factory=lambda: {
        'Explicit': (0.00125, 0.0025),
        'Semi-implicit': (0.005, 0.01, 0.02),
        'Implicit': (0.005, 0.01, 0.02),
    })
    pretrain_epochs: int = 200
    pretrain_batch_size: int = 2048
    adaptation_updates: int = 100
    adaptation_check_interval: int = 20
    adaptation_batch_size: int = 4
    anchor_weight: float = 1e-4
    timing_repeats: int = 5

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

    @property
    def window_index(self):
        return round(self.window / self.sample_dt)

    def validate(self):
        """Fail early when a changed setting would misalign snapshots or stencils."""
        if self.num_cells < 6 or self.num_cells % 2:
            raise ValueError('num_cells must be even and at least 6 for the six-cell stencil.')
        if self.reference_cells % self.num_cells:
            raise ValueError('reference_cells must be a multiple of num_cells.')
        for numerator, denominator, label in [
            (self.final_time, self.sample_dt, 'final_time / sample_dt'),
            (self.sample_dt, self.reference_dt, 'sample_dt / reference_dt'),
            (self.output_dt, self.sample_dt, 'output_dt / sample_dt'),
            (self.final_time, self.output_dt, 'final_time / output_dt'),
            (self.window, self.sample_dt, 'window / sample_dt'),
        ]:
            if not np.isclose(numerator / denominator, round(numerator / denominator)):
                raise ValueError(f'{label} must be an integer.')
        if self.final_time < 160 * self.sample_dt + self.window:
            raise ValueError('final_time is too short for the fixed validation windows.')
        if self.primary_target not in self.targets:
            raise ValueError('primary_target must appear in targets.')
        if not self.substeps or any(s < 1 or int(s) != s for s in self.substeps):
            raise ValueError('substeps must contain positive integers.')
        for solver, sizes in self.training_steps.items():
            for dt in sizes:
                if not np.isclose(self.window / dt, round(self.window / dt)):
                    raise ValueError(f'Training step {dt} for {solver} must divide the window.')
        if self.pretrain_epochs < 1 or self.adaptation_updates < 0 or self.adaptation_check_interval < 1:
            raise ValueError('Training epochs/check interval must be positive; updates must be nonnegative.')
        if self.timing_repeats < 1:
            raise ValueError('timing_repeats must be positive.')
        if any(not self.profile_seeds.get(name) for name in ('train', 'validation', 'test')):
            raise ValueError('Each data split needs at least one profile.')
        split_sets = [set(self.profile_seeds[name]) for name in ('train', 'validation', 'test')]
        if any(split_sets[i] & split_sets[j] for i in range(3) for j in range(i+1, 3)):
            raise ValueError('Profile seeds must be disjoint across the data splits.')
        if not self.viscosities or any(nu <= 0 for nu in self.viscosities):
            raise ValueError('Viscosities must be positive.')

    @classmethod
    def quick(cls):
        """A smaller smoke test. These settings are not the scientific experiment."""
        return cls(num_cells=8, reference_cells=128, viscosities=(0.12,),
                   substeps=(1, 8, 64), targets=(0.05, 0.10, 0.30), primary_target=0.30,
                   profile_seeds={'train': (0, 1), 'validation': (100,), 'test': (200,)},
                   pretrain_epochs=2, adaptation_updates=2,
                   adaptation_check_interval=1, timing_repeats=1)

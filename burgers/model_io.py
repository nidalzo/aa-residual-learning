"""Load a saved collection of trained models for further simulations."""
from pathlib import Path

import torch

from .config import ExperimentConfig
from .solvers import BurgersSolver
from .spatial import FluxNetwork, SpatialOperator


class ModelBundle:
    def __init__(self, config, spatial, shared, native):
        self.config, self.spatial = config, spatial
        self.shared, self.native = shared, native

    @classmethod
    def load(cls, path):
        """Restore model weights and the training-only normalization statistics."""
        checkpoint = torch.load(Path(path), map_location='cpu', weights_only=True)
        config = ExperimentConfig(**checkpoint['config'])
        config.validate()
        spatial = SpatialOperator(config)
        spatial.set_normalization(checkpoint['x_mean'], checkpoint['x_scale'],
                                  checkpoint['y_mean'], checkpoint['y_scale'])
        shared = FluxNetwork()
        shared.load_state_dict(checkpoint['shared'])
        shared.eval()
        native = {}
        for name, weights in checkpoint['native'].items():
            model = FluxNetwork()
            model.load_state_dict(weights)
            model.eval()
            native[name] = model
        return cls(config, spatial, shared, native)

    def solver(self, name):
        return BurgersSolver(name, self.spatial)

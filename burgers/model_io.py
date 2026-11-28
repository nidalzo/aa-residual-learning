"""Restore a shared model for inference, independently of experiment execution."""

from dataclasses import dataclass
import torch
from .config import ExperimentConfig
from .spatial import SpatialOperator, FluxNetwork
from .solvers import BurgersSolver


@dataclass
class ModelBundle:
    config: ExperimentConfig
    spatial: SpatialOperator
    shared: FluxNetwork

    @classmethod
    def load(cls, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if "model" not in state:
            raise ValueError(
                "This is a historical checkpoint. Load it with legacy/original_project instead."
            )
        config = ExperimentConfig(**state["config"]).validate()
        spatial = SpatialOperator(config)
        spatial.set_normalization(**state["normalization"])
        model = FluxNetwork()
        model.load_state_dict(state["model"])
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return cls(config, spatial, model)

    def solver(self, name):
        return BurgersSolver(name, self.spatial)

"""The same elementary schemes, with the shared correction switched on or off."""

from dataclasses import dataclass
from .spatial import SpatialOperator
from .solvers import BurgersSolver, SOLVER_NAMES


@dataclass
class Method:
    flux: str
    learning: str
    solver_name: str
    training_seed: int
    solver: BurgersSolver
    model: object = None

    @property
    def identifier(self):
        return f"{self.flux}_{self.solver_name}_{self.learning}_seed{self.training_seed}"

    def metadata(self):
        return {
            "method": self.identifier,
            "flux": self.flux,
            "learning": self.learning,
            "solver": self.solver_name,
            "training_seed": self.training_seed,
        }


def make_methods(config, fitted):
    methods = []
    for flux in ("godunov", "fixed_rusanov"):
        spatial = SpatialOperator(config, flux)
        for solver in SOLVER_NAMES:
            methods.append(Method(flux, "none", solver, -1, BurgersSolver(solver, spatial)))
    for seed, (model, spatial) in fitted.items():
        for solver in SOLVER_NAMES:
            methods.append(
                Method("godunov", "shared", solver, seed, BurgersSolver(solver, spatial), model)
            )
    return methods

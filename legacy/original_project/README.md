# Burgers solver and learned flux: object-oriented project

This project converts `burgers_solver_learning_experiment (1).ipynb` into Python modules. It solves the periodic viscous Burgers equation

\[
u_t + \partial_x(u^2/2) = \nu\,u_{xx}
\]

and compares explicit, semi-implicit, and implicit solvers, each with and without a learned flux. It also retains the shared-network and MUSCL controls, validation-first step selection, reference and derivative checks, stability diagnostics, and timing comparisons from the notebook.

## Files

| File | Purpose |
|---|---|
| `main.py` | Command-line entry point |
| `burgers/config.py` | All default numerical and training settings |
| `burgers/reference.py` | Fourier/ETDRK4 reference solver, cell averaging, and reference audits |
| `burgers/spatial.py` | Conservative spatial operator, Rusanov/MUSCL fluxes, network and Jacobian |
| `burgers/solvers.py` | Explicit Euler, semi-implicit Euler, backward Euler, and trajectory simulation |
| `burgers/training.py` | Shared pretraining, derivative checks, and solver-specific adaptation |
| `burgers/experiment.py` | Validation, test sweeps, controls, cost comparisons, and CSV export |
| `burgers/plots.py` | Saves figures from the experiment |
| `burgers/model_io.py` | Restores saved networks for further simulations |
| `tests/test_numerics.py` | Small independent numerical checks |
| `notebook_explanations.md` | Original notebook's mathematical explanations and recorded interpretation |

## Installation

Use Python 3.10 or newer. From a terminal in this project folder:

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# Windows Command Prompt
.venv\Scripts\activate.bat
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The computation uses the CPU, one thread, and double precision, as in the notebook. PyTorch installation can take a few minutes. No external dataset is needed.

## Running

First check that the project runs:

```bash
python main.py --quick
```

This deliberately small smoke test uses 8 coarse cells, one viscosity, one validation profile, one test profile, two training epochs, two adaptation updates, three candidate time steps, and a 30% primary target. Its outputs go to `burgers_quick_results/`. **Do not use the quick run for scientific conclusions.**

Run the complete experiment with the original notebook's defaults:

```bash
python main.py
```

Results are written to `burgers_results/`. The full run takes longer: it generates 60 reference trajectories, refines all 12 test cases and selected training/test cases, trains four networks, and runs the full validation and test sweeps. A status line is printed for each major stage. The test sweep contains 756 configurations/trajectories/step combinations. Execution time depends on the machine.

Optional arguments:

```bash
python main.py --output my_results
python main.py --quick --no-plots
```

To run the numerical checks:

```bash
python -m unittest discover -s tests -v
```

## Results and interpretation

Each run writes CSV tables, `run_metadata.json`, `trained_networks.pt`, and a `figures/` folder. Key tables are:

- `refinement.csv` and `gradient_audit.csv`: checks of reference accuracy and training derivatives.
- `pretraining_history.csv`, `adaptation_history.csv`, and `adaptation_cost.csv`: training and checkpoint selection.
- `validation.csv`, `schedules.csv`, and `test.csv`: all candidate runs, the time steps frozen on validation, and the test sweep. Failed runs have infinite error.
- `matched_accuracy.csv`: test error and runtime at each validation-selected accuracy target. `primary_summary.csv`, `shared_control_summary.csv`, and `small_step_median_error_percent.csv` give convenient views of the main and shared-model comparisons.
- `classical_control.csv`, `stability.csv`, and `stress.csv`: MUSCL control and additional stability diagnostics.
- `costs.csv` and `break_even.csv`: measured costs and the notebook's training-only amortization comparison.

The original notebook's explanations and its previously recorded numbers are preserved in `notebook_explanations.md`; those numbers describe that particular notebook execution. A new run must be interpreted from its own output. Runtime measurements and validation-selected time steps may vary across hardware, software versions, and runs.

## Reusing a trained model

After a complete or quick run, load its settings, normalization statistics, and model weights:

```python
from burgers.model_io import ModelBundle
from burgers.reference import SpectralReference

bundle = ModelBundle.load('burgers_results/trained_networks.pt')
reference = SpectralReference(bundle.config)
case = reference.trajectory(seed=200, nu=0.12)
solver = bundle.solver('Semi-implicit')
result = solver.simulate(case, dt=0.005, model=bundle.native['Semi-implicit'])

print(result['status'], result['error'])
print(result['trajectory'].shape)
```

Use the directory for the run you actually performed. `simulate` expects a reference case in the same format returned by `SpectralReference.trajectory`; it uses the reference to compute the relative space-time error. Select a step that lands on every configured output time. `bundle.shared` is the shared network; pass `model=None` for the unlearned solver.

To change experimental settings, edit or instantiate `ExperimentConfig` in `burgers/config.py`. Keep the sample times, training windows, and candidate time steps aligned; the configuration validates these relationships. Changes to grids or training budgets constitute a different experiment and should be reported as such.

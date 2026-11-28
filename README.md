# Conservative flux learning for Burgers' equation

## Computational study

This project compares explicit Euler, semi-implicit Euler and backward Euler
with and without one shared learned spatial correction. The main comparison
uses the same coarse mesh, Godunov flux and physical problem on both sides.
The original unlearned fixed-speed Rusanov schemes are also evaluated and
identified separately. There is no solver-specific network and no MUSCL method
in the active study.

The study follows six stages: reference data, shared training, validation step
selection with an accuracy and noise-robustness check, final accuracy and
repeated timing, initial-perturbation and long-time checks, then tables and
figures. Each stage corresponds to one clearly named method in
`burgers/study.py`.

## Fixed setup

| Item | Value |
|---|---|
| Domain | Periodic interval of length 1 |
| Coarse mesh | 32 cell averages |
| Reference | 512-node dealiased Fourier method with ETDRK4 |
| Reference step | 0.0003125 |
| Main / longer horizon | 0.32 / 0.96 |
| Viscosities | 0.005, 0.02, 0.12 |
| Profile shapes | 32 training, 16 validation, 64 final test |
| Training seeds | 314, 315, 316, 317, 318 |
| Network | 7-32-32-1, tanh; 1,345 parameters |
| Training | Adam, learning rate 0.003, 200 epochs |
| Step selection | Largest step meeting the 10% target on every validation profile and passing the noise check |
| Noise check | Zero-mean Gaussian initial noise of 0.1% of the state norm; the noisy rollout may deviate from the clean one by at most 10 times the noise (perturbation gain at most 10) |
| Final timing | One warm-up, five measured repetitions per profile, randomized method order |
| Arithmetic | CPU, one thread, float64 |

Five fitted models repeat the same training problem. They are not five
independent reference datasets. The 64 profile shapes, rather than frames or
timing repetitions, supply the independent test cases at each viscosity.

## Noise-robust step selection

A smooth initial profile can hide an unstable time step. Its grid-scale modes
start at round-off level, so they can grow at every step and still remain
invisible at the end of a short rollout. Such a step can meet the accuracy
target on clean data while a small change to the initial state would grow far
beyond it. A stable step instead gives a solution very close to the clean one
when a little noise is added.

Validation therefore repeats every complete candidate rollout from the same
initial state plus seeded zero-mean Gaussian noise with norm 0.1% of the state
norm. The perturbation gain is the largest noisy-minus-clean difference at the
eight observation times divided by the initial noise norm. A step qualifies
only if it meets the 10% target and its gain is at most 10 on every validation
profile; 0.1% noise may therefore move the rollout by at most 1%. The resolved
reference itself damps this noise (gain at most 0.77). The check removes
explicit Euler at viscosity 0.02 with step 0.02, which met the target on clean
data but gave validation noise gains of 29 to 55; it now uses step 0.01. The
frozen schedules are identical for every gain limit from 0.83 to 28.9.

## Execution

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python main.py --output results/reproduction
```

An interrupted run resumes with identical code and settings:

```bash
python main.py --output results/computation_study --resume
```

A short verification configuration is available with `--quick`. Verification
results are kept separate from the complete study. The exact full configuration
is recorded in `study_config.json` and each run's metadata.

```bash
python main.py --quick --output results/quick_check
```

## Result files

| File | Content |
|---|---|
| `data_costs.csv` | Reference-data generation times, separated by split |
| `reference_audit.csv` | Reference changes under space/time refinement |
| `training_history.csv` | Training and validation flux losses by epoch and seed |
| `training_costs.csv` | One fit time and selected epoch per network |
| `validation.csv` | Every candidate step and validation profile, with noisy-rollout status and gain |
| `schedules.csv` | Frozen largest accurate and noise-robust step per method and viscosity, with the accuracy-only step for comparison |
| `test.csv` | Accuracy, failures and work counts at frozen steps |
| `timing_repeats.csv` | All individual measured repetitions and their order |
| `case_results.csv` | Per-profile accuracy and average timing |
| `summary.csv` | Means, medians, standard deviations, pass counts and timing intervals |
| `paired_differences.csv` | Paired error reductions and time savings on matching profiles |
| `break_even.csv` | Data-plus-training cost and payback against each unlearned baseline |
| `perturbations.csv` | Measured difference growth from small initial changes |
| `long_horizon.csv`, `long_horizon_series.csv` | Extended-rollout errors and energy |
| `models/`, `trajectories/`, `figures/` | Trained models, actual selected trajectories and plots |

`complete` means that a rollout reached the horizon and passed basic numerical
checks. Accuracy is assessed separately. A missing validation schedule is not
called a divergence. Failed cases remain in the tables, and failed timing
repetitions are not silently discarded.

## Payback definition

Initial cost is training and validation reference-data generation plus one
network fit. Mean time saved per rollout is the unlearned mean time minus the
learned mean time. The payback count is the initial cost divided by this saving,
rounded upward. It is reported only when both compared methods meet the stated
accuracy requirement and the saving is positive.

Both the corresponding unlearned Godunov scheme and the original unlearned
Rusanov scheme are identified in the table. The former isolates the learning
effect. The latter measures the combined change from the original scheme.
Both use the same payback formula. Each row describes repeatedly using one
fitted network; preparation costs are not added across alternative rows.

## Documentation and preserved work

`reports/decision_history.pdf` records the complete development of the problem,
data, fluxes, training, experiments and final scope. Its editable source is
`docs/decision_history.md`. `docs/computational_method.md` defines the current
metrics and cost calculation.

The original project and supplied results are retained unchanged in `legacy/`.
The previously prepared complete project is also retained in
`archive/previous_project.zip`. The executed study that used the accuracy-only
step rule is retained in `archive/superseded_accuracy_only_study.zip`; its
schedules include the unstable step removed by the noise check. The GitHub
repository as it stood before this update (commit `c95d2c9`) is retained as a
byte-exact download in `archive/original_github_repository.zip`; it also holds
the original documentation PDF, the trained networks and full-resolution
figures. The active source has been shortened to the direct study described
above. Historical outputs are not relabeled as results of the current study.

The executed complete study is retained in `results/computation_study/`. A
separate `results/reproduction/` directory keeps an independent run from
overwriting those measurements. The PDF can be rebuilt from the editable
history and executed tables with:

```bash
python -m pip install -r requirements_reports.txt
python tools/build_history.py
```

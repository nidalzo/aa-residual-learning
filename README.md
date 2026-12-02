# Conservative flux learning for Burgers' equation

The repository holds one complete computational study (`burgers/`, `main.py`,
`results/computation_study/`) and one follow-up experiment on an unseen
viscosity (`experiments/dimensionless_network/`). Both are documented in
`reports/`.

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
| `run_metadata.json`, `progress.json`, `STATUS.txt`, `full_run.log` | Configuration, source hash and environment; completed stages; run status; console log of the complete run |

The reference data are cached in `reference_cache/`, which Git does not track;
any run regenerates missing cases from the recorded seeds (about 0.12 s per case).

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

## Held-out-viscosity experiment

`experiments/dimensionless_network/` asks whether the learned flux works at a
viscosity it never saw when it is written in dimensionless variables. On the
fixed grid the scaling (u, ν, t) → (a u, a ν, t/a) maps solutions to solutions,
and the dimensionless network respects it exactly: it sees the stencil divided
by its largest magnitude U and the local cell Reynolds number U h/ν, and its
output is multiplied by U². Networks are trained on ν = 0.005 and 0.12 only,
with the main study's data, network, optimizer, budget and seeds, and tested on
the 64 final profiles at all three viscosities.

| At ν = 0.02 (held out) | Median rollout error | Face-flux error |
|---|---|---|
| Unlearned Godunov scheme | 5.01% | 1 |
| Main-study formulation, trained without 0.02 | 2.72% | 1.20 |
| Dimensionless network, trained without 0.02 | 0.41% | 0.094 |
| Main-study network, trained with 0.02 | 0.13% | 0.027 |

The result rests on one held-out viscosity and one draw of training profiles.
`reports/held_out_viscosity_experiment.pdf` gives the exact setup, all results,
the statistical assessment and a design for stronger evidence.

```bash
python experiments/dimensionless_network/run_experiment.py   # about 5 minutes
python experiments/dimensionless_network/plots.py
python tools/held_out_statistics.py results/held_out_statistics   # statistics of the report
```

The experiment reads the main study's models and reference cache and changes
nothing outside its own `results/` and `plots/` folders.

## Documentation

| File | Content |
|---|---|
| `reports/decision_history.pdf` | Development of the problem, data, fluxes, training, experiments and final scope, with the executed tables; source `docs/decision_history.md`, built by `tools/build_history.py` |
| `docs/computational_method.md` | Current metrics and cost calculation |
| `reports/held_out_viscosity_experiment.pdf` | Held-out-viscosity experiment: setup, results and statistics |
| `CHANGELOG.md` | Versions of the project |
| `verification/README.md` | What was checked and where the records are |

Earlier material (the original code and its supplied results, the project
before the direct study, the superseded accuracy-only study and the original
GitHub repository) was removed from the working tree in version 3.2 and remains
in the Git history. Historical outputs are not relabeled as results of the
current study.

The decision-history PDF can be rebuilt from its source and the executed tables:

```bash
python -m pip install -r requirements_reports.txt
python tools/build_history.py
```

## Repository layout

```text
burgers/                       numerical source of the complete study
main.py                        runs the complete study
study_config.json              exact configuration of the complete study
results/computation_study/     executed complete study (tables, models, figures)
experiments/dimensionless_network/
    dimensionless.py           dimensionless flux, training formulations
    run_experiment.py          held-out-viscosity experiment
    plots.py                   its figures
    results/, plots/           its outputs
tests/                         unit tests
tools/                         run reconciliation, manifest, PDF builder, statistics
docs/, reports/                documentation and PDF reports
verification/                  check records and file manifest
assets/fonts/                  fonts for the PDF reports
```

## Verification

```bash
python -m unittest discover -s tests -v
python tools/verify_run.py
python tools/build_manifest.py
```

`tools/verify_run.py` re-checks the complete study against its recorded source
hash, re-applies the step rule to every schedule and reconciles timing and
payback tables. `tools/build_manifest.py` records the size and SHA-256 of every
repository file in `verification/distribution_manifest.json`.

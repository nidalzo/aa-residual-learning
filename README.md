# Learned flux correction for the viscous Burgers equation

We solve the viscous Burgers equation

    u_t + (u^2 / 2)_x = nu * u_xx,   x in [0, 1) periodic,  t in [0, 0.32]

on a coarse grid of 32 finite-volume cells with a Godunov flux, and correct the face
fluxes with a small neural network trained on a resolved reference solution. The
network works in dimensionless variables, so it respects the exact scaling symmetry
of the equation. The study compares the learned and the unlearned scheme with three
time integrators (explicit Euler, semi-implicit Euler, backward Euler) at three
viscosities (0.005, 0.02, 0.12), selects a time step for every scheme with an accuracy
test and a stability screen, and tests everything on unseen initial profiles.

## Files

| File | Content |
|---|---|
| `burgers_functions.py` | all function definitions: reference solver, finite-volume scheme, network, solvers, training, stability screen, step selection, statistics, plots |
| `run_experiments.py` | the experiments: data, training, validation, test, held-out-viscosity test, checks, plots and the results workbook |
| `plots/` | the figures |
| `results.xlsx` | every result table, one sheet per table (see its `contents` sheet) |

## Running

```bash
python -m pip install -r requirements.txt
python run_experiments.py --quick   # small version, about one minute: plots_quick/, results_quick.xlsx
python run_experiments.py           # full study, about 80 minutes on one CPU core: plots/, results.xlsx
```

Reference solutions, trained networks and the validation and test runs are cached in
`cache/`. A stopped run resumes where it stopped, and a second run only redoes the
statistics, plots and workbook. Delete `cache/` after changing a setting in `Settings`.

## Method

**Data.** Initial profiles are random smooth periodic functions (four Fourier modes,
peak 0.65 to 1). The reference solution uses 512 Fourier modes with ETDRK4 time
stepping; it gives exact cell averages and exact face fluxes on the 32-cell grid
(refinement changes them by less than 1e-10). Profiles 0-31 train the networks,
100-115 validate (epoch choice and time-step selection) and 2000-2127 are used only
for the final test.

**Network.** A 7-32-32-1 tanh network predicts the error of the Godunov + diffusion
face flux from the six surrounding cells. Its inputs are the stencil divided by its
largest value U and the cell Reynolds number U h / nu; its output is multiplied by U^2.
Ten networks (training seeds 314-323) are trained for 600 epochs with Adam and a
cosine learning-rate decay; the epoch with the lowest validation loss is kept.

**Time-step selection.** Each scheme is run on the 16 validation profiles at 15
candidate steps between 0.000625 and 0.04. A step is *accurate* if every run stays
within 10% relative error over the outputs t = 0.04, ..., 0.32, and *stable* if it
passes the stability screen. The frozen step is the largest step for which that step
and every smaller step are accurate and stable, so a large step that is accurate only
because time and space errors cancel is not accepted.

**Stability screen.** (1) A 0.1% zero-mean random disturbance of the initial state may
grow at most 10 times. (2) The largest eigenvalue of the one-step Jacobian, evaluated
on the exact states, raised to the number of steps, may not exceed 10. The screen is
repeated on the test profiles at the frozen steps.

**Statistics.** The unit of replication is the test profile (128) and the training seed
(10). Intervals are 95% bootstrap intervals that resample profiles and seeds; the
learned and unlearned schemes are compared on the same profiles with the geometric-
mean ratio of their errors, a Wilcoxon signed-rank test, and Holm's correction over
all 15 comparisons.

## Results

Relative L2 test error at each scheme's frozen step: mean over the 128 test profiles
(and the 10 training seeds for the learned scheme), with its 95% interval. The last
column is the geometric-mean ratio learned / unlearned at the two frozen steps, with its
Holm-adjusted p-value.

| nu | Solver | Learned: step, error | Unlearned: step, error | Learned / unlearned (Holm p) |
|---|---|---|---|---|
| 0.005 | Explicit | 0.0133, 3.38% (3.20-3.57) | no qualifying step | - |
| 0.005 | Semi-implicit | 0.0133, 3.32% (3.15-3.49) | no qualifying step | - |
| 0.005 | Backward Euler | 0.02, 3.52% (3.37-3.68) | no qualifying step | - |
| 0.02 | Explicit | 0.0133, 2.01% (1.90-2.14) | 0.0133, 5.22% (5.03-5.41) | 0.37 (p < 0.001) |
| 0.02 | Semi-implicit | 0.02, 2.63% (2.49-2.78) | 0.04, 2.70% (2.58-2.84) | 0.96 (p = 0.25) |
| 0.02 | Backward Euler | 0.04, 4.59% (4.34-4.86) | 0.02, 5.75% (5.57-5.93) | 0.78 (p < 0.001) |
| 0.12 | Explicit | 0.0033, 1.13% (1.04-1.23) | 0.0033, 2.10% (2.04-2.16) | 0.50 (p < 0.001) |
| 0.12 | Semi-implicit | 0.01, 3.12% (2.86-3.40) | 0.01, 2.44% (2.14-2.77) | 1.41 (p < 0.001) |
| 0.12 | Backward Euler | 0.01, 3.24% (2.96-3.56) | 0.01, 2.82% (2.52-3.16) | 1.21 (p < 0.001) |

- At nu = 0.005 the unlearned scheme cannot reach the 10% target at any step with any
  solver: its worst validation error is 13% even at the smallest step, where the time
  error is negligible. All three learned schemes reach it, with mean test errors near 3.4%.
- At the same step the learned scheme has 2.5 to 3.2 times smaller errors at
  nu = 0.005, 2.7 times with explicit Euler at nu = 0.02, and 1.4 to 1.5 times with
  the implicit solvers at nu = 0.02. With backward Euler at nu = 0.02 it takes twice
  the step (0.04 instead of 0.02) and still has a 22% smaller error. With the
  semi-implicit solver at nu = 0.02 its frozen step is half the unlearned one, and
  the errors at the two frozen steps do not differ significantly.
- At nu = 0.12 the frozen steps are limited by the time-stepping error, which the
  flux correction does not touch, and there the learned semi-implicit and backward-Euler
  schemes are 21-41% worse. At small steps the learned scheme is better at nu = 0.12
  too: at step 0.000625 its mean error is 0.2% against 1.1-1.3% (`plots/05`).
- Every frozen step is stable: no run failed, the 0.1% disturbance grew at most 1.35
  times on the test profiles, and the one-step amplification never exceeded 1.0011.
  99.2-100% of the test runs meet the 10% target.
- Held-out viscosity (nu = 0.02 left out of training): the dimensionless network is
  within 0.3-5.6% of the network that saw nu = 0.02 (explicit: 2.05% against 2.01%).
  The raw-input network trained the same way has a median flux error of 124% at
  nu = 0.02 and 1.15 to 2.4 times larger rollout errors than the dimensionless one; for
  backward Euler the interval of that ratio (0.74-1.01) includes 1.

## Limits

- One equation, one grid (32 cells) and one final time (t = 0.32); the profiles share
  one family of random initial conditions.
- The network corrects the spatial error only, so it cannot help where the time step
  limits the accuracy (nu = 0.12 with the implicit solvers).
- Run time is not measured: a frozen step is a step-count saving, not a wall-clock one.
- The held-out test interpolates between the training viscosities; extrapolation
  beyond them is not tested.

## Plots

| File | Content |
|---|---|
| `01_training_curves.png` | training and validation loss of all 30 networks |
| `02_stability_noise_gain.png` | stability screen 1: growth of the 0.1% disturbance against the step |
| `03_stability_amplification.png` | stability screen 2: one-step amplification against the step |
| `04_validation_error_vs_step.png` | step selection: worst validation error against the step |
| `05_test_error_vs_step.png` | test error against the step, mean with 95% interval |
| `06_test_errors_at_frozen_steps.png` | test errors at the frozen steps, with the paired comparisons |
| `07_snapshots_all_solvers.png` | final-time snapshots for every solver and viscosity |
| `08_run_initial_to_final_time.png` | one run from the initial profile to t = 0.32 |
| `09_held_out_viscosity.png` | held-out-viscosity test |

# Computational method

## Question

The study measures changes in accuracy, admissible time step and runtime when a
shared learned conservative flux is added to three elementary time schemes.
The controlled learning comparison holds the Godunov flux, mesh, profiles and
viscosities fixed. Original unlearned Rusanov results are separate controls.

## Accuracy

The error is the relative norm across cells and the eight noninitial observation
times. It is not an average of eight separately normalized errors.

$$E=\frac{\|U-U_{ref}\|_F}{\|U_{ref}\|_F}.$$

Validation chooses the largest candidate step whose error is at most 0.10 for
every validation profile, whose rollouts all complete, and which passes the
noise check below on every validation profile. This is a transparent
step-count rule, not a claim that every selected step globally minimizes wall
time. Newton work is retained to make this limitation observable. Models and
steps are frozen before final test profiles are evaluated.

## Noise-robust step selection

Accuracy on smooth initial data does not by itself show that a step is stable.
Grid-scale modes of a smooth profile start at round-off level. An unstable step
can amplify them at every update and still leave them invisible at time 0.32,
especially when the decaying solution later returns to its stable range. A
stable step gives a solution very close to the clean solution when a small
amount of noise is added; an unstable step does not.

For each validation profile, a fixed zero-mean Gaussian vector is drawn from
seed 50,000 plus the profile seed and scaled to

$$\|\xi\|_2=\eta\,\|u_0\|_2,\qquad \eta=10^{-3}.$$

The same vector is used for every method, step and viscosity of that profile,
and removing its mean preserves the mass class. The candidate scheme is run
from the clean state and from the noisy state, and the perturbation gain is

$$G=\max_{k=1,\ldots,8}\frac{\|\tilde U(t_k)-U(t_k)\|_2}{\|\xi\|_2}.$$

A step qualifies only if every noisy rollout completes and G is at most 10. A
noise of 0.1% of the state norm may therefore move the rollout by at most 1% of
that norm, one tenth of the accuracy budget. The initial time is excluded and
the scheme is compared with itself, not with the reference.

The limit is a separation threshold, not a fitted constant. The resolved Fourier
reference, given the band-limited function with exactly the same initial cell
averages, damps the same noise: its gain is at most 0.77, 0.59 and 0.32 at the
three viscosities. The gain at 0.1% noise agrees with the gain at 0.001% within
a few percent, so the check operates in the linear regime. Candidates with
growing modes either break down under the noise or give gains from about 15 to
several thousand. Stable candidates stay at or below 2.7, and at or below 0.83
when they also meet the accuracy target. Every limit from 0.83 to 28.9 gives the
same frozen schedules. The schedule table also records the step that the
accuracy requirement alone would have selected.

## Timing and ordinary summaries

Initial tensors are prepared before timing. Each timed call includes cloning,
integration, safety checks and observation snapshots. Reference comparisons,
training and file writing are excluded. One warm-up precedes five timed
repetitions, with method order shuffled in every repetition for each profile.

Repeated timings are averaged within each profile. Means, sample standard
deviations and ranges then describe variation between the 64 profiles. Fitted
seeds are reported separately, avoiding the assumption that 320 seed-profile
pairs are independent profile draws.

For paired savings, one difference is formed per profile. The usual approximate
95% interval for the mean is

$$\bar d\ \pm\ t_{0.975,n-1}\frac{s_d}{\sqrt n}.$$

Here n counts profile shapes, and s is their sample standard deviation. The
interval is exact under independent normal profile differences and otherwise
an approximation for the mean. It is conditional on one fitted network. It is
not simultaneous coverage for all comparisons. No formal hypothesis-testing
or resampling procedure is used. The formula is checked against a manual
four-observation calculation and the NIST definition of a mean confidence
interval.

## Data-and-training payback

The adopted preparation cost is

$$T_0=T_{data}+T_{train}.$$

Data time covers the training and validation reference datasets. Training time
covers target/feature construction, training-only normalization, optimization
and validation checkpoint selection for one fitted model. Final test reference
data are evaluation data and are not part of preparation for fitting.

Let the mean unlearned and learned rollout times be T_U and T_L. The saving is

$$\Delta T=T_U-T_L.$$

For a positive saving, the preparation cost is recovered after

$$M_{payback}=\max\left(1,\left\lceil\frac{T_0}{\Delta T}\right\rceil\right).$$

This follows by comparing T_0 + M T_L with M T_U. If the saving is zero or
negative, there is no finite payback. If either method misses the accuracy
requirement, a payback at that requirement is not asserted. The initial cost is
the full cost of the shared model actually trained across the three viscosities.
Each viscosity/model row is a separate repeated-use calculation, not an item
to add to other rows.

## Perturbations and longer rollouts

A small zero-mean sine, alternating pattern or seeded random pattern is added
to the initial cell averages. Each direction has maximum absolute value one;
the change is scaled by 1e-6 or 1e-4 times the larger of one and the initial
maximum absolute state. A paired unperturbed rollout uses the same model,
viscosity and step.

$$A(t)=\frac{\|U^{pert}(t)-U(t)\|_2}{\|U^{pert}(0)-U(0)\|_2}.$$

Initial gain is one. Growth measures sensitivity but is not, by itself, proof
of a numerical defect. Mean preservation keeps the comparison within the same
mass class. Autonomous extensions to time 0.96 record absolute RMSE, mass and
energy on four designated test profiles. These are finite experiments, not a
nonlinear stability theorem. The coarse energy is compared with coarse reference
energy because it is not identical to the continuous energy integral.

## Primary method references

- NIST, Confidence Limits for the Mean:
  https://itl.nist.gov/div898/handbook/eda/section3/eda352.htm
- SciPy, t distribution:
  https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.t.html
- Ketcheson, LeVeque and del Razo, Burgers Riemann problems:
  https://www.clawpack.org/riemann_book/html/Burgers.html

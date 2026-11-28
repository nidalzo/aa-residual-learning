# Development record

## 3.1 - Noise-robust step selection

Step selection now requires stability as well as accuracy. Every complete
validation rollout is repeated from the same initial state plus seeded
zero-mean Gaussian noise of 0.1% of the state norm. A candidate step qualifies
only if it meets the 10% target and the noisy rollout stays within a
perturbation gain of 10 of the clean rollout on every validation profile.
The accuracy-only rule had frozen explicit Euler at viscosity 0.02 with step
0.02, which met the target on smooth data while amplifying small initial
changes by factors of about 25 to 100. That schedule now uses step 0.01.

The validation table records the noisy-rollout status and gain, and the
schedule table records the accuracy-only step beside the selected step. A new
figure shows the worst validation noise gain against the step. Four unit tests
cover the noise construction, gain definition, detection of a hidden unstable
step and the selection rule. The complete study was executed again from an
empty folder on one machine. The superseded executed study is preserved in
`archive/superseded_accuracy_only_study.zip`.

## 3.0 - Direct computational study

The active experiment retains the physical problem, verified reference solver,
conservative flux correction, shared network, three time integrators, five
fitting seeds and 64 fresh final profiles. Its computational analysis uses
ordinary repeated measurements, paired profile differences and clearly defined
data-and-training payback. The active code has no solver-specific training,
MUSCL, resampling, hypothesis-testing layer or tangent-matrix experiment.

The original code and executed results are preserved in `legacy/`. The prior
complete project remains in `archive/previous_project.zip`. The chronological
scientific decisions and their evidence are recorded in
`docs/decision_history.md` and `reports/decision_history.pdf`.

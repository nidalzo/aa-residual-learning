# Development record

## 3.2 - Held-out-viscosity experiment and repository cleanup

A separate experiment in `experiments/dimensionless_network/` tests whether a
flux network written in dimensionless variables, which respects the exact
scaling symmetry of the equation, works at a viscosity it never saw. Networks
are trained on viscosities 0.005 and 0.12 only and tested on the 64 final
profiles at 0.005, 0.02 and 0.12. At the held-out viscosity 0.02 the
dimensionless network's median rollout error is 0.41%, against 2.72% for the
main-study formulation trained on the same data and 5.01% for the unlearned
scheme. The setup, results and statistical assessment are in
`reports/held_out_viscosity_experiment.pdf`; `tools/held_out_statistics.py`
reproduces its statistics. Decision-history Section 20 summarizes the result.

The repository now holds only the current study and this experiment. Removed
from the working tree, and still available in the Git history: `legacy/` (the
original code and supplied 27 November results), `archive/` (the original
GitHub repository, the project before the direct study and the superseded
accuracy-only study), `COMMIT_NOTES.md`, the reduced verification run
(`verification/quick_run/`, reproducible with `python main.py --quick`), the
historical-hash check and its log, and the per-case intermediate files
`validation_parts/` and `test_parts/` of the complete study, whose rows were
checked to be identical to `validation.csv`, `test.csv` and
`timing_repeats.csv`. The run log moved to
`results/computation_study/full_run.log`. The numerical source in `burgers/`
and `main.py` is byte-for-byte unchanged, so the recorded source hash still
verifies; two strings in it (`burgers/__init__.py`, `burgers/model_io.py`) still
mention `legacy/` for that reason. Tests, run reconciliation, the file manifest
and the decision-history PDF were regenerated on the cleaned repository.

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
`archive/superseded_accuracy_only_study.zip` (removed in 3.2; in the Git history).

## 3.0 - Direct computational study

The active experiment retains the physical problem, verified reference solver,
conservative flux correction, shared network, three time integrators, five
fitting seeds and 64 fresh final profiles. Its computational analysis uses
ordinary repeated measurements, paired profile differences and clearly defined
data-and-training payback. The active code has no solver-specific training,
MUSCL, resampling, hypothesis-testing layer or tangent-matrix experiment.

The original code and executed results were preserved in `legacy/` and the prior
complete project in `archive/previous_project.zip` (both removed in 3.2; in the
Git history). The chronological scientific decisions and their evidence are
recorded in `docs/decision_history.md` and `reports/decision_history.pdf`.

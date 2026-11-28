# Verification record

The complete study in `results/computation_study/` has finished all six stages.
It includes five trained networks, 64 independent final profile shapes at each
of three viscosities, and five measured timing repetitions for each scheduled
method and profile. Step selection requires accuracy and a stable response to
0.1% initial noise. Reduced verification outputs in `quick_run/` are separate
and are not used as final evidence.

The numerical source hash for the complete execution is
`732196bd5e599e0aa2d07233700be2fbda433740f4ac2540f3c049cbf4821380`.
Documentation and PDF-building utilities are separate from the numerical
source included in that hash.

| Check | Record |
|---|---|
| Fourteen independent numerical, noise-check and accounting tests | `tests.log` |
| Formatting of the active source, tests and tools | `format_check.log` |
| Preservation of 43 historical files | `preservation.log` |
| Completed-run reconciliation | `full_run_checks.json`, `full_run_checks.log` |
| Resume with identical numerical source and settings | `resume.log` |
| Reduced end-to-end run | `quick_run.log`, `quick_run/` |
| PDF construction | `pdf_build.log`, `pdf_checks.json` |
| Sizes and SHA-256 of all distributed files | `distribution_manifest.json` |

The completed-run reconciliation checks 7,056 validation rows, including 6,527
noisy validation rollouts, 4,032 final test records and 17,280 raw timing
repetitions. It independently re-applies the step rule to every one of the 63
schedules, including the accuracy-only step and the worst noise gain at the
selected step. It verifies that final evaluations use the frozen schedules,
timing averages agree with their raw repetitions, preparation costs agree with
measured data and training costs, and every reported payback status follows
the stated rule. It also checks the reference audits, initial perturbation
normalization and historical hashes.

The noise check changed 6 of the 63 schedules: explicit Euler at viscosity 0.02
moved from step 0.02 to 0.01 for the unlearned scheme and all five learned
models. The largest validation noise gain at a selected step is 0.83 against a
limit of 10. The largest post-selection perturbation gain on the test profiles
is 1.80; in the superseded accuracy-only study it was 97.4.

Under the fixed 10% accuracy requirement, none of the 90 model-and-baseline
comparisons has a finite payback estimate. Fifteen have no positive mean time
saving; 75 lack a comparison in which both methods meet the requirement on
every final profile. Missing accuracy eligibility is not classified as a
numerical divergence.

All numerical measurements are retained. The reference cache is reproducible
from the recorded seeds and is included in the distribution, while remaining
excluded from Git tracking. The byte-exact preceding project is preserved in
`archive/previous_project.zip`, the superseded accuracy-only study in
`archive/superseded_accuracy_only_study.zip`, and the GitHub repository before
this update in `archive/original_github_repository.zip`.

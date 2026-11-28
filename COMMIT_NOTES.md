# Repository integration

The active project contains the direct computational study in `burgers/` and
`main.py`. Documentation, trained models, executed tables and the decision
history PDF are part of this distribution. The generated reference cache is
included for reproducibility and excluded from Git tracking by `.gitignore`.
Its generator, seeds, resolution and recorded generation time are also retained.

Historical source and supplied results remain in `legacy/`. The project before
the direct study is preserved in `archive/previous_project.zip`, and the
executed study that used the accuracy-only step rule is preserved in
`archive/superseded_accuracy_only_study.zip`. The GitHub repository before this
update (commit `c95d2c9`) is preserved byte for byte in
`archive/original_github_repository.zip`. No archive is imported by the active
study. `.gitattributes` disables end-of-line conversion so that the SHA-256
checks hold on every platform.

Suggested commit title:

```text
Require noise-robust time steps in validation and rerun the complete study
```

Suggested commit body:

```text
The accuracy-only step rule froze explicit Euler at viscosity 0.02 with
step 0.02. That step met the 10% target on smooth data but amplified small
initial changes by factors of about 25 to 100. Validation now repeats every
complete candidate rollout from the same state plus seeded zero-mean noise of
0.1% of the state norm, and a step qualifies only if it is accurate and its
perturbation gain is at most 10 on every validation profile. The schedule
table records the accuracy-only step for comparison, a new figure shows the
noise gains, and four tests cover the check. The complete study was executed
again from an empty folder on one machine; the superseded executed study is
archived. This commit replaces the original object-oriented layout with the
direct study; the original source and results are kept in legacy/ and the
previous repository state in archive/original_github_repository.zip.
```

Verification commands:

```bash
python -m unittest discover -s tests -v
python tools/verify_preservation.py
python tools/verify_run.py
```

The complete executed study is in `results/computation_study/`. An independent
reproduction uses a new output directory, such as `results/reproduction/`.

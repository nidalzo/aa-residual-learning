"""Reconcile executed tables with the frozen study and the payback equation."""

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "results/computation_study"
metadata = json.loads((RUN / "run_metadata.json").read_text())
config = metadata["config"]
assert not config["quick_run"]
assert json.loads((RUN / "progress.json").read_text()) == [
    "data",
    "training",
    "validation",
    "evaluation",
    "stability",
    "summaries",
]
digest = hashlib.sha256()
for path in sorted((ROOT / "burgers").glob("*.py")) + [ROOT / "main.py"]:
    digest.update(path.name.encode())
    digest.update(path.read_bytes())
assert digest.hexdigest() == metadata["source_sha256"]

validation = pd.read_csv(RUN / "validation.csv")
schedules = pd.read_csv(RUN / "schedules.csv")
test = pd.read_csv(RUN / "test.csv")
timing = pd.read_csv(RUN / "timing_repeats.csv")
cases = pd.read_csv(RUN / "case_results.csv")
assert ((validation.status == "complete") == (validation.noise_status != "not run")).all()
assert validation.loc[validation.noise_status == "not run", "noise_gain"].isna().all()
changed = 0
for _, schedule in schedules.iterrows():
    group = validation[
        (validation["method"] == schedule["method"]) & (validation.nu == schedule.nu)
    ]
    accurate = [
        dt
        for dt, runs in group.groupby("dt")
        if (runs.status == "complete").all() and (runs.error <= config["error_target"]).all()
    ]
    qualifying = [
        dt
        for dt, runs in group.groupby("dt")
        if dt in accurate
        and (runs.noise_status == "complete").all()
        and (runs.noise_gain <= config["noise_gain_limit"]).all()
    ]
    assert schedule.noise_level == config["noise_level"]
    assert schedule.noise_gain_limit == config["noise_gain_limit"]
    if accurate:
        assert np.isclose(schedule["accuracy_only_dt"], max(accurate))
    else:
        assert pd.isna(schedule["accuracy_only_dt"])
    if qualifying:
        assert np.isclose(schedule["dt"], max(qualifying))
        chosen = group[np.isclose(group.dt, max(qualifying))]
        assert np.isclose(schedule.max_noise_gain, chosen.noise_gain.max())
        assert np.isclose(schedule.max_validation_error, chosen.error.max())
    else:
        assert pd.isna(schedule["dt"])
    changed += int(
        not (pd.isna(schedule["dt"]) and pd.isna(schedule["accuracy_only_dt"]))
        and not np.isclose(schedule["dt"], schedule["accuracy_only_dt"])
    )
    selected = test[(test["method"] == schedule["method"]) & (test.nu == schedule.nu)]
    assert len(selected) == len(config["profile_seeds"]["test"])
    if qualifying:
        assert np.allclose(selected["dt"], schedule["dt"])
    else:
        assert (selected.status == "no validation schedule").all()
assert not timing.duplicated(["method", "nu", "profile", "repeat"]).any()
assert (
    timing.groupby(["method", "nu", "profile"]).repeat.count() == config["timing_repeats"]
).all()
for key, g in timing.groupby(["method", "nu", "profile"]):
    row = cases[
        (cases["method"] == key[0]) & (cases.nu == key[1]) & (cases.profile == key[2])
    ].iloc[0]
    if (g.status == "complete").all():
        assert np.isclose(row.mean_seconds, g.seconds.mean())
    else:
        assert pd.isna(row.mean_seconds)

costs = pd.read_csv(RUN / "break_even.csv")
data = pd.read_csv(RUN / "data_costs.csv")
training = pd.read_csv(RUN / "training_costs.csv").set_index("training_seed")
data_cost = data[data.split.isin(["train", "validation"])].seconds.sum()
for _, row in costs.iterrows():
    assert np.isclose(row.initial_seconds, data_cost + training.loc[row.training_seed, "seconds"])
    assert np.isclose(
        row.saving_per_rollout_seconds,
        row.unlearned_mean_seconds - row.learned_mean_seconds,
        equal_nan=True,
    )
    if row.status == "finite payback":
        n = int(row.payback_rollouts)
        saving = row.saving_per_rollout_seconds
        assert row.accuracy_eligible and saving > 0 and n >= 1
        assert n * saving >= row.initial_seconds - 1e-9
        assert (n - 1) * saving < row.initial_seconds + 1e-9
    else:
        assert pd.isna(row.payback_rollouts)

pert = pd.read_csv(RUN / "perturbations.csv")
initial = pert[(pert.time == 0) & pert.gain.notna()]
assert np.allclose(initial.gain, 1)
audit = pd.read_csv(RUN / "reference_audit.csv")
assert audit.state_relative_error.max() < 1e-6 and audit.flux_relative_error.max() < 1e-5
manifest = json.loads((ROOT / "legacy/SHA256.json").read_text())
assert all(
    hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == value
    for path, value in manifest.items()
)
report = {
    "complete": True,
    "source_sha256": metadata["source_sha256"],
    "validation_rows": len(validation),
    "noisy_validation_rollouts": int((validation.noise_status != "not run").sum()),
    "schedules": len(schedules),
    "schedules_changed_by_noise_check": changed,
    "max_selected_validation_noise_gain": float(schedules.max_noise_gain.max()),
    "max_test_perturbation_gain": float(pert.gain.max()),
    "test_rows": len(test),
    "timing_rows": len(timing),
    "fitted_networks": len(training),
    "independent_test_profiles": len(config["profile_seeds"]["test"]),
    "historical_hashes_verified": len(manifest),
    "payback_rows": len(costs),
    "finite_payback_rows": int((costs.status == "finite payback").sum()),
    "no_payback_rows": int((costs.status == "no payback: learned rollout is not faster").sum()),
    "accuracy_unavailable_rows": int((costs.status == "accuracy comparison unavailable").sum()),
}
(ROOT / "verification/full_run_checks.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))

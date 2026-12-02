"""Held-out-viscosity test of the dimensionless (scale-equivariant) flux network.

Question
    Written in dimensionless variables, does the learned flux correction work at a
    viscosity it never saw, without losing accuracy on unseen initial profiles?

Design (same data, network, optimizer and budget as the main study)
    Training:        the 32 training profiles at nu = 0.005 and nu = 0.12 only.
    Epoch selection: the 16 validation profiles at the same two viscosities.
    Test:            the 64 unseen test profiles at nu = 0.005, 0.02 and 0.12.
    nu = 0.02 never enters training, normalization or epoch selection, and the test
    profiles never enter anything before the test.

Arms
    unlearned                       Godunov flux and centred diffusion, no network.
    all_viscosities                 the main study's five networks, trained on all three
                                    viscosities: a reference that did see nu = 0.02.
    dimensional_heldout             the main study's formulation (raw stencil, log nu),
                                    trained without nu = 0.02.
    dimensionless_physical_heldout  dimensionless inputs and output, flux-error loss.
    dimensionless_balanced_heldout  dimensionless inputs and output, relative-error loss.
    Each trained arm is fitted with the main study's five training seeds.

Metrics, on the test profiles
    1. Relative face-flux error ||prediction - target|| / ||target|| over all faces and
       states 0.01 apart (zero correction gives exactly 1).
    2. Rollout error: explicit Euler with dt = 0.000625, the main study's smallest
       step, so time-stepping error is negligible and the spatial flux is what is
       tested; relative error over the 8 observation times to t = 0.32, defined as in
       the main study.

Usage, from the repository root
    python experiments/dimensionless_network/run_experiment.py   (about 5 minutes)
    python experiments/dimensionless_network/plots.py
Outputs go only to results/ and plots/ beside this file. The reference data are read
from the main study's cache (results/computation_study/reference_cache), which is
regenerated there if it is missing, as the main study would regenerate it.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))  # the main study's package
sys.path.insert(0, str(HERE))  # dimensionless.py
from burgers.config import ExperimentConfig  # noqa: E402
from burgers.data import ReferenceData  # noqa: E402
from burgers.spatial import SpatialOperator  # noqa: E402
from burgers.training import SharedTrainer  # noqa: E402
from dimensionless import DimensionlessOperator, face_samples, fit, local_reynolds  # noqa: E402

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)  # reproducible arithmetic, as in the main study

TRAIN_NUS = (0.005, 0.12)
HELD_OUT_NU = 0.02
TEST_NUS = (0.005, 0.02, 0.12)
DT = 0.000625
TRAINED_ARMS = {  # arm -> (formulation, operator class)
    "dimensional_heldout": ("dimensional", SpatialOperator),
    "dimensionless_physical_heldout": ("dimensionless_physical", DimensionlessOperator),
    "dimensionless_balanced_heldout": ("dimensionless_balanced", DimensionlessOperator),
}
# Bins of the local cell Reynolds number U h / nu for the held-out viscosity
# (the last bin is open: every face with U h / nu >= 1.2).
REYNOLDS_BINS = (0.0, 0.1, 0.2, 0.4, 0.8, 1.2, np.inf)
RESULTS = HERE / "results"


def cases(data, config, split, nus):
    """Reference cases (cell averages and exact face fluxes) of one profile split."""
    return [
        data.case(seed, nu, config.num_cells) for seed in config.profile_seeds[split] for nu in nus
    ]


def flux_rows(arm, seed, operator, model, test_cases, config):
    """Relative face-flux error per viscosity, and per Reynolds bin at the held-out one."""
    rows, bin_rows = [], []
    for nu in TEST_NUS:
        group = [case for case in test_cases if case["nu"] == nu]
        stencils, viscosities, targets = face_samples(group, operator)
        if model is None:
            predicted = torch.zeros_like(targets)
        else:
            # The operator's own learned_flux, i.e. exactly what a rollout uses.
            predicted = torch.cat(
                [
                    operator.learned_flux(
                        torch.tensor(case["u"][::8]), torch.full((len(case["u"][::8]),), nu), model
                    ).reshape(-1)
                    for case in group
                ]
            )
        err = predicted - targets
        rows.append(
            {"arm": arm, "seed": seed, "nu": nu, "flux_error": float(err.norm() / targets.norm())}
        )
        if nu == HELD_OUT_NU:
            re = local_reynolds(stencils, viscosities, config.h).numpy()
            which = np.digitize(re, REYNOLDS_BINS[1:-1])
            for b in range(len(REYNOLDS_BINS) - 1):
                m = torch.as_tensor(which == b)
                bin_rows.append(
                    {
                        "arm": arm,
                        "seed": seed,
                        "reynolds_low": REYNOLDS_BINS[b],
                        "reynolds_high": REYNOLDS_BINS[b + 1],
                        "faces": int(m.sum()),
                        "flux_error": float(err[m].norm() / targets[m].norm()),
                    }
                )
    return rows, bin_rows


def rollouts(operator, model, group, config):
    """Explicit Euler from the reference initial states of all profiles at once.

    The update u <- u + dt * rate(u) is the main study's explicit integrator; doing
    all profiles together only batches it. A profile that becomes non-finite or
    exceeds |u| = 5 (the main study's breakdown test) is marked failed and frozen.
    Returns per-profile relative errors over the 8 observation times after t = 0
    (infinite for a failure) and the final states.
    """
    u = torch.tensor(np.stack([case["u"][0] for case in group]))
    nu = torch.tensor([case["nu"] for case in group])
    out_stride = round(config.output_dt / DT)
    steps = round(config.final_time / DT)
    alive = torch.ones(len(group), dtype=torch.bool)
    states = [u.numpy().copy()]
    with torch.no_grad():
        for step in range(1, steps + 1):
            u = u + DT * operator.rate(u, nu, model)
            alive &= torch.isfinite(u).all(1) & (u.abs().amax(1) <= 5)
            u = torch.where(alive[:, None], u, torch.zeros_like(u))
            if step % out_stride == 0:
                states.append(u.numpy().copy())
    trajectory = np.stack(states, axis=1)  # (profiles, 9 observation times, cells)
    ref_stride = round(config.output_dt / config.sample_dt)
    reference = np.stack([case["u"][::ref_stride] for case in group])
    error = np.linalg.norm(trajectory[:, 1:] - reference[:, 1:], axis=(1, 2)) / np.linalg.norm(
        reference[:, 1:], axis=(1, 2)
    )
    error[~alive.numpy()] = np.inf
    return error, alive.numpy(), trajectory[:, -1]


def evaluate(arm, seed, operator, model, test_cases, config, example):
    """All test metrics of one network (or of the unlearned scheme when model is None)."""
    flux, by_reynolds = flux_rows(arm, seed, operator, model, test_cases, config)
    rollout = []
    for nu in TEST_NUS:
        group = [case for case in test_cases if case["nu"] == nu]
        error, alive, final = rollouts(operator, model, group, config)
        for case, e, ok in zip(group, error, alive):
            rollout.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "nu": nu,
                    "profile": case["seed"],
                    "status": "complete" if ok else "numerical breakdown",
                    "rollout_error": e,
                }
            )
        if nu == HELD_OUT_NU and seed in (None, config.training_seeds[0]):
            example[arm] = final[[case["seed"] for case in group].index(example["profile"])]
    return flux, by_reynolds, rollout


def summary_table(flux, rollout):
    """Per arm and viscosity: flux error over seeds, rollout error over profiles and seeds."""
    f = flux.groupby(["arm", "nu"]).flux_error.agg(["mean", "min", "max"])
    r = rollout.groupby(["arm", "nu"]).agg(
        rollout_median=("rollout_error", "median"),
        rollout_p90=("rollout_error", lambda x: x.quantile(0.9)),
        rollout_max=("rollout_error", "max"),
        failures=("status", lambda x: int((x != "complete").sum())),
        rollouts=("status", "size"),
    )
    table = f.add_prefix("flux_error_").join(r).reset_index()
    order = ["unlearned", "all_viscosities", *TRAINED_ARMS]
    table["arm"] = pd.Categorical(table.arm, order, ordered=True)
    return table.sort_values(["nu", "arm"]).reset_index(drop=True)


def write_markdown(table, training):
    """A plain summary of the numbers in results/summary.md."""
    lines = [
        "# Held-out viscosity: summary",
        "",
        "Trained on nu = 0.005 and 0.12 only; nu = 0.02 is held out. All numbers are on the "
        "64 unseen test profiles. Flux error: mean [min-max] over 5 training seeds (unlearned: "
        "1 by definition). Rollout error: explicit Euler, dt = 0.000625, t = 0.32, over 64 "
        "profiles x seeds. `all_viscosities` is the main study's network, which did see nu = 0.02.",
        "",
        "| nu | arm | flux error | rollout median | rollout 90th pct | rollout max | failures |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, row in table.iterrows():
        tag = " (held out)" if row.nu == HELD_OUT_NU else ""
        lines.append(
            f"| {row.nu:g}{tag} | {row.arm} | {row.flux_error_mean:.4f} "
            f"[{row.flux_error_min:.4f}-{row.flux_error_max:.4f}] | {100 * row.rollout_median:.2f}% | "
            f"{100 * row.rollout_p90:.2f}% | {100 * row.rollout_max:.2f}% | "
            f"{row.failures} of {row.rollouts} |"
        )
    lines += [
        "",
        "Selected epochs (best validation loss, out of 200):",
        "",
        *[
            f"- {arm}: {', '.join(str(e) for e in g.best_epoch)}"
            for arm, g in training.groupby("arm", sort=False)
        ],
        "",
    ]
    (RESULTS / "summary.md").write_text("\n".join(lines))


def main():
    config = ExperimentConfig().validate()
    (RESULTS / "models").mkdir(parents=True, exist_ok=True)
    data = ReferenceData(config, ROOT / "results" / "computation_study" / "reference_cache")
    train_cases = cases(data, config, "train", TRAIN_NUS)
    validation_cases = cases(data, config, "validation", TRAIN_NUS)
    test_cases = cases(data, config, "test", TEST_NUS)

    # Example for the plots: the held-out-viscosity test profile with the steepest
    # final-time front of the reference (chosen from the reference alone).
    steepness = {
        case["seed"]: np.abs(np.diff(case["u"][-1], append=case["u"][-1][:1])).max()
        for case in test_cases
        if case["nu"] == HELD_OUT_NU
    }
    example_profile = max(steepness, key=steepness.get)
    example_case = next(
        c for c in test_cases if c["nu"] == HELD_OUT_NU and c["seed"] == example_profile
    )
    example = {
        "profile": example_profile,
        "initial": example_case["u"][0],
        "reference": example_case["u"][-1],
    }

    # Training and validation faces do not depend on the formulation.
    sampler = SpatialOperator(config)
    train = face_samples(train_cases, sampler)
    validation = face_samples(validation_cases, sampler)

    training, flux, by_reynolds, rollout = [], [], [], []

    def record(results):
        """Collect the three result lists returned by `evaluate`."""
        flux.extend(results[0])
        by_reynolds.extend(results[1])
        rollout.extend(results[2])

    record(evaluate("unlearned", None, SpatialOperator(config), None, test_cases, config, example))

    # Reference: the main study's networks, trained on all three viscosities.
    main_models = ROOT / "results" / "computation_study" / "models"
    for seed in config.training_seeds:
        path = main_models / f"shared_seed{seed}.pt"
        if path.exists():
            operator = SpatialOperator(config)
            model = SharedTrainer.load(path, operator)
            record(evaluate("all_viscosities", seed, operator, model, test_cases, config, example))

    for arm, (formulation, Operator) in TRAINED_ARMS.items():
        for seed in config.training_seeds:
            operator = Operator(config)
            model, info = fit(formulation, operator, train, validation, config, seed)
            torch.save(
                {
                    "model": model.state_dict(),
                    "normalization": {
                        k: getattr(operator, k) for k in ("x_mean", "x_scale", "y_mean", "y_scale")
                    },
                    "formulation": formulation,
                    "training_seed": seed,
                    "training_viscosities": TRAIN_NUS,
                },
                RESULTS / "models" / f"{arm}_seed{seed}.pt",
            )
            training.append({"arm": arm, "seed": seed, **info})
            record(evaluate(arm, seed, operator, model, test_cases, config, example))
            print(
                f"{arm} seed {seed}: epoch {info['best_epoch']}, {info['seconds']:.0f} s",
                flush=True,
            )

    # Coverage of the local cell Reynolds number: training faces vs held-out test faces.
    held_out = face_samples([c for c in test_cases if c["nu"] == HELD_OUT_NU], sampler)
    edges = np.linspace(-3.0, 1.5, 46)
    coverage = {"log10_reynolds_low": edges[:-1], "log10_reynolds_high": edges[1:]}
    for name, (s, v, _) in {
        "train_nu_0.005": [x[train[1] == 0.005] for x in train],
        "train_nu_0.12": [x[train[1] == 0.12] for x in train],
        "test_nu_0.02_held_out": held_out,
    }.items():
        reynolds = local_reynolds(s, v, config.h).clamp_min(1e-12).numpy()
        coverage[name] = np.histogram(np.log10(reynolds), edges)[0]

    training, flux = pd.DataFrame(training), pd.DataFrame(flux)
    by_reynolds, rollout = pd.DataFrame(by_reynolds), pd.DataFrame(rollout)
    training.to_csv(RESULTS / "training.csv", index=False)
    flux.to_csv(RESULTS / "flux_errors.csv", index=False)
    by_reynolds.to_csv(RESULTS / "flux_errors_by_reynolds.csv", index=False)
    rollout.to_csv(RESULTS / "rollout_errors.csv", index=False)
    pd.DataFrame(coverage).to_csv(RESULTS / "reynolds_coverage.csv", index=False)
    np.savez(
        RESULTS / "example_profile.npz",
        x=(np.arange(config.num_cells) + 0.5) * config.h,
        **{k: v for k, v in example.items()},
    )
    table = summary_table(flux, rollout)
    table.to_csv(RESULTS / "summary.csv", index=False)
    write_markdown(table, training)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

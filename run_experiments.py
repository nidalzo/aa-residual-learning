"""Experiments of the learned-flux study of the viscous Burgers equation.

    python run_experiments.py           full study (about 80 minutes on one CPU core)
    python run_experiments.py --quick   small version for checking the code (a few minutes)

Steps
    1. Reference data for the training, validation and test profiles
    2. Training: the dimensionless network on all three viscosities (one network per
       training seed), and for the held-out test a dimensionless and a raw-input network
       trained without nu = 0.02
    3. Validation: every candidate time step for every solver, with the stability
       screen; one frozen time step per scheme
    4. Test: every candidate step on the unseen test profiles, and the stability screen
       repeated at the frozen steps
    5. Statistics: errors with 95% intervals, paired comparisons with Holm correction
    6. Held-out-viscosity test
    7. Checks of the numerics
    8. Plots (folder plots/) and all result tables (results.xlsx)

All functions come from burgers_functions.py. Reference solutions, trained networks and
the validation and test runs are cached in cache/: a stopped run resumes, and a second
run only redoes the statistics, plots and workbook. Delete cache/ after changing a setting.
"""

import argparse
import dataclasses
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import burgers_functions as bf

HERE = Path(__file__).resolve().parent
START = time.perf_counter()


def log(message):
    print(f"[{(time.perf_counter() - START) / 60:5.1f} min] {message}", flush=True)


def batch_of(cases, s):
    """Initial states, viscosities, profile seeds and reference output states of some cases."""
    u0 = np.stack([case["u"][0] for case in cases])
    nu = np.array([case["nu"] for case in cases])
    profiles = np.array([case["seed"] for case in cases])
    reference = np.stack([bf.output_states(case, s) for case in cases])
    return u0, nu, profiles, reference


def trained_network(kind, viscosities, seed, train, validation, s, cache):
    """Train a network, or load it from the cache if it was trained before."""
    name = f"{kind}_nu{'-'.join(f'{nu:g}' for nu in viscosities)}_seed{seed}_epochs{s.epochs}.pt"
    path = cache / "networks" / name
    if not path.exists():
        correction, history, info = bf.train_network(kind, train, validation, seed, s)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": correction.state(), "history": history.to_dict("list"), "info": info}, path)
    saved = torch.load(path, weights_only=True)
    return bf.rebuild_correction(saved["state"]), pd.DataFrame(saved["history"]), saved["info"]


def cached_table(path, compute):
    """Load a table saved by an earlier run, or compute it and save it (resumes a stopped run)."""
    if path.exists():
        return pd.read_pickle(path)
    table = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_pickle(path)
    return table


def run_with_screen(u0, nu, profiles, reference, dt, solver, s, correction, with_noise=True):
    """Errors, stability screen and Newton work of one scheme at one step, for a batch."""
    states, ok, newton = bf.run_solver(u0, nu, dt, solver, s, correction)
    errors = bf.relative_errors(states, reference)
    errors[~ok] = np.inf
    result = {"error": errors, "ok": ok, "newton_per_step": newton * dt / s.final_time}
    if with_noise:
        noise = np.stack([bf.initial_noise(u0[i], s, profiles[i]) for i in range(len(u0))])
        if ok.any():
            noisy, noisy_ok, _ = bf.run_solver(u0 + noise, nu, dt, solver, s, correction)
            result["noise_gain"] = bf.noise_gains(states, ok, noisy, noisy_ok, noise)
        else:
            result["noise_gain"] = np.full(len(u0), np.inf)
        result["amplification"] = bf.largest_amplification(reference, nu, dt, solver, s, correction)
    return result, states


def error_matrix(table, method, solver, nu, steps_by_seed):
    """(seeds x profiles) error matrix of one scheme, each seed at its own step.

    For the unlearned scheme (stored under seed -1) the keys only say which step to use.
    """
    rows = []
    for seed, dt in steps_by_seed.items():
        stored_seed = -1 if method == "unlearned" else seed
        g = table[(table.method == method) & (table.seed == stored_seed) & (table.solver == solver)
                  & (table.nu == nu) & np.isclose(table.dt, dt)]  # fmt: skip
        rows.append(g.sort_values("profile").error.to_numpy())
    return np.array(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="small version for checking the code")
    quick = parser.parse_args().quick
    s = bf.quick_settings() if quick else bf.Settings()
    suffix = "_quick" if quick else ""
    cache, plots = HERE / f"cache{suffix}", HERE / f"plots{suffix}"
    workbook = HERE / f"results{suffix}.xlsx"
    plots.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    rng = np.random.default_rng(s.statistics_seed)
    seconds = {}

    # 1. Reference data ------------------------------------------------------------
    log("1. reference data")
    t0 = time.perf_counter()
    cases = {}
    for split, profiles in (("train", s.train_profiles), ("validation", s.validation_profiles),
                            ("test", s.test_profiles)):  # fmt: skip
        for nu in s.viscosities:
            cases[split, nu] = [bf.load_case(p, nu, s, cache / "reference") for p in profiles]
    seconds["reference data"] = time.perf_counter() - t0

    # 2. Training ------------------------------------------------------------------
    log("2. training")
    t0 = time.perf_counter()
    held_out_viscosities = tuple(nu for nu in s.viscosities if nu != s.held_out_nu)
    groups = {  # network name -> (kind, training viscosities)
        "learned": ("dimensionless", s.viscosities),
        "held-out dimensionless": ("dimensionless", held_out_viscosities),
        "held-out raw": ("raw", held_out_viscosities),
    }
    networks, training_rows, histories = {}, [], []
    for name, (kind, viscosities) in groups.items():
        train = [c for nu in viscosities for c in cases["train", nu]]
        validation = [c for nu in viscosities for c in cases["validation", nu]]
        for seed in s.training_seeds:
            correction, history, info = trained_network(kind, viscosities, seed, train, validation, s, cache)
            networks[name, seed] = correction
            training_rows.append({"network": name, "kind": kind, "seed": seed,
                                  "training_viscosities": ", ".join(f"{nu:g}" for nu in viscosities), **info})  # fmt: skip
            histories.append(history.assign(network=name, seed=seed))
        log(f"   trained {name}")
    training = pd.DataFrame(training_rows)
    training_history = pd.concat(histories, ignore_index=True)
    seconds["training"] = time.perf_counter() - t0
    schemes = [("unlearned", -1, None)] + [("learned", seed, networks["learned", seed]) for seed in s.training_seeds]

    # 3. Validation and time-step selection ----------------------------------------
    log("3. validation and step selection")
    t0 = time.perf_counter()
    def validate(nu):
        u0, nus, profiles, reference = batch_of(cases["validation", nu], s)
        rows = []
        for method, seed, correction in schemes:
            for solver in bf.SOLVERS:
                for dt in s.candidate_steps:
                    result, _ = run_with_screen(u0, nus, profiles, reference, dt, solver, s, correction)
                    rows.append(pd.DataFrame({"method": method, "seed": seed, "solver": solver, "nu": nu,
                                              "dt": dt, "profile": profiles, **result}))  # fmt: skip
        log(f"   validated nu = {nu:g}")
        return pd.concat(rows, ignore_index=True)

    validation = pd.concat([cached_table(cache / f"validation_nu{nu:g}.pkl", lambda: validate(nu))
                            for nu in s.viscosities], ignore_index=True)  # fmt: skip
    frozen = pd.DataFrame([
        {"method": method, "seed": seed, "solver": solver, "nu": nu, **bf.select_step(g, s)}
        for (method, seed, solver, nu), g in validation.groupby(["method", "seed", "solver", "nu"], sort=False)
    ])  # fmt: skip
    by_step = validation.groupby(["method", "seed", "solver", "nu", "dt"], sort=False).agg(
        worst_error=("error", "max"), noise_gain=("noise_gain", "max"),
        amplification=("amplification", "max"), completed=("ok", "all")).reset_index()  # fmt: skip
    by_step["accurate"] = by_step.completed & (by_step.worst_error <= s.error_target)
    by_step["amplification_limit"] = [bf.amplification_limit(dt, s) for dt in by_step.dt]
    by_step["stable"] = (by_step.noise_gain <= s.noise_gain_limit) & (by_step.amplification <= by_step.amplification_limit)
    seconds["validation"] = time.perf_counter() - t0

    # 4. Test ----------------------------------------------------------------------
    log("4. test")
    t0 = time.perf_counter()
    def test(nu):
        """Every candidate step on the test profiles, then the screen again at the frozen steps."""
        u0, nus, profiles, reference = batch_of(cases["test", nu], s)
        rows = []
        for method, seed, correction in schemes:
            for solver in bf.SOLVERS:
                for dt in s.candidate_steps:
                    result, _ = run_with_screen(u0, nus, profiles, reference, dt, solver, s, correction, False)
                    rows.append(pd.DataFrame({"stage": "all steps", "method": method, "seed": seed, "solver": solver,
                                              "nu": nu, "dt": dt, "profile": profiles, **result}))  # fmt: skip
                step = frozen[(frozen.method == method) & (frozen.seed == seed) & (frozen.solver == solver)
                              & (frozen.nu == nu)].dt.iloc[0]  # fmt: skip
                if np.isfinite(step):
                    result, _ = run_with_screen(u0, nus, profiles, reference, step, solver, s, correction)
                    rows.append(pd.DataFrame({"stage": "frozen step", "method": method, "seed": seed, "solver": solver,
                                              "nu": nu, "dt": step, "profile": profiles, **result}))  # fmt: skip
        log(f"   tested nu = {nu:g}")
        return pd.concat(rows, ignore_index=True)

    tested = pd.concat([cached_table(cache / f"test_nu{nu:g}.pkl", lambda: test(nu)) for nu in s.viscosities],
                       ignore_index=True)  # fmt: skip
    test_all = tested[tested.stage == "all steps"].drop(columns=["stage", "noise_gain", "amplification"])
    test_frozen = tested[tested.stage == "frozen step"].drop(columns="stage")
    seconds["test"] = time.perf_counter() - t0

    # 5. Statistics ----------------------------------------------------------------
    log("5. statistics")
    t0 = time.perf_counter()
    curves = []
    for (method, solver, nu, dt), g in test_all.groupby(["method", "solver", "nu", "dt"], sort=False):
        matrix = g.pivot(index="seed", columns="profile", values="error").to_numpy()
        stats = bf.summarize_errors(matrix, s, rng)
        curves.append({"method": method, "solver": solver, "nu": nu, "dt": dt, **stats})
    error_vs_step = pd.DataFrame(curves)

    summary_rows, comparison_rows = [], []
    for nu in s.viscosities:
        for solver in bf.SOLVERS:
            pick = (frozen.solver == solver) & (frozen.nu == nu)
            learned_steps = frozen[pick & (frozen.method == "learned")].set_index("seed").dt.dropna().to_dict()
            unlearned_step = frozen[pick & (frozen.method == "unlearned")].dt.iloc[0]
            for method, steps in (("learned", learned_steps), ("unlearned", {-1: unlearned_step})):
                steps = {k: v for k, v in steps.items() if np.isfinite(v)}
                row = {"method": method, "solver": solver, "nu": nu, "frozen_steps": len(steps)}
                if steps:
                    g = test_frozen[(test_frozen.method == method) & (test_frozen.solver == solver) & (test_frozen.nu == nu)]
                    row.update(dt_min=min(steps.values()), dt_max=max(steps.values()),
                               **bf.summarize_errors(error_matrix(test_all, method, solver, nu, steps), s, rng),
                               test_worst_noise_gain=g.noise_gain.max(), test_largest_amplification=g.amplification.max(),
                               newton_per_step=g.newton_per_step.mean())  # fmt: skip
                summary_rows.append(row)
            if not learned_steps:
                continue
            learned_matrix = error_matrix(test_all, "learned", solver, nu, learned_steps)
            same_step = error_matrix(test_all, "unlearned", solver, nu, {s_: dt for s_, dt in learned_steps.items()})
            comparison_rows.append({"comparison": "same step", "solver": solver, "nu": nu,
                                    **bf.paired_comparison(learned_matrix, same_step, s, rng)})  # fmt: skip
            if np.isfinite(unlearned_step):
                own = error_matrix(test_all, "unlearned", solver, nu, {-1: unlearned_step})
                comparison_rows.append({"comparison": "own frozen steps", "solver": solver, "nu": nu,
                                        "step_ratio": np.median(list(learned_steps.values())) / unlearned_step,
                                        **bf.paired_comparison(learned_matrix, own, s, rng)})  # fmt: skip
    test_summary = pd.DataFrame(summary_rows)
    comparisons = pd.DataFrame(comparison_rows)
    comparisons["p_holm"] = bf.holm_adjust(comparisons.p_value)
    seconds["statistics"] = time.perf_counter() - t0

    # 6. Held-out viscosity -------------------------------------------------------
    log("6. held-out viscosity")
    t0 = time.perf_counter()
    arms = ("learned", "held-out dimensionless", "held-out raw")
    flux_rows = []
    for nu in s.viscosities:
        for arm in arms:
            for seed in s.training_seeds:
                errors = bf.flux_errors(networks[arm, seed], cases["test", nu], s)
                flux_rows.append(pd.DataFrame({"arm": arm, "seed": seed, "nu": nu,
                                               "profile": list(s.test_profiles), "flux_error": errors}))  # fmt: skip
    held_out_flux = pd.concat(flux_rows, ignore_index=True)
    u0, nus, profiles, reference = batch_of(cases["test", s.held_out_nu], s)
    rollout_rows = []
    for solver in bf.SOLVERS:
        steps = frozen[(frozen.method == "learned") & (frozen.solver == solver)
                       & (frozen.nu == s.held_out_nu)].set_index("seed").dt.to_dict()  # fmt: skip
        for seed, dt in steps.items():
            if not np.isfinite(dt):
                continue
            for arm in arms + ("unlearned",):
                correction = None if arm == "unlearned" else networks[arm, seed]
                result, _ = run_with_screen(u0, nus, profiles, reference, dt, solver, s, correction, False)
                rollout_rows.append(pd.DataFrame({"arm": arm, "seed": seed, "solver": solver, "dt": dt,
                                                  "profile": profiles, **result}))  # fmt: skip
    held_out_rollouts = pd.concat(rollout_rows, ignore_index=True)
    held_summary, held_comparisons = [], []
    for solver in bf.SOLVERS:
        g = held_out_rollouts[held_out_rollouts.solver == solver]
        if g.empty:
            continue
        matrix = {arm: g[g.arm == arm].pivot(index="seed", columns="profile", values="error").to_numpy()
                  for arm in arms + ("unlearned",)}  # fmt: skip
        for arm, m in matrix.items():
            held_summary.append({"arm": arm, "solver": solver, **bf.summarize_errors(m, s, rng)})
        for a, b in (("held-out dimensionless", "held-out raw"), ("held-out dimensionless", "learned")):
            held_comparisons.append({"metric": f"rollout error, {solver}", "a": a, "b": b,
                                     **bf.paired_comparison(matrix[a], matrix[b], s, rng)})  # fmt: skip
    flux_at_held_out = held_out_flux[held_out_flux.nu == s.held_out_nu]
    flux_matrix = {arm: flux_at_held_out[flux_at_held_out.arm == arm].pivot(index="seed", columns="profile",
                                                                            values="flux_error").to_numpy()
                   for arm in arms}  # fmt: skip
    for a, b in (("held-out dimensionless", "held-out raw"), ("held-out dimensionless", "learned")):
        held_comparisons.append({"metric": "flux error", "a": a, "b": b,
                                 **bf.paired_comparison(flux_matrix[a], flux_matrix[b], s, rng)})  # fmt: skip
    held_summary = pd.DataFrame(held_summary)
    held_comparisons = pd.DataFrame(held_comparisons)
    held_comparisons["p_holm"] = bf.holm_adjust(held_comparisons.p_value)
    seconds["held-out test"] = time.perf_counter() - t0

    # 7. Checks of the numerics ----------------------------------------------------
    log("7. checks")
    checks = []
    for nu in s.viscosities:  # reference: double the Fourier modes and halve the step
        case = cases["test", nu][0]
        fine = bf.reference_solution(case["seed"], nu, s, 2 * s.reference_modes, s.reference_dt / 2)
        for key in ("u", "flux"):
            change = np.linalg.norm(fine[key] - case[key]) / np.linalg.norm(fine[key])
            checks.append({"check": f"reference {key}: change under refinement, nu = {nu:g}", "value": change,
                           "requirement": "< 1e-6"})  # fmt: skip
    u_test = torch.tensor(np.stack([c["u"][16] for c in cases["test", s.held_out_nu][:4]]))
    nu_test = torch.full((len(u_test),), s.held_out_nu)
    net = networks["learned", s.training_seeds[0]]
    automatic = torch.stack([torch.autograd.functional.jacobian(
        lambda v: bf.rate(v[None], nu_test[:1], s, net)[0], u) for u in u_test])  # fmt: skip
    checks.append({"check": "Jacobian of the learned scheme: largest difference from autograd",
                   "value": float((bf.rate_jacobian(u_test, nu_test, s, net) - automatic).abs().max()),
                   "requirement": "< 1e-10"})  # fmt: skip
    with torch.no_grad():
        symmetry = (bf.rate(3 * u_test, 3 * nu_test, s, net) - 9 * bf.rate(u_test, nu_test, s, net)).abs().max()
    checks.append({"check": "scaling symmetry: |rate(3u, 3nu) - 9 rate(u, nu)| / max|9 rate|",
                   "value": float(symmetry / (9 * bf.rate(u_test, nu_test, s, net)).abs().max()),
                   "requirement": "< 1e-12"})  # fmt: skip
    for solver in bf.SOLVERS:  # the finite-volume form conserves the mean exactly
        states, ok, _ = bf.run_solver(u_test, nu_test, s.output_dt / 4, solver, s, net)
        drift = np.abs(states.mean(axis=2) - states[:, :1].mean(axis=2)).max()
        checks.append({"check": f"mass conservation, {solver}: largest drift of the mean", "value": drift,
                       "requirement": "< 1e-12"})  # fmt: skip
    checks = pd.DataFrame(checks)
    checks["passed"] = [v < float(r.split("<")[1]) for v, r in zip(checks.value, checks.requirement)]

    # 8. Plots and the workbook -----------------------------------------------------
    log("8. plots and workbook")
    bf.use_plot_style()
    bf.plot_training_curves(training_history, plots / "01_training_curves.png")
    bf.plot_stability_screen(by_step, frozen, s, plots / "02_stability_noise_gain.png", "noise_gain")
    bf.plot_stability_screen(by_step, frozen, s, plots / "03_stability_amplification.png", "amplification")
    validation_curves = by_step.groupby(["method", "solver", "nu", "dt"]).worst_error.agg(
        error="median", low="min", high="max").reset_index()  # fmt: skip
    bf.plot_error_against_step(validation_curves, frozen, s, plots / "04_validation_error_vs_step.png",
                               "Step selection: worst error over the validation profiles (learned: median over "
                               "seeds, band: range; dashed: 10% target)",
                               "worst validation error")  # fmt: skip
    test_curves = error_vs_step.rename(columns={"mean_error": "error", "mean_low": "low", "mean_high": "high"})
    bf.plot_error_against_step(test_curves, frozen, s, plots / "05_test_error_vs_step.png",
                               f"Test error against time step: mean over {len(s.test_profiles)} test profiles "
                               f"x {len(s.training_seeds)} seeds with 95% interval (dashed: target)",
                               "mean test error")  # fmt: skip
    frozen_errors = []
    for row in test_summary.itertuples():
        pick = (frozen.method == row.method) & (frozen.solver == row.solver) & (frozen.nu == row.nu)
        steps = frozen[pick].set_index("seed").dt.dropna().to_dict()
        if steps:
            g = test_all[(test_all.method == row.method) & (test_all.solver == row.solver) & (test_all.nu == row.nu)]
            g = pd.concat([g[(g.seed == seed) & np.isclose(g.dt, dt)] for seed, dt in steps.items()])
            frozen_errors.append(g.assign(mean_error=row.mean_error, mean_low=row.mean_low, mean_high=row.mean_high))
        else:
            frozen_errors.append(pd.DataFrame({"method": [row.method], "solver": [row.solver], "nu": [row.nu],
                                               "dt": [np.nan]}))  # fmt: skip
    bf.plot_frozen_step_errors(pd.concat(frozen_errors, ignore_index=True), comparisons, s,
                               plots / "06_test_errors_at_frozen_steps.png")
    examples, first = {}, s.training_seeds[0]
    for nu in s.viscosities:
        test_cases = cases["test", nu]
        steepest = int(np.argmax([np.abs(np.diff(c["u"][-1])).max() for c in test_cases]))
        u0, nus, profiles, reference = batch_of(test_cases[steepest:steepest + 1], s)
        for solver in bf.SOLVERS:
            dt = frozen[(frozen.method == "learned") & (frozen.seed == first) & (frozen.solver == solver)
                        & (frozen.nu == nu)].dt.iloc[0]  # fmt: skip
            dt = dt if np.isfinite(dt) else min(s.candidate_steps)
            runs = {m: bf.run_solver(u0, nus, dt, solver, s, net)[0][0]
                    for m, net in (("learned", networks["learned", first]), ("unlearned", None))}  # fmt: skip
            examples[solver, nu] = {"reference": reference[0], **runs, "dt": dt, "profile": int(profiles[0]),
                                    **{f"error_{m}": bf.relative_errors(runs[m][None], reference)[0] for m in runs}}  # fmt: skip
    bf.plot_snapshots(examples, s, plots / "07_snapshots_all_solvers.png")
    run_solver, run_nu = "Backward Euler", min(s.viscosities)
    bf.plot_run({**examples[run_solver, run_nu], "solver": run_solver, "nu": run_nu}, s,
                plots / "08_run_initial_to_final_time.png")
    bf.plot_held_out(held_out_flux, pd.DataFrame(held_summary), s, plots / "09_held_out_viscosity.png")

    seconds["total"] = time.perf_counter() - START
    settings = pd.DataFrame([{"setting": k, "value": str(v)} for k, v in dataclasses.asdict(s).items()]
                            + [{"setting": f"run time: {k} (s)", "value": f"{v:.0f}"} for k, v in seconds.items()])  # fmt: skip
    tables = {
        "settings": settings, "checks": checks, "training": training, "training_history": training_history,
        "validation": validation, "validation_by_step": by_step, "frozen_steps": frozen,
        "test_all_steps": test_all, "test_at_frozen_steps": test_frozen, "test_summary": test_summary,
        "error_vs_step": error_vs_step, "comparisons": comparisons, "held_out_flux": held_out_flux,
        "held_out_rollouts": held_out_rollouts, "held_out_summary": held_summary,
        "held_out_comparisons": held_comparisons,
    }  # fmt: skip
    contents = [
        ("settings", "every setting of the run and the run time of each step"),
        ("checks", "checks of the numerics: reference refinement, Jacobian, symmetry, conservation"),
        ("training", "one row per network: training viscosities, seed, selected epoch, validation loss"),
        ("training_history", "training and validation loss of every network at every epoch"),
        ("validation", "every validation run: scheme, seed, solver, viscosity, step, profile, error, noise gain, "
                       "one-step amplification"),
        ("validation_by_step", "worst values over the validation profiles per scheme and step; accurate and stable flags"),
        ("frozen_steps", "the frozen time step of every scheme (NaN: no qualifying step)"),
        ("test_all_steps", "every test run at every candidate step: error, completion, Newton iterations per step"),
        ("test_at_frozen_steps", "test runs at the frozen steps, with the stability screen repeated"),
        ("test_summary", "errors at the frozen steps: mean with 95% interval, median, 90th percentile, pass rate"),
        ("error_vs_step", "mean test error with 95% interval and pass rate at every candidate step"),
        ("comparisons", "learned against unlearned on the same test profiles: geometric-mean error ratio with "
                        "95% interval, Wilcoxon p-value, Holm-adjusted p-value"),
        ("held_out_flux", "flux-correction error of every network on every test profile"),
        ("held_out_rollouts", "rollouts at the held-out viscosity for every network and solver"),
        ("held_out_summary", "held-out rollout errors: mean with 95% interval"),
        ("held_out_comparisons", "held-out comparisons with Holm-adjusted p-values"),
    ]  # fmt: skip
    bf.write_workbook(tables, contents, workbook)
    log(f"done: {workbook.name} and {plots.name}/; checks passed: {bool(checks.passed.all())}")


if __name__ == "__main__":
    main()

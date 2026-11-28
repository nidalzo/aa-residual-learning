"""A direct sequence: generate data, train, select noise-robust steps, test, summarize."""

from pathlib import Path
import hashlib
import json
import platform
import time
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from .data import ReferenceData
from .spatial import SpatialOperator
from .training import SharedTrainer
from .methods import make_methods
from .noise import noise_response
from .summary import mean_interval, payback_count


def save_table(rows, path):
    """Write a complete table atomically so a partial write is not reused."""
    table = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    table.to_csv(temporary, index=False)
    temporary.replace(path)


def select_step(table, config):
    """Freeze the largest candidate step that is accurate and noise-robust.

    A step qualifies only if, on every validation profile, the clean rollout
    completes within the error target and the noisy rollout completes with a
    perturbation gain no larger than the limit. Smooth initial data can hide a
    growing grid-scale mode over a short horizon, so accuracy alone is not
    sufficient. The rule reduces step count; it does not minimize Newton work.
    The accuracy-only step is reported to make the effect of the noise check visible.
    """
    accurate, stable = set(), set()
    for dt, g in table.groupby("dt"):
        if (g.status == "complete").all() and (g.error <= config.error_target).all():
            accurate.add(dt)
        if (g.noise_status == "complete").all() and (g.noise_gain <= config.noise_gain_limit).all():
            stable.add(dt)
    valid = accurate & stable
    selected = table[table.dt == max(valid)] if valid else None
    return {
        "dt": max(valid) if valid else np.nan,
        "qualified": bool(valid),
        "error_target": config.error_target,
        "noise_level": config.noise_level,
        "noise_gain_limit": config.noise_gain_limit,
        "accuracy_only_dt": max(accurate) if accurate else np.nan,
        "max_validation_error": selected.error.max() if valid else np.nan,
        "max_noise_gain": selected.noise_gain.max() if valid else np.nan,
    }


class ComputationStudy:
    def __init__(self, config, folder, resume=False):
        self.config = config.validate()
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        torch.set_default_dtype(torch.float64)
        torch.set_num_threads(1)
        threadpool_limits(1)
        source = Path(__file__).parent
        digest = hashlib.sha256()
        for path in sorted(source.glob("*.py")) + [source.parent / "main.py"]:
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        self.source_hash = digest.hexdigest()
        cpu_info = Path("/proc/cpuinfo")
        processor = platform.processor()
        if cpu_info.exists():
            processor = next(
                (
                    line.partition(":")[2].strip()
                    for line in cpu_info.read_text().splitlines()
                    if line.startswith("model name")
                ),
                processor,
            )
        metadata = {
            "config": config.to_dict(),
            "source_sha256": self.source_hash,
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "platform": platform.platform(),
            "processor": processor,
            "device": "cpu",
            "threads": 1,
            "precision": "float64",
        }
        path = self.folder / "run_metadata.json"
        if path.exists():
            if not resume:
                raise FileExistsError("Use a new result folder or --resume.")
            if json.loads(path.read_text()) != json.loads(json.dumps(metadata)):
                raise ValueError("Source, configuration or environment changed. Start a new run.")
        else:
            path.write_text(json.dumps(metadata, indent=2) + "\n")
        progress = self.folder / "progress.json"
        self.completed = json.loads(progress.read_text()) if progress.exists() else []
        self.data = ReferenceData(config, self.folder / "reference_cache")
        self.fitted = {}
        self.methods = []

    def read(self, name):
        return pd.read_csv(self.folder / f"{name}.csv")

    def save(self, name, rows):
        save_table(rows, self.folder / f"{name}.csv")

    def run(self):
        for stage in ("data", "training", "validation", "evaluation", "stability", "summaries"):
            if stage in self.completed:
                print(f"{stage}: completed stage retained", flush=True)
                continue
            if stage not in ("data", "training") and not self.methods:
                self.load_methods()
            print(f"{stage}: starting", flush=True)
            start = time.perf_counter()
            getattr(self, "run_" + stage)()
            self.completed.append(stage)
            (self.folder / "progress.json").write_text(json.dumps(self.completed, indent=2) + "\n")
            print(f"{stage}: completed in {time.perf_counter()-start:.1f} s", flush=True)
        (self.folder / "STATUS.txt").write_text(
            "Reduced verification run; not final scientific evidence.\n"
            if self.config.quick_run
            else "Complete computational study. Results correspond to the recorded configuration and source hash.\n"
        )

    def run_data(self):
        costs = self.data.prepare()
        self.save(
            "data_costs", [{"split": split, "seconds": seconds} for split, seconds in costs.items()]
        )
        self.save("reference_audit", self.data.audit())

    def run_training(self):
        c = self.config
        directory = self.folder / "models"
        directory.mkdir(exist_ok=True)
        train = self.data.split("train", c.num_cells)
        validation = self.data.split("validation", c.num_cells)
        histories = []
        costs = []
        for seed in c.training_seeds:
            checkpoint = directory / f"shared_seed{seed}.pt"
            costfile = directory / f"seed{seed}_cost.json"
            historyfile = directory / f"seed{seed}_history.csv"
            spatial = SpatialOperator(c)
            if checkpoint.exists() and costfile.exists() and historyfile.exists():
                model = SharedTrainer.load(checkpoint, spatial)
                history = pd.read_csv(historyfile)
                cost = json.loads(costfile.read_text())
            else:
                model, history, cost = SharedTrainer(c, spatial, train, validation).fit(seed)
                SharedTrainer.save(checkpoint, model, spatial, c, seed)
                save_table(history, historyfile)
                costfile.write_text(json.dumps(cost, indent=2))
            self.fitted[seed] = (model, spatial)
            histories.append(history)
            costs.append(cost)
            print(f'  shared network {seed}: selected epoch {cost["best_epoch"]}', flush=True)
        self.save("training_history", pd.concat(histories, ignore_index=True))
        self.save("training_costs", costs)
        self.methods = make_methods(c, self.fitted)
        self.save("methods", [m.metadata() for m in self.methods])

    def load_methods(self):
        for seed in self.config.training_seeds:
            spatial = SpatialOperator(self.config)
            model = SharedTrainer.load(self.folder / "models" / f"shared_seed{seed}.pt", spatial)
            self.fitted[seed] = (model, spatial)
        self.methods = make_methods(self.config, self.fitted)

    def run_validation(self):
        c = self.config
        parts = self.folder / "validation_parts"
        parts.mkdir(exist_ok=True)
        tables = []
        schedules = []
        for method in self.methods:
            for nu in c.viscosities:
                path = parts / f"{method.identifier}_v{nu}.csv"
                if path.exists():
                    table = pd.read_csv(path)
                else:
                    rows = []
                    for dt in c.dts:
                        for profile in c.profile_seeds["validation"]:
                            case = self.data.case(profile, nu, c.num_cells)
                            out = method.solver.simulate(case, dt, method.model)
                            # The same seeded noise is used for every method,
                            # step and viscosity of a profile, so responses are paired.
                            if out["status"] == "complete":
                                noise_status, noise_gain = noise_response(
                                    method.solver,
                                    case["u"][0],
                                    nu,
                                    dt,
                                    method.model,
                                    c.noise_level,
                                    c.noise_seed + profile,
                                    out["trajectory"],
                                )
                            else:
                                noise_status, noise_gain = "not run", np.nan
                            rows.append(
                                {
                                    **method.metadata(),
                                    "nu": nu,
                                    "profile": profile,
                                    "dt": dt,
                                    **{
                                        k: v
                                        for k, v in out.items()
                                        if k not in ("trajectory", "internal")
                                    },
                                    "noise_status": noise_status,
                                    "noise_gain": noise_gain,
                                }
                            )
                    table = pd.DataFrame(rows)
                    save_table(table, path)
                tables.append(table)
                schedules.append({**method.metadata(), "nu": nu, **select_step(table, c)})
            print(f"  validation finished: {method.identifier}", flush=True)
        self.save("validation", pd.concat(tables, ignore_index=True))
        self.save("schedules", schedules)

    def run_evaluation(self):
        c = self.config
        schedules = self.read("schedules")
        lookup = {m.identifier: m for m in self.methods}
        parts = self.folder / "test_parts"
        parts.mkdir(exist_ok=True)
        trajectories = self.folder / "trajectories"
        trajectories.mkdir(exist_ok=True)
        all_accuracy = []
        all_timing = []
        for nu in c.viscosities:
            selected = schedules[schedules.nu == nu]
            for index, profile in enumerate(c.profile_seeds["test"]):
                accpath = parts / f"v{nu}_p{profile}_accuracy.csv"
                timepath = parts / f"v{nu}_p{profile}_timing.csv"
                if accpath.exists() and timepath.exists():
                    all_accuracy.append(pd.read_csv(accpath))
                    all_timing.append(pd.read_csv(timepath))
                    continue
                case = self.data.case(profile, nu, c.num_cells)
                u = torch.tensor(case["u"][0:1])
                viscosity = torch.tensor([nu])
                accuracy = []
                jobs = []
                for _, schedule in selected.iterrows():
                    method = lookup[schedule["method"]]
                    meta = {**method.metadata(), "nu": nu, "profile": profile, "dt": schedule["dt"]}
                    if not schedule.qualified:
                        accuracy.append(
                            {**meta, "error": np.inf, "status": "no validation schedule"}
                        )
                        continue
                    # One untimed rollout supplies accuracy and warms up this job.
                    out = method.solver.simulate(case, schedule["dt"], method.model)
                    accuracy.append(
                        {
                            **meta,
                            **{
                                k: v
                                for k, v in out.items()
                                if k not in ("trajectory", "internal", "seconds")
                            },
                        }
                    )
                    jobs.append((method, float(schedule["dt"])))
                    if index < 2:
                        np.savez_compressed(
                            trajectories / f"{method.identifier}_v{nu}_p{profile}.npz",
                            trajectory=out["trajectory"],
                            reference=case["u"][c.output_indices],
                        )
                timing = []
                rng = np.random.default_rng(c.timing_seed + profile + round(nu * 1e6))
                for repeat in range(c.timing_repeats):
                    for order, j in enumerate(rng.permutation(len(jobs))):
                        method, dt = jobs[j]
                        start = time.perf_counter()
                        out = method.solver.rollout(u, viscosity, dt, method.model)
                        seconds = time.perf_counter() - start
                        timing.append(
                            {
                                **method.metadata(),
                                "nu": nu,
                                "profile": profile,
                                "dt": dt,
                                "repeat": repeat,
                                "order": order,
                                "status": out["status"],
                                "seconds": seconds if out["status"] == "complete" else np.nan,
                            }
                        )
                acc = pd.DataFrame(accuracy)
                timed = pd.DataFrame(
                    timing,
                    columns=list(self.methods[0].metadata())
                    + ["nu", "profile", "dt", "repeat", "order", "status", "seconds"],
                )
                save_table(acc, accpath)
                save_table(timed, timepath)
                all_accuracy.append(acc)
                all_timing.append(timed)
                if (index + 1) % 8 == 0:
                    print(
                        f'  viscosity {nu:g}: {index+1}/{len(c.profile_seeds["test"])} test profiles',
                        flush=True,
                    )
        self.save("test", pd.concat(all_accuracy, ignore_index=True))
        nonempty = [t for t in all_timing if len(t)]
        self.save(
            "timing_repeats", pd.concat(nonempty, ignore_index=True) if nonempty else all_timing[0]
        )

    def run_stability(self):
        c = self.config
        selected = self.read("schedules")
        lookup = {m.identifier: m for m in self.methods}
        perturbations = []
        long_runs = []
        long_series = []
        for _, schedule in selected[(selected.flux == "godunov") & selected.qualified].iterrows():
            method = lookup[schedule["method"]]
            nu = schedule.nu
            dt = schedule["dt"]
            for profile in c.profile_seeds["test"][: c.stability_profiles]:
                case = self.data.case(profile, nu, c.num_cells)
                initial = case["u"][0]
                viscosity = torch.tensor([nu])
                base = method.solver.rollout(
                    torch.tensor(initial[None]), viscosity, dt, method.model
                )
                rng = np.random.default_rng(profile + 4000)
                directions = {
                    "sine": np.sin(2 * np.pi * np.arange(c.num_cells) / c.num_cells),
                    "alternating": (-1.0) ** np.arange(c.num_cells),
                    "random": rng.normal(size=c.num_cells),
                }
                for pattern, direction in directions.items():
                    direction = direction - direction.mean()
                    direction = direction / np.max(abs(direction))
                    for epsilon in c.perturbation_sizes:
                        changed = initial + epsilon * max(1.0, np.max(abs(initial))) * direction
                        denominator = np.linalg.norm(changed - initial)
                        other = method.solver.rollout(
                            torch.tensor(changed[None]), viscosity, dt, method.model
                        )
                        if base["status"] == other["status"] == "complete":
                            gain = (
                                np.linalg.norm(other["trajectory"] - base["trajectory"], axis=1)
                                / denominator
                            )
                        else:
                            gain = np.array([np.nan])
                        for k, value in enumerate(gain):
                            perturbations.append(
                                {
                                    **method.metadata(),
                                    "nu": nu,
                                    "profile": profile,
                                    "dt": dt,
                                    "pattern": pattern,
                                    "epsilon": epsilon,
                                    "time": k * c.output_dt,
                                    "gain": value,
                                    "base_status": base["status"],
                                    "perturbed_status": other["status"],
                                }
                            )
                longcase = self.data.case(profile, nu, c.num_cells, c.long_time)
                out = method.solver.simulate(longcase, dt, method.model, diagnostics=True)
                meta = {**method.metadata(), "nu": nu, "profile": profile, "dt": dt}
                long_runs.append(
                    {
                        **meta,
                        **{k: v for k, v in out.items() if k not in ("trajectory", "internal")},
                    }
                )
                reference = longcase["u"][:: round(c.output_dt / c.sample_dt)]
                for k, state in enumerate(out["trajectory"]):
                    long_series.append(
                        {
                            **meta,
                            "time": k * c.output_dt,
                            "rmse": np.sqrt(np.mean((state - reference[k]) ** 2)),
                            "energy": c.h * np.sum(state**2) / 2,
                            "reference_energy": c.h * np.sum(reference[k] ** 2) / 2,
                        }
                    )
        self.save(
            "perturbations",
            pd.DataFrame(
                perturbations,
                columns=list(self.methods[0].metadata())
                + [
                    "nu",
                    "profile",
                    "dt",
                    "pattern",
                    "epsilon",
                    "time",
                    "gain",
                    "base_status",
                    "perturbed_status",
                ],
            ),
        )
        self.save(
            "long_horizon",
            pd.DataFrame(
                long_runs,
                columns=list(self.methods[0].metadata())
                + [
                    "nu",
                    "profile",
                    "dt",
                    "status",
                    "steps",
                    "seconds",
                    "rhs",
                    "network",
                    "linear_solves",
                    "newton_iterations",
                    "max_newton_residual",
                    "error",
                    "absolute_rmse",
                    "final_rmse",
                    "mass_drift",
                    "energy_growth",
                ],
            ),
        )
        self.save(
            "long_horizon_series",
            pd.DataFrame(
                long_series,
                columns=list(self.methods[0].metadata())
                + ["nu", "profile", "dt", "time", "rmse", "energy", "reference_energy"],
            ),
        )

    def run_summaries(self):
        c = self.config
        test = self.read("test")
        raw = self.read("timing_repeats")
        means = (
            raw.groupby(["method", "nu", "profile"])
            .agg(
                mean_seconds=("seconds", "mean"),
                repeat_sd=("seconds", "std"),
                repeats=("repeat", "count"),
                timing_complete=("status", lambda x: (x == "complete").all()),
            )
            .reset_index()
        )
        valid = means.timing_complete & (means.repeats == c.timing_repeats)
        means.loc[~valid, "mean_seconds"] = np.nan
        table = test.merge(means, on=["method", "nu", "profile"], how="left", validate="one_to_one")
        self.save("case_results", table)
        rows = []
        for (method, nu), g in table.groupby(["method", "nu"], sort=False):
            accuracy = mean_interval(g.error)
            timing = mean_interval(g.mean_seconds)
            meta = g.iloc[0][
                ["method", "flux", "learning", "solver", "training_seed", "dt"]
            ].to_dict()
            rows.append(
                {
                    **meta,
                    "nu": nu,
                    "profiles": len(g),
                    "passes": int(((g.status == "complete") & (g.error <= c.error_target)).sum()),
                    "failures": int((g.status != "complete").sum()),
                    "mean_error": g.error.mean(),
                    "median_error": g.error.median(),
                    "worst_error": g.error.max(),
                    "error_sd": accuracy["sd"],
                    "mean_seconds": timing["mean"],
                    "time_sd_between_profiles": timing["sd"],
                    "time_mean_ci_low": timing["ci_low"],
                    "time_mean_ci_high": timing["ci_high"],
                    "mean_repeat_sd": g.repeat_sd.mean(),
                }
            )
        self.save("summary", rows)
        data_cost = self.read("data_costs")
        training = self.read("training_costs").set_index("training_seed")
        initial_data = data_cost[data_cost.split.isin(["train", "validation"])].seconds.sum()
        paired = []
        payback = []
        for method in self.methods:
            if method.learning != "shared":
                continue
            for nu in c.viscosities:
                learned = table[
                    (table["method"] == method.identifier) & (table.nu == nu)
                ].set_index("profile")
                for flux in ("godunov", "fixed_rusanov"):
                    baseline = (
                        table[
                            (table.solver == method.solver_name)
                            & (table.learning == "none")
                            & (table.flux == flux)
                            & (table.nu == nu)
                        ]
                        .set_index("profile")
                        .reindex(learned.index)
                    )
                    eligible = (
                        (learned.status == "complete").all()
                        and (baseline.status == "complete").all()
                        and (learned.error <= c.error_target).all()
                        and (baseline.error <= c.error_target).all()
                        and learned.timing_complete.eq(True).all()
                        and baseline.timing_complete.eq(True).all()
                    )
                    saving = mean_interval(
                        baseline.mean_seconds.to_numpy() - learned.mean_seconds.to_numpy()
                    )
                    meta = {
                        **method.metadata(),
                        "nu": nu,
                        "baseline_flux": flux,
                        "accuracy_eligible": eligible,
                    }
                    errors_finite = (
                        np.isfinite(baseline.error).all() and np.isfinite(learned.error).all()
                    )
                    differences = (
                        (baseline.error.to_numpy() - learned.error.to_numpy())
                        if errors_finite
                        else np.full(len(learned), np.nan)
                    )
                    error_difference = mean_interval(differences)
                    paired.append(
                        {
                            **meta,
                            "paired_profiles": len(learned),
                            "mean_error_reduction": error_difference["mean"],
                            "mean_saving_seconds": saving["mean"],
                            "saving_ci_low": saving["ci_low"],
                            "saving_ci_high": saving["ci_high"],
                        }
                    )
                    payback.append(
                        {
                            **meta,
                            **payback_count(
                                initial_data,
                                training.loc[method.training_seed, "seconds"],
                                baseline.mean_seconds.mean(),
                                learned.mean_seconds.mean(),
                                eligible,
                            ),
                        }
                    )
        self.save("paired_differences", paired)
        self.save("break_even", payback)
        from .plots import make_figures

        make_figures(self.folder, c)

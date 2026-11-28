"""Plain scientific figures generated directly from the result tables."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def make_figures(folder, config):
    folder = Path(folder)
    output = folder / "figures"
    output.mkdir(exist_ok=True)
    colors = {"Explicit": "#216ca5", "Semi-implicit": "#cf731f", "Implicit": "#7851a1"}
    flux_names = {"godunov": "Godunov", "fixed_rusanov": "Rusanov"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    def read(name):
        return pd.read_csv(folder / f"{name}.csv")

    def save(fig, name):
        if config.quick_run:
            fig.suptitle("Reduced verification configuration", fontsize=10)
        fig.tight_layout()
        fig.savefig(output / f"{name}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    history = read("training_history")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for seed, g in history.groupby("training_seed"):
        ax.semilogy(g.epoch, g.validation_loss, label=f"seed {seed}")
    ax.set(xlabel="epoch", ylabel="normalized validation flux MSE", title="Shared network training")
    ax.legend(ncol=3, fontsize=8)
    save(fig, "01_training")

    validation = read("validation")
    fig, axes = plt.subplots(
        1, len(config.viscosities), figsize=(5 * len(config.viscosities), 4), squeeze=False
    )
    for ax, nu in zip(axes[0], config.viscosities):
        for (solver, flux, learning), g in validation[validation.nu == nu].groupby(
            ["solver", "flux", "learning"]
        ):
            a = g.groupby("dt").error.median()
            finite = np.isfinite(a)
            style = "-" if learning == "shared" else "--" if flux == "godunov" else ":"
            label = f"{solver}, " + (
                "learned Godunov" if learning == "shared" else "unlearned " + flux_names[flux]
            )
            ax.loglog(
                a.index[finite], a[finite], style + "o", color=colors[solver], ms=3, label=label
            )
        ax.axhline(config.error_target, color="black", lw=0.8)
        ax.set(
            title=f"viscosity {nu:g}", xlabel="time step", ylabel="median validation relative error"
        )
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=8)
    save(fig, "02_validation_accuracy")

    fig, axes = plt.subplots(
        1,
        len(config.viscosities),
        figsize=(5 * len(config.viscosities), 4),
        squeeze=False,
        sharey=True,
    )
    for ax, nu in zip(axes[0], config.viscosities):
        for (solver, flux, learning), g in validation[validation.nu == nu].groupby(
            ["solver", "flux", "learning"]
        ):
            # Worst case over validation profiles and fitting seeds; a failed
            # noisy rollout is drawn at the top edge rather than omitted.
            worst = g.groupby("dt").noise_gain.apply(
                lambda x: np.inf if x.isna().any() else x.max()
            )
            style = "-" if learning == "shared" else "--" if flux == "godunov" else ":"
            label = f"{solver}, " + (
                "learned Godunov" if learning == "shared" else "unlearned " + flux_names[flux]
            )
            finite = np.isfinite(worst)
            ax.loglog(
                worst.index[finite],
                worst[finite],
                style + "o",
                color=colors[solver],
                ms=3,
                label=label,
            )
            if (~finite).any():
                ax.plot(
                    worst.index[~finite],
                    np.full((~finite).sum(), 1.0),
                    "x",
                    color=colors[solver],
                    transform=ax.get_xaxis_transform(),
                    clip_on=False,
                )
        ax.axhline(config.noise_gain_limit, color="black", lw=0.8)
        ax.set(
            title=f"viscosity {nu:g}",
            xlabel="time step",
            ylabel="worst validation noise gain",
        )
    fig.text(
        0.5,
        -0.02,
        f"Initial noise {100 * config.noise_level:g}% of the state norm; horizontal line: "
        f"gain limit {config.noise_gain_limit:g}; x at top: rollout failed or not run.",
        ha="center",
        fontsize=9,
    )
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=3, fontsize=8)
    save(fig, "07_validation_noise_gain")

    summary = read("summary")
    for variable, label, name in [
        ("mean_error", "mean test relative error", "03_test_accuracy"),
        ("mean_seconds", "mean rollout time (ms)", "04_rollout_time"),
    ]:
        fig, axes = plt.subplots(
            1, len(config.viscosities), figsize=(5 * len(config.viscosities), 3.8), squeeze=False
        )
        for ax, nu in zip(axes[0], config.viscosities):
            x = 0
            ticks = []
            labels = []
            for solver in colors:
                for learning in ("none", "shared"):
                    g = summary[
                        (summary.nu == nu)
                        & (summary.solver == solver)
                        & (summary.learning == learning)
                        & (summary.flux == "godunov")
                    ]
                    values = g[variable].to_numpy()
                    values = values[np.isfinite(values)]
                    scale = 1000 if variable == "mean_seconds" else 1
                    if len(values):
                        center = scale * values.mean()
                        ax.bar(
                            x,
                            center,
                            color=colors[solver],
                            alpha=0.9 if learning == "shared" else 0.4,
                        )
                        ax.errorbar(
                            x,
                            center,
                            yerr=[[center - scale * values.min()], [scale * values.max() - center]],
                            fmt="none",
                            color="black",
                            capsize=3,
                        )
                    else:
                        ax.text(
                            x,
                            0.02,
                            "unavailable",
                            rotation=90,
                            ha="center",
                            transform=ax.get_xaxis_transform(),
                            fontsize=8,
                        )
                    ticks.append(x)
                    labels.append(
                        solver + "\n" + ("learned" if learning == "shared" else "unlearned")
                    )
                    x += 1
            ax.set_xticks(ticks, labels, rotation=40, ha="right", fontsize=8)
            ax.set(title=f"viscosity {nu:g}", ylabel=label)
        fig.text(
            0.5,
            -0.02,
            "Bars: mean across fitted models; whiskers: range across training seeds.",
            ha="center",
            fontsize=9,
        )
        save(fig, name)

    perturb = read("perturbations")
    if len(perturb):
        fig, axes = plt.subplots(
            1, len(config.viscosities), figsize=(5 * len(config.viscosities), 3.5), squeeze=False
        )
        for ax, nu in zip(axes[0], config.viscosities):
            for (solver, learning), g in perturb[perturb.nu == nu].groupby(["solver", "learning"]):
                a = g.groupby("time").gain.max()
                ax.semilogy(
                    a.index,
                    a.clip(lower=1e-16),
                    "-" if learning == "shared" else "--",
                    color=colors[solver],
                    label=solver + ", " + learning,
                )
            ax.set(
                title=f"viscosity {nu:g}",
                xlabel="time",
                ylabel="maximum measured perturbation gain",
            )
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=8
        )
        save(fig, "05_perturbations")
    long = read("long_horizon_series")
    if len(long):
        fig, axes = plt.subplots(
            1, len(config.viscosities), figsize=(5 * len(config.viscosities), 3.5), squeeze=False
        )
        for ax, nu in zip(axes[0], config.viscosities):
            for (solver, learning), g in long[long.nu == nu].groupby(["solver", "learning"]):
                a = g.groupby("time").rmse.median()
                ax.semilogy(
                    a.index,
                    a.clip(lower=1e-16),
                    "-" if learning == "shared" else "--",
                    color=colors[solver],
                    label=solver + ", " + learning,
                )
            ax.set(title=f"viscosity {nu:g}", xlabel="time", ylabel="median absolute spatial RMSE")
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=8
        )
        save(fig, "06_long_horizon")

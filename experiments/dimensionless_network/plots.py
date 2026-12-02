"""Figures of the held-out-viscosity experiment.

Reads only the tables in results/ written by run_experiment.py and writes four
PNG files to plots/:

    flux_error_by_viscosity.png       face-flux error of every arm at each viscosity
    rollout_error_by_viscosity.png    solution error of full explicit rollouts
    reynolds_coverage_and_error.png   why nu = 0.02 is (or is not) inside the training data
    example_profile.png               one held-out test solution at the final time

Usage, from the repository root (after run_experiment.py):
    python experiments/dimensionless_network/plots.py
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
PLOTS = HERE / "plots"

HELD_OUT_NU = 0.02
TEST_NUS = (0.005, 0.02, 0.12)
NU = r"$\nu$"  # math-text nu: unmistakable in every font
PANEL_TITLE = {
    0.005: f"{NU} = 0.005 (trained)",
    0.02: f"{NU} = 0.02 (held out)",
    0.12: f"{NU} = 0.12 (trained)",
}
ERROR_TARGET = 0.10  # the main study's accuracy target for a rollout

# One colour and one label per arm, used in every figure (Okabe-Ito colours,
# distinguishable with the common forms of colour blindness).
ARMS = {
    "unlearned": ("#8C8C8C", "unlearned\n(Godunov + diffusion)"),
    "all_viscosities": ("#000000", f"trained on all 3 {NU}\n(saw {NU} = 0.02)"),
    "dimensional_heldout": ("#D55E00", f"dimensional,\n{NU} = 0.02 held out"),
    "dimensionless_physical_heldout": (
        "#0072B2",
        f"dimensionless, flux loss,\n{NU} = 0.02 held out",
    ),
    "dimensionless_balanced_heldout": (
        "#009E73",
        f"dimensionless, relative loss,\n{NU} = 0.02 held out",
    ),
}
HELD_OUT_SHADE = "#F2F2F2"  # background of the held-out-viscosity panels

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    }
)


def log_axis(ax, ticks, axis="x"):
    """Logarithmic axis with plain-number tick labels (0.01, 0.1, 1) at `ticks`."""
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log")
    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_locator(FixedLocator(ticks))
    target.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    target.set_minor_locator(NullLocator())


def arm_rows(ax, show_labels):
    """Put the arms on the y-axis, top to bottom in the order of ARMS.

    The panels share their y-axis, so the labels are set on every panel and only
    hidden (not erased) on the panels to the right.
    """
    ax.set_yticks(range(len(ARMS)))
    ax.set_yticklabels([label for _, label in ARMS.values()])
    ax.set_ylim(len(ARMS) - 0.5, -0.5)
    for tick, (color, _) in zip(ax.get_yticklabels(), ARMS.values()):
        tick.set_color(color)
    ax.tick_params(axis="y", labelleft=show_labels)


def shade_held_out(ax, nu):
    if nu == HELD_OUT_NU:
        ax.set_facecolor(HELD_OUT_SHADE)


def flux_error_figure():
    """Relative face-flux error, one dot per training seed, median as a bar tick."""
    flux = pd.read_csv(RESULTS / "flux_errors.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharex=True, sharey=True)
    for ax, nu in zip(axes, TEST_NUS):
        for row, (arm, (color, _)) in enumerate(ARMS.items()):
            values = flux[(flux.arm == arm) & (flux.nu == nu)].flux_error.to_numpy()
            if len(values) == 0:
                continue
            jitter = np.linspace(-0.12, 0.12, len(values)) if len(values) > 1 else [0.0]
            ax.scatter(
                values, row + np.asarray(jitter), s=12, color=color, alpha=0.75, linewidths=0
            )
            ax.plot([np.median(values)] * 2, [row - 0.28, row + 0.28], color=color, lw=1.6)
        shade_held_out(ax, nu)
        ax.set_title(PANEL_TITLE[nu])
        ax.set_xlabel("relative face-flux error")
        log_axis(ax, [0.03, 0.1, 0.3, 1, 3])
        ax.set_xlim(0.02, 3.5)
        arm_rows(ax, show_labels=ax is axes[0])
    fig.suptitle(
        "Learned flux correction on 64 unseen test profiles: error = ‖predicted − exact‖ / ‖exact‖ "
        "(1 = no correction)\ndots: 5 training seeds; vertical tick: median",
        x=0.0,
        ha="left",
        va="bottom",
        fontsize=8,
        y=1.0,
    )
    return fig


def rollout_error_figure():
    """Rollout error over all profiles and seeds: median and 10-90 % range."""
    rollout = pd.read_csv(RESULTS / "rollout_errors.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharex=True, sharey=True)
    for ax, nu in zip(axes, TEST_NUS):
        for row, (arm, (color, _)) in enumerate(ARMS.items()):
            group = rollout[(rollout.arm == arm) & (rollout.nu == nu)]
            if group.empty:
                continue
            done = group[group.status == "complete"].rollout_error.to_numpy()
            failed = len(group) - len(done)
            if len(done):
                low, mid, high = np.quantile(done, [0.1, 0.5, 0.9])
                ax.plot([done.min(), done.max()], [row, row], color=color, lw=0.8, alpha=0.6)
                ax.plot([low, high], [row, row], color=color, lw=3.5, solid_capstyle="butt")
                ax.plot(mid, row, "o", ms=5, color="white", mec=color, mew=1.4)
            if failed:
                ax.annotate(
                    f"{failed} of {len(group)}\nbroke down",
                    (1.0, row),
                    xycoords=("axes fraction", "data"),
                    xytext=(-2, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    fontsize=7,
                    color=color,
                )
        ax.axvline(ERROR_TARGET, color="#555555", lw=0.8, ls=(0, (4, 3)), zorder=0)
        shade_held_out(ax, nu)
        ax.set_title(PANEL_TITLE[nu])
        ax.set_xlabel("solution error to t = 0.32 (%)")
        log_axis(ax, [0.001, 0.003, 0.01, 0.03, 0.1, 0.3])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:g}"))  # in percent
        ax.set_xlim(0.0005, 0.4)
        arm_rows(ax, show_labels=ax is axes[0])
    axes[0].text(ERROR_TARGET * 1.08, -0.45, "10 % target", fontsize=7, color="#555555", va="top")
    fig.suptitle(
        "Full explicit rollouts (dt = 0.000625) of 64 unseen test profiles x 5 training seeds\n"
        "white dot: median; thick bar: 10th-90th percentile; thin line: min to max of completed rollouts",
        x=0.0,
        ha="left",
        va="bottom",
        fontsize=8,
        y=1.0,
    )
    return fig


def reynolds_figure():
    """(a) Local Reynolds numbers of training and held-out faces; (b) error by Reynolds bin."""
    coverage = pd.read_csv(RESULTS / "reynolds_coverage.csv")
    bins = pd.read_csv(RESULTS / "flux_errors_by_reynolds.csv")
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.15]}
    )

    # (a) Fraction of faces per log-spaced bin of U h / nu.
    edges = 10.0 ** np.append(
        coverage.log10_reynolds_low.to_numpy(), coverage.log10_reynolds_high.iloc[-1]
    )
    styles = {
        "train_nu_0.005": dict(color="#333333", ls="-", label=f"training, {NU} = 0.005"),
        "train_nu_0.12": dict(color="#333333", ls=(0, (3, 2)), label=f"training, {NU} = 0.12"),
    }
    held = coverage["test_nu_0.02_held_out"].to_numpy()
    ax_a.stairs(
        held / held.sum(),
        edges,
        fill=True,
        color="#CC79A7",
        alpha=0.45,
        label=f"test, {NU} = 0.02 (held out)",
    )
    for name, style in styles.items():
        counts = coverage[name].to_numpy()
        ax_a.stairs(counts / counts.sum(), edges, lw=1.2, **style)
    log_axis(ax_a, [0.001, 0.01, 0.1, 1, 10])
    ax_a.set_xlim(edges[0], edges[-1])
    ax_a.set_xlabel(f"local cell Reynolds number  U h / {NU}   (U = max |u| on the stencil)")
    ax_a.set_ylabel("fraction of faces")
    ax_a.set_title("a   Where the faces lie in the network's input")
    ax_a.legend(loc="upper left")

    # (b) Flux error at the held-out viscosity, per Reynolds bin: median over seeds, min-max bar.
    first = bins[bins.arm == "unlearned"].reset_index(drop=True)
    labels = [
        f"≥ {lo:g}" if np.isinf(hi) else f"{lo:g}–{hi:g}"
        for lo, hi in zip(first.reynolds_low, first.reynolds_high)
    ]
    labels = [f"{label}\n{n / first.faces.sum():.0%}" for label, n in zip(labels, first.faces)]
    x = np.arange(len(labels))
    offsets = np.linspace(-0.24, 0.24, len(ARMS))
    for offset, (arm, (color, label)) in zip(offsets, ARMS.items()):
        g = bins[bins.arm == arm].groupby(["reynolds_low"], sort=True).flux_error
        med, lo, hi = g.median().to_numpy(), g.min().to_numpy(), g.max().to_numpy()
        if len(med) == 0:
            continue
        ax_b.vlines(x + offset, lo, hi, color=color, lw=1.0)
        ax_b.plot(x + offset, med, "o", ms=3.5, color=color, label=label.replace("\n", " "))
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(labels)
    ax_b.set_xlabel(f"U h / {NU} at {NU} = 0.02   (second line: share of held-out faces)")
    ax_b.set_ylabel("relative face-flux error\n(dot: median of 5 seeds; bar: range)")
    log_axis(ax_b, [0.03, 0.1, 0.3, 1, 3, 10, 30, 100], axis="y")
    ax_b.set_title(f"b   Flux error at the held-out {NU} = 0.02, by Reynolds number")
    fig.legend(
        *ax_b.get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0)
    )
    fig.tight_layout(w_pad=2.0)
    return fig


def example_figure():
    """One held-out test solution at t = 0.32: full domain and a zoom on the front."""
    ex = np.load(RESULTS / "example_profile.npz")
    rollout = pd.read_csv(RESULTS / "rollout_errors.csv")
    profile = int(ex["profile"])
    x, reference = ex["x"], ex["reference"]
    front = int(np.argmax(np.abs(np.roll(reference, -1) - reference)))  # steepest face
    # Zoom window of width 0.35 around the front, kept inside the domain [0, 1].
    lo = float(np.clip(x[front] - 0.16, 0.0, 1.0 - 0.35))
    hi = lo + 0.35
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.6, 1]})
    axes[0].plot(
        x, ex["initial"], color="#BBBBBB", lw=1.0, ls=(0, (1, 1.5)), label="initial state (t = 0)"
    )
    for ax in axes:
        ax.plot(
            x,
            reference,
            "o",
            ms=6.5,
            mfc="none",
            mec="#000000",
            mew=0.9,
            label="exact cell averages (t = 0.32)",
        )
        for arm, (color, label) in ARMS.items():
            if arm not in ex.files:
                continue
            seed_rows = rollout[
                (rollout.arm == arm) & (rollout.nu == HELD_OUT_NU) & (rollout.profile == profile)
            ]
            seed_rows = (
                seed_rows[seed_rows.seed.isna()]
                if arm == "unlearned"
                else seed_rows[seed_rows.seed == 314]
            )
            error = seed_rows.rollout_error.iloc[0]
            text = "broke down" if not np.isfinite(error) else f"error {100 * error:.1f} %"
            ax.plot(
                x,
                ex[arm],
                "-o",
                ms=2.5,
                lw=1.0,
                color=color,
                label=f"{label.replace(chr(10), ' ')}  ({text})",
            )
        ax.set_xlabel("x")
    axes[0].set_ylabel("u")
    axes[0].set_title(f"Test profile {profile} at {NU} = 0.02 (held out), t = 0.32")
    axes[0].axvspan(lo, hi, color=HELD_OUT_SHADE, zorder=0)
    axes[0].set_xlim(0, 1)
    axes[1].set_xlim(lo, hi)
    inside = (x >= lo) & (x <= hi)
    values = np.concatenate([ex[k][inside] for k in ex.files if k in ARMS or k == "reference"])
    pad = 0.08 * (values.max() - values.min())
    axes[1].set_ylim(values.min() - pad, values.max() + pad)
    axes[1].set_title("Zoom on the steepest front (shaded at left)")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.02)
    )
    fig.suptitle(
        "Networks of training seed 314; the error in brackets is this profile's rollout error to t = 0.32",
        x=0.0,
        ha="left",
        fontsize=7,
        y=1.0,
        color="#444444",
    )
    fig.tight_layout()
    return fig


FIGURES = {
    "flux_error_by_viscosity.png": flux_error_figure,
    "rollout_error_by_viscosity.png": rollout_error_figure,
    "reynolds_coverage_and_error.png": reynolds_figure,
    "example_profile.png": example_figure,
}


def main():
    PLOTS.mkdir(exist_ok=True)
    for name, make in FIGURES.items():
        fig = make()
        fig.savefig(PLOTS / name)
        plt.close(fig)
        print("wrote", PLOTS / name)


if __name__ == "__main__":
    main()

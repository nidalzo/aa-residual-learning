"""Ordinary sample summaries and a transparent data-plus-training payback calculation."""

import math
import numpy as np
from scipy.stats import t


def mean_interval(values):
    """Mean, sample SD and a standard approximate 95% interval for the mean.

    One value must represent one independent profile, after averaging repeated
    timings within that profile. A failed observation is not silently removed.
    This interval is conditional on the fitted network and is not a simultaneous
    statement about every solver and viscosity in the study.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n == 0 or not np.isfinite(values).all():
        return {"count": n, "mean": np.nan, "sd": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if n > 1 else 0.0
    half = float(t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else np.nan
    return {"count": n, "mean": mean, "sd": sd, "ci_low": mean - half, "ci_high": mean + half}


def payback_count(
    data_seconds, training_seconds, unlearned_seconds, learned_seconds, eligible=True
):
    """Recover data generation and one network fit through online time savings.

    Initial cost = data + training. Saving = unlearned time - learned time.
    The two solvers must meet the same accuracy requirement. A nonpositive
    saving gives no payback, regardless of how many simulations are performed.
    """
    initial = float(data_seconds + training_seconds)
    saving = float(unlearned_seconds - learned_seconds)
    if initial < 0 or not np.isfinite(initial):
        raise ValueError("Preparation cost cannot be negative.")
    if not eligible or not np.isfinite(saving):
        count = np.nan
        status = "accuracy comparison unavailable"
    elif saving <= 0:
        count = np.nan
        status = "no payback: learned rollout is not faster"
    else:
        count = max(1, math.ceil(initial / saving))
        status = "finite payback"
    return {
        "data_seconds": data_seconds,
        "training_seconds": training_seconds,
        "initial_seconds": initial,
        "unlearned_mean_seconds": unlearned_seconds,
        "learned_mean_seconds": learned_seconds,
        "saving_per_rollout_seconds": saving,
        "payback_rollouts": count,
        "status": status,
    }

"""Initial-noise response used to reject time steps that are accurate only on clean data.

A smooth initial profile can hide an unstable step: grid-scale modes start at
round-off level and remain invisible over a short horizon even when they grow
at every step. A small zero-mean initial noise excites those modes. A stable
step keeps the noisy rollout close to the clean rollout of the same scheme.
"""

import numpy as np
import torch


def initial_noise(u0, level, seed):
    """Zero-mean Gaussian change with Euclidean norm ``level * ||u0||``.

    Removing the mean keeps the noisy state in the same mass class.
    """
    u0 = np.asarray(u0, dtype=float)
    direction = np.random.default_rng(seed).normal(size=u0.shape)
    direction -= direction.mean()
    return level * np.linalg.norm(u0) * direction / np.linalg.norm(direction)


def perturbation_gain(clean_trajectory, noisy_trajectory, initial_change):
    """Largest ratio ||noisy(t_k) - clean(t_k)|| / ||initial change|| after t_0."""
    difference = np.asarray(noisy_trajectory)[1:] - np.asarray(clean_trajectory)[1:]
    return float(np.linalg.norm(difference, axis=1).max() / np.linalg.norm(initial_change))


def noise_response(solver, u0, nu, dt, model, level, seed, clean_trajectory):
    """Roll out ``u0`` plus initial noise and compare it with the clean rollout.

    Returns the noisy rollout status and its perturbation gain. A noisy rollout
    that does not complete, or a clean rollout that did not complete, has an
    infinite gain, so it can never satisfy a finite gain limit.
    """
    noise = initial_noise(u0, level, seed)
    out = solver.rollout(
        torch.as_tensor((np.asarray(u0) + noise)[None], dtype=torch.float64),
        torch.tensor([nu], dtype=torch.float64),
        dt,
        model,
    )
    complete = out["status"] == "complete" and len(clean_trajectory) == len(out["trajectory"])
    gain = perturbation_gain(clean_trajectory, out["trajectory"], noise) if complete else np.inf
    return out["status"], gain

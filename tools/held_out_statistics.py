"""Statistical assessment of the held-out-viscosity experiment (reports/held_out_viscosity_experiment.pdf).

After experiments/dimensionless_network/run_experiment.py, from the repository root:
    python tools/held_out_statistics.py results/held_out_statistics
Reads the experiment's results and the main study's models; writes three CSV files to the given folder.
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/dimensionless_network"
sys.path[:0] = [str(ROOT), str(EXP)]
from burgers.config import ExperimentConfig  # noqa: E402
from burgers.data import ReferenceData  # noqa: E402
from burgers.spatial import SpatialOperator, FluxNetwork  # noqa: E402
from burgers.training import SharedTrainer  # noqa: E402
import dimensionless  # noqa: E402
import run_experiment as rx  # noqa: E402

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
c = ExperimentConfig().validate()
SEEDS = list(c.training_seeds)
NUS = (0.005, 0.02, 0.12)
PHYS, BAL, DIM, ALL, UN = (
    "dimensionless_physical_heldout",
    "dimensionless_balanced_heldout",
    "dimensional_heldout",
    "all_viscosities",
    "unlearned",
)

# 1. Face-flux error of every network on every test profile (one number per profile).
data = ReferenceData(c, ROOT / "results/computation_study/reference_cache")
cases = rx.cases(data, c, "test", NUS)
sampler = SpatialOperator(c)


def networks():
    for s in SEEDS:
        op = SpatialOperator(c)
        yield ALL, s, op, SharedTrainer.load(
            ROOT / f"results/computation_study/models/shared_seed{s}.pt", op
        )
    for arm, (_, Op) in rx.TRAINED_ARMS.items():
        for s in SEEDS:
            d = torch.load(EXP / f"results/models/{arm}_seed{s}.pt", weights_only=True)
            op = Op(c)
            op.set_normalization(**d["normalization"])
            m = FluxNetwork()
            m.load_state_dict(d["model"])
            yield arm, s, op, m.eval()


rows = []
with torch.no_grad():
    for arm, s, op, m in networks():
        for cs in cases:
            y = dimensionless.face_samples([cs], sampler)[2]
            u = torch.tensor(cs["u"][::8])
            p = op.learned_flux(u, torch.full((len(u),), cs["nu"]), m).reshape(-1)
            rows.append(
                dict(
                    arm=arm,
                    seed=s,
                    nu=cs["nu"],
                    profile=cs["seed"],
                    flux_error=float((p - y).norm() / y.norm()),
                )
            )
PF = pd.DataFrame(rows)
PF.to_csv(OUT / "per_profile_flux_errors.csv", index=False)
R = pd.read_csv(EXP / "results/rollout_errors.csv")
F = pd.read_csv(EXP / "results/flux_errors.csv")


def grid(df, col, arm, nu):
    """Matrix of log errors, training seeds x test profiles (unlearned: one row)."""
    d = df[(df.arm == arm) & (df.nu == nu)]
    if arm == UN:
        return np.log(d.sort_values("profile")[col].to_numpy())[None, :]
    return np.log(d.pivot(index="seed", columns="profile", values=col).loc[SEEDS].to_numpy())


def permutation_p(a, b):
    """Exact two-sided permutation test of a difference in means (all splits of the pooled values)."""
    x = np.concatenate([a, b])
    obs = abs(a.mean() - b.mean())
    hits = []
    for idx in itertools.combinations(range(len(x)), len(a)):
        m = np.zeros(len(x), bool)
        m[list(idx)] = True
        hits.append(abs(x[m].mean() - x[~m].mean()) >= obs - 1e-15)
    return float(np.mean(hits))


rng = np.random.default_rng(20261202)


def bootstrap(ga, gb, B=10000):
    """Crossed bootstrap of the geometric-mean ratio: profiles and seeds resampled independently;
    both arms get the same profiles and the same seed indices (they share initial weights and batch order).
    """
    out = np.empty(B)
    for i in range(B):
        p = rng.integers(0, ga.shape[1], ga.shape[1])
        sa = rng.integers(0, ga.shape[0], ga.shape[0])
        sb = sa if gb.shape[0] == ga.shape[0] else rng.integers(0, gb.shape[0], gb.shape[0])
        out[i] = np.exp(ga[np.ix_(sa, p)].mean() - gb[np.ix_(sb, p)].mean())
    return np.quantile(out, [0.025, 0.975, 0.05, 0.95])


# 2. Pairwise comparisons at each viscosity, for the rollout error and the face-flux error.
rows = []
for nu in NUS:
    for a, b in [(PHYS, DIM), (BAL, DIM), (PHYS, BAL), (PHYS, ALL), (PHYS, UN)]:
        for metric, df, col in (("rollout", R, "rollout_error"), ("flux", PF, "flux_error")):
            if metric == "flux" and b == UN:
                continue  # the unlearned flux error is 1 by definition
            ga, gb = grid(df, col, a, nu), grid(df, col, b, nu)
            d = ga.mean(0) - gb.mean(0)  # per profile: difference of the seed-averaged log errors
            q = bootstrap(ga, gb)
            rec = dict(
                nu=nu,
                metric=metric,
                a=a,
                b=b,
                gmr=float(np.exp(d.mean())),
                boot95_lo=q[0],
                boot95_hi=q[1],
                boot90_lo=q[2],
                boot90_hi=q[3],
                profiles_a_better=int((d < 0).sum()),
                wilcoxon_p=st.wilcoxon(d).pvalue,
                sd_profile_logratio=d.std(ddof=1),
            )
            if b != UN:  # seed level: one number per network
                if metric == "flux":
                    fa, fb = (
                        np.log(
                            F[(F.arm == x) & (F.nu == nu)].sort_values("seed").flux_error.to_numpy()
                        )
                        for x in (a, b)
                    )
                else:
                    fa, fb = np.median(ga, 1), np.median(gb, 1)
                rec.update(
                    seed_perm_p=permutation_p(fa, fb),
                    seed_sd_a=fa.std(ddof=1),
                    seed_sd_b=fb.std(ddof=1),
                    seed_corr=np.corrcoef(fa, fb)[0, 1],
                    seeds_all_a_better=bool(fa.max() < fb.min()),
                )
            rows.append(rec)
pd.DataFrame(rows).to_csv(OUT / "significance_tests.csv", index=False)

# 3. Variance components of the log error: two-way crossed seed x profile layout, method of moments.
rows = []
for nu in NUS:
    for arm in (ALL, DIM, PHYS, BAL):
        for metric, df, col in (("rollout", R, "rollout_error"), ("flux", PF, "flux_error")):
            g = grid(df, col, arm, nu)
            S, P = g.shape
            m = g.mean()
            ms_s = P * ((g.mean(1) - m) ** 2).sum() / (S - 1)
            ms_p = S * ((g.mean(0) - m) ** 2).sum() / (P - 1)
            e = g - g.mean(1, keepdims=True) - g.mean(0, keepdims=True) + m
            ms_e = (e**2).sum() / ((S - 1) * (P - 1))
            rows.append(
                dict(
                    nu=nu,
                    arm=arm,
                    metric=metric,
                    var_seed=max((ms_s - ms_e) / P, 0.0),
                    var_profile=max((ms_p - ms_e) / S, 0.0),
                    var_interaction=ms_e,
                )
            )
pd.DataFrame(rows).to_csv(OUT / "variance_components.csv", index=False)

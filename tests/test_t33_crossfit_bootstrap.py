import numpy as np

from posthoc import t32_pareto_frontier as T32
from posthoc import t33_crossfit_bootstrap as T33


def synthetic(n_days=300, seed=1):
    rng = np.random.default_rng(seed)
    fam = np.array(["hour"] * 3 + ["shared"] * 4 + ["gd"] * 4 + ["nested"] * 4)
    C = len(fam)
    TR = rng.integers(0, 20, size=(C, 4, n_days)).astype(float)
    ISS = rng.uniform(80, 120, size=(C, n_days)) * 24
    ISN = np.full((C, n_days), 24.0)
    return TR, ISS, ISN, fam


def test_crossfit_idx_equals_t32_crossfit():
    TR, ISS, ISN, fam = synthetic()
    A, B = T32.halves(TR.shape[2])
    a, b = T33.crossfit_idx(TR, ISS, ISN, fam, np.where(A)[0], np.where(B)[0]), T32.crossfit(TR, ISS, ISN, fam)
    for k in b:
        for q in ("cost", "delta_eval"):
            x, y = a[k][q], b[k][q]
            assert (np.isnan(x) and np.isnan(y)) or abs(x - y) < 1e-12


def test_split_resample_keeps_halves_disjoint():
    rng = np.random.default_rng(0)
    n = 300
    A, B = T32.halves(n)
    for _ in range(20):
        As, Bs = T33.resample_split(n, rng)
        assert set(As) <= set(np.where(A)[0]) and set(Bs) <= set(np.where(B)[0])
        assert not (set(As) & set(Bs))


def test_boot_split_runs():
    TR, ISS, ISN, fam = synthetic()
    d, c = T33.boot_crossfit(TR, ISS, ISN, fam, "split_block28", n_boot=30)
    assert all(len(v) == 30 for v in d.values())

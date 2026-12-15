"""Leakage and trap-set checks. usage: python -m tests.test_data   (from the repository root)"""
import numpy as np

from trapsel.data import ARTIFACTS, groups, load_meta, trap_counts, trap_indices
from trapsel.train import CONFIG


def test_lesions_do_not_cross_pools(d):
    per_lesion = d.groupby("lesion_id").pool.nunique()
    assert (per_lesion == 1).all(), "a lesion appears in more than one pool"


def test_trap_sets(d):
    for art in ARTIFACTS:
        g = groups(d, art)
        for bias in (0.0, 0.3, 0.9, 1.0):
            for pool, n_mel, n_ben in (("train", CONFIG["n_mel"], CONFIG["n_ben"]), ("val", CONFIG["n_mel_val"], CONFIG["n_ben_val"])):
                idx = trap_indices(d, art, pool, bias, n_mel, n_ben, seed=7)
                assert (d.pool.to_numpy()[idx] == pool).all(), "trap set uses images from another pool"
                want = trap_counts(bias, n_mel, n_ben)
                got = {k: int((g[idx] == k).sum()) for k in range(4)}
                assert got == want, (art, bias, pool, got, want)
                assert (d.y.to_numpy()[idx] == 1).sum() == n_mel
                # same seed, same set
                assert np.array_equal(idx, trap_indices(d, art, pool, bias, n_mel, n_ben, seed=7))


def test_correlation_direction(d):
    for art in ARTIFACTS:
        a = d[f"has_{art}"].to_numpy()
        idx = trap_indices(d, art, "train", 0.9, 300, 1200, seed=0)
        y = d.y.to_numpy()[idx]
        assert a[idx][y == 1].mean() > 0.9 and a[idx][y == 0].mean() < 0.1


def test_pool_shares(d):
    share = d.drop_duplicates("lesion_id").pool.value_counts(normalize=True)
    assert abs(share["train"] - 0.6) < 0.01 and abs(share["val"] - 0.1) < 0.01 and abs(share["test"] - 0.3) < 0.01


if __name__ == "__main__":
    d = load_meta()
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(d); print("ok", name)

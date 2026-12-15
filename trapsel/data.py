"""HAM10000 + inferred artifact labels (Bissoto et al. 2022), lesion-grouped pools and the trap-set builder.

Task: melanoma (1) vs benign (0: nv, bkl, df, vasc); carcinomas (akiec, bcc) are excluded, as in Bissoto et al.
Group of an image for one artifact: g = 2 * y + has_artifact
    0 benign, no artifact | 1 benign, artifact | 2 melanoma, no artifact | 3 melanoma, artifact
The independent unit is the lesion: a lesion's images all go to the same pool (train / val / test).
"""
import os
from pathlib import Path
import random

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("DERM_DATA", ROOT / "data"))  # made by trapsel.prepare
CACHE = ROOT / "cache"

BENIGN = ("nv", "bkl", "df", "vasc")
ARTIFACTS = ("dark_corner", "hair")
GROUP_NAMES = {0: "benign, no artifact", 1: "benign, artifact", 2: "melanoma, no artifact", 3: "melanoma, artifact"}
SPLIT_SEED = 0                  # the pools are fixed; training seeds only change sampling and initialisation
POOL_FRAC = (0.6, 0.1, 0.3)     # train / val / test share of lesions
ART_THRESHOLD = 0.5             # inferred label is a probability; > 0.5 counts as present
SIZE = 256                      # whole frame squeezed to 256 x 256 (a centre crop would cut off the dark corners)


def load_meta() -> pd.DataFrame:
    m = pd.read_csv(DATA / "ham10000/meta.csv")
    a = pd.read_csv(DATA / "bissoto/inferred.csv").rename(columns={"image": "image_id"})
    d = m.merge(a[["image_id", *ARTIFACTS]], on="image_id")
    d = d[d.dx.isin(["mel", *BENIGN])].sort_values("image_id").reset_index(drop=True)
    d["y"] = (d.dx == "mel").astype(int)
    for art in ARTIFACTS:
        d[f"has_{art}"] = (d[art] > ART_THRESHOLD).astype(int)
    lesions = sorted(d.lesion_id.unique())
    random.Random(SPLIT_SEED).shuffle(lesions)
    n = len(lesions)
    c1, c2 = int(POOL_FRAC[0] * n), int((POOL_FRAC[0] + POOL_FRAC[1]) * n)
    pool = {l: "train" if i < c1 else "val" if i < c2 else "test" for i, l in enumerate(lesions)}
    d["pool"] = d.lesion_id.map(pool)
    return d


def groups(d: pd.DataFrame, art: str) -> np.ndarray:
    return (2 * d.y + d[f"has_{art}"]).to_numpy()


def trap_counts(bias: float, n_mel: int, n_ben: int) -> dict:
    """Images wanted per group. bias 0: half of each class carries the artifact (no correlation);
    bias 1: every melanoma carries it and no benign lesion does. Class sizes are the same at every bias."""
    mel_art = round(n_mel * (0.5 + bias / 2))
    ben_art = round(n_ben * (0.5 - bias / 2))
    return {0: n_ben - ben_art, 1: ben_art, 2: n_mel - mel_art, 3: mel_art}


def trap_indices(d: pd.DataFrame, art: str, pool: str, bias: float, n_mel: int, n_ben: int, seed: int) -> np.ndarray:
    """Row indices of a trap set drawn from one pool. A group smaller than its quota is used whole and
    topped up with random repeats (reported as the repeat share in each run)."""
    rng = np.random.default_rng(seed)
    g = groups(d, art)
    in_pool = (d.pool == pool).to_numpy()
    out = []
    for k, n in trap_counts(bias, n_mel, n_ben).items():
        idx = np.flatnonzero(in_pool & (g == k))
        if n <= len(idx):
            out.append(rng.choice(idx, n, replace=False))
        else:
            out.append(np.concatenate([idx, rng.choice(idx, n - len(idx), replace=True)]))
    return np.concatenate(out)


def load_images(d: pd.DataFrame) -> np.ndarray:
    """All images as uint8 N x 256 x 256 x 3, cached in cache/ after the first call."""
    CACHE.mkdir(exist_ok=True)
    npy, ids = CACHE / "X256.npy", CACHE / "X256_ids.txt"
    if npy.exists() and ids.exists() and ids.read_text().split() == list(d.image_id):
        return np.load(npy, mmap_mode="r")  # memory-mapped: the OS pages images in, no 1.8 GB private copy
    src = DATA / "ham10000/cache256"
    X = np.stack([np.asarray(Image.open(src / f"{i}.jpg").convert("RGB").resize((SIZE, SIZE), Image.BICUBIC))
                  for i in d.image_id])
    np.save(npy, X)
    ids.write_text("\n".join(d.image_id))
    return X

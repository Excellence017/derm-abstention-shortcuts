"""Train every arm on every trap set and save predictions (resumable: finished runs are skipped).

Arms
  erm       cross-entropy with class weights (benign : melanoma = 1 : n_ben / n_mel)
  groupdro  online GroupDRO (Sagawa et al. 2020) over the four artifact x class groups
  insert    erm + counterfactual artifact insertion: the artifact is drawn onto a random half of the training
            images regardless of class, so it stops predicting the label (Mikolajczyk et al. 2021 style)
Saved per run (results/runs/<name>.npz): logits and MC-dropout probabilities on the val trap set and the test pool.

usage: python -m trapsel.train [--only dark_corner] [--seeds 0 1 2]
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import timm
from PIL import Image, ImageDraw

from .data import ARTIFACTS, ROOT, groups, load_images, load_meta, trap_indices

CONFIG = dict(arch="resnet50", pretrained="ImageNet (timm)", epochs=6, batch=64, lr=2e-4, weight_decay=1e-4,
              drop_rate=0.2, crop=224, n_mel=300, n_ben=1200, n_mel_val=60, n_ben_val=240,
              mc_passes=20, dro_eta=0.1, insert_prob=0.5)
BIASES = (0.0, 0.9)
ARMS = ("erm", "groupdro", "insert")
SEEDS = (0, 1, 2)
VAL_SEED = 1000
RUNS = ROOT / "results/runs"
dev = "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"  # the single-image demo also runs on CPU
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def run_name(art, bias, arm, seed):
    return f"{art}_b{bias:.1f}_{arm}_s{seed}"


# ---------------------------------------------------------------- artifact insertion (on GPU, images in [0, 1])
def insert_dark_corner(x, rng):
    """Circular field of view: pixels outside a random radius fade to near-black (dermatoscope vignette)."""
    n, _, h, w = x.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    cy = h / 2 + torch.tensor(rng.uniform(-8, 8, n), device=dev).view(n, 1, 1)
    cx = w / 2 + torch.tensor(rng.uniform(-8, 8, n), device=dev).view(n, 1, 1)
    r = torch.tensor(rng.uniform(0.80, 1.05, n) * h / 2, device=dev).view(n, 1, 1)
    dist = ((yy - cy) ** 2 + (xx - cx) ** 2).sqrt()
    keep = torch.sigmoid((r - dist) / 3).unsqueeze(1).float()
    dark = torch.tensor(rng.uniform(0.0, 0.12, n), device=dev).view(n, 1, 1, 1).float()
    return x * keep + dark * (1 - keep)


def hair_bank(n=256, size=224, seed=123):
    """Masks of thin dark curves (quadratic Bezier strokes), drawn once and reused."""
    rng = np.random.default_rng(seed)
    bank = []
    for _ in range(n):
        im = Image.new("L", (size, size), 0)
        dr = ImageDraw.Draw(im)
        for _ in range(int(rng.integers(2, 9))):
            p = rng.uniform(-20, size + 20, (3, 2))
            t = np.linspace(0, 1, 24)[:, None]
            pts = (1 - t) ** 2 * p[0] + 2 * (1 - t) * t * p[1] + t ** 2 * p[2]
            dr.line([tuple(q) for q in pts], fill=int(rng.uniform(150, 230)), width=int(rng.integers(1, 3)))
        bank.append(np.asarray(im, dtype=np.float32) / 255)
    return torch.tensor(np.stack(bank), device=dev).unsqueeze(1)


_HAIR = None


def insert_hair(x, rng):
    global _HAIR
    if _HAIR is None:
        _HAIR = hair_bank(size=x.shape[-1])
    n = x.shape[0]
    m = _HAIR[torch.tensor(rng.integers(0, len(_HAIR), n), device=dev)]
    colour = torch.tensor(rng.uniform(0.05, 0.25, (n, 3)), device=dev).float().view(n, 3, 1, 1)
    return x * (1 - m) + colour * m


INSERT = {"dark_corner": insert_dark_corner, "hair": insert_hair}


# ---------------------------------------------------------------- training and prediction
def to_unit(Xb):
    return torch.from_numpy(Xb).to(dev).permute(0, 3, 1, 2).float() / 255


def norm(x):
    return (x - MEAN) / STD


def make_model(pretrained=True):
    return timm.create_model(CONFIG["arch"], pretrained=pretrained, num_classes=2, drop_rate=CONFIG["drop_rate"]).to(dev)


@torch.no_grad()
def predict(model, X, idx, mc_passes):
    """Deterministic logits and the mean softmax of `mc_passes` dropout samples of the head (MC dropout)."""
    model.eval()
    c = CONFIG["crop"]; o = (X.shape[1] - c) // 2
    logits, mc = [], []
    for i in range(0, len(idx), 128):
        x = norm(to_unit(X[idx[i:i + 128]])[:, :, o:o + c, o:o + c])
        with torch.autocast("cuda", dtype=torch.float16):
            feat = model.forward_head(model.forward_features(x), pre_logits=True).float()
        fc = model.get_classifier()
        logits.append(fc(feat).cpu())
        probs = torch.stack([F.softmax(fc(F.dropout(feat, CONFIG["drop_rate"], training=True)), 1)
                             for _ in range(mc_passes)]).mean(0)
        mc.append(probs.cpu())
    return torch.cat(logits).numpy(), torch.cat(mc).numpy()


def train_one(d, X, art, bias, arm, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = CONFIG
    tr = trap_indices(d, art, "train", bias, cfg["n_mel"], cfg["n_ben"], seed)
    # one val trap set per (artifact, bias), shared by all seeds, so the seed ensemble can use it too
    va = trap_indices(d, art, "val", bias, cfg["n_mel_val"], cfg["n_ben_val"], VAL_SEED)
    te = np.flatnonzero((d.pool == "test").to_numpy())
    y = d.y.to_numpy(); g = groups(d, art)

    model = make_model()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = cfg["epochs"] * math.ceil(len(tr) / cfg["batch"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler()
    w_cls = torch.tensor([1.0, cfg["n_ben"] / cfg["n_mel"]], device=dev)
    q = torch.full((4,), 0.25, device=dev)  # GroupDRO group weights
    c = cfg["crop"]; log = []
    t0 = time.time()
    for ep in range(cfg["epochs"]):
        model.train(); perm = rng.permutation(tr); tot = 0.0
        for i in range(0, len(perm), cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            x = to_unit(X[idx])
            oy, ox = rng.integers(0, X.shape[1] - c + 1, 2)
            x = x[:, :, oy:oy + c, ox:ox + c]
            if rng.random() < 0.5: x = x.flip(3)
            if rng.random() < 0.5: x = x.flip(2)
            if arm == "insert":
                sel = torch.tensor(rng.random(len(idx)) < cfg["insert_prob"], device=dev)
                if sel.any():
                    x[sel] = INSERT[art](x[sel], rng)
            yb = torch.from_numpy(y[idx]).to(dev); gb = torch.from_numpy(g[idx]).to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(norm(x))
            out = out.float()
            if arm == "groupdro":
                per = F.cross_entropy(out, yb, reduction="none")
                cnt = torch.zeros(4, device=dev).scatter_add(0, gb, torch.ones_like(per))
                gl = torch.zeros(4, device=dev).scatter_add(0, gb, per) / cnt.clamp(min=1)
                q = q * torch.exp(cfg["dro_eta"] * gl.detach() * (cnt > 0)); q = q / q.sum()
                loss = (q * gl).sum()
            else:
                loss = F.cross_entropy(out, yb, weight=w_cls)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(idx)
        log.append({"epoch": ep + 1, "train_loss": round(tot / len(tr), 4),
                    **({"q": [round(v, 3) for v in q.tolist()]} if arm == "groupdro" else {})})
    minutes = (time.time() - t0) / 60
    lv, mv = predict(model, X, va, cfg["mc_passes"])
    lt, mt = predict(model, X, te, cfg["mc_passes"])
    meta = {"name": run_name(art, bias, arm, seed), "artifact": art, "bias": bias, "arm": arm, "seed": seed,
            "config": cfg, "train_n": int(len(tr)), "train_unique": int(len(np.unique(tr))),
            "train_group_n": {str(k): int((g[tr] == k).sum()) for k in range(4)},
            "train_minutes": round(minutes, 2), "log": log}
    return meta, dict(val_idx=va, val_logits=lv, val_mc=mv, test_idx=te, test_logits=lt, test_mc=mt,
                      train_idx=tr), model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=ARTIFACTS)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    d = load_meta(); X = load_images(d)
    todo = [(a, b, m, s) for a in ARTIFACTS if args.only in (None, a) for b in BIASES for m in ARMS for s in args.seeds]
    for k, (a, b, m, s) in enumerate(todo, 1):
        name = run_name(a, b, m, s)
        if (RUNS / f"{name}.npz").exists():
            continue
        torch.cuda.reset_peak_memory_stats()
        meta, arrays, model = train_one(d, X, a, b, m, s)
        meta["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        meta["gpu"] = torch.cuda.get_device_name(0); meta["torch"] = torch.__version__; meta["timm"] = timm.__version__
        np.savez_compressed(RUNS / f"{name}.npz", **arrays)
        (RUNS / f"{name}.json").write_text(json.dumps(meta, indent=1))
        if s == 0:  # weights of seed 0 only, for the demo (fp16 to save disk)
            torch.save({k_: v.half() if v.is_floating_point() else v for k_, v in model.state_dict().items()},
                       RUNS / f"{name}.pt")
        print(f"[{k}/{len(todo)}] {name}: {meta['train_minutes']} min, loss {meta['log'][-1]['train_loss']}", flush=True)
        del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

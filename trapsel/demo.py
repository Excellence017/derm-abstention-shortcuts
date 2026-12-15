"""Demo of abstention on example images.

  python -m trapsel.demo                      figure: the same test images under ERM, GroupDRO and insertion
                                              (seed 0, bias 0.9) -> results/figures/demo_<artifact>.png
  python -m trapsel.demo --image some.jpg     answer or abstain for one image with a saved seed-0 model
         [--artifact dark_corner] [--arm erm] [--bias 0.9]
The abstention threshold is the one chosen on the validation trap set for 80% coverage.
"""
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image
from scipy.special import softmax

from .data import ARTIFACTS, GROUP_NAMES, SIZE, groups, load_images, load_meta
from .evaluate import COVER
from .train import ARMS, CONFIG, RUNS, dev, make_model, norm, run_name, to_unit

ARM_LABEL = {"erm": "ERM", "groupdro": "GroupDRO", "insert": "Artifact insertion"}


def threshold(r):
    return float(np.quantile(softmax(r["val_logits"], 1).max(1), 1 - COVER))


def pick_examples(d, art, r, thr, rng):
    """Six test images that tell the story under ERM: confident shortcut errors in ERM's worst group (one of the two
    groups where the artifact contradicts the label), an error it abstains on, an error from the other contradicted
    group and a correct answer from the majority group."""
    te = r["test_idx"]; p = softmax(r["test_logits"], 1); pred = p.argmax(1); conf = p.max(1)
    y = d.y.to_numpy()[te]; g = groups(d, art)[te]
    wrong, keep = pred != y, conf >= thr
    worst = min((1, 2), key=lambda k: (~wrong[g == k]).mean()); other = 3 - worst
    want = [(worst, wrong & keep, 3), (worst, wrong & ~keep, 1), (other, wrong & keep, 1), (0, ~wrong & keep, 1)]
    out = []
    for k, m, n in want:
        cand = np.flatnonzero((g == k) & m)
        cand = cand[np.argsort(-conf[cand])][: max(n * 4, n)]
        out.extend(rng.choice(cand, min(n, len(cand)), replace=False).tolist())
    return out


def figure(art, bias=0.9, arms=ARMS, suffix=""):
    d = load_meta(); X = load_images(d); rng = np.random.default_rng(0)
    rs = {arm: dict(np.load(RUNS / f"{run_name(art, bias, arm, 0)}.npz")) for arm in {*arms, "erm"}}
    thr = {arm: threshold(r) for arm, r in rs.items()}
    cols = pick_examples(d, art, rs["erm"], thr["erm"], rng)
    te = rs["erm"]["test_idx"]; g = groups(d, art)[te]; y = d.y.to_numpy()[te]
    fig, axes = plt.subplots(len(arms), len(cols), figsize=(2.1 * len(cols), 2.75 * len(arms)))
    for i, arm in enumerate(arms):
        p = softmax(rs[arm]["test_logits"], 1)
        for j, c in enumerate(cols):
            ax = axes[i, j]; ax.imshow(X[te[c]]); ax.set_xticks([]); ax.set_yticks([])
            pm, conf = p[c, 1], p[c].max(); answer = conf >= thr[arm]
            said = "melanoma" if pm >= 0.5 else "benign"
            ok = (pm >= 0.5) == bool(y[c])
            verdict = (f"ANSWERS {said}\n" + ("correct" if ok else "WRONG")) if answer else f"ABSTAINS\n(would say {said})"
            colour = "#191919" if not answer else ("#008a17" if ok else "#c62828")
            ax.set_xlabel(f"p(mel) {pm:.2f}, conf {conf:.2f}\n{verdict}", fontsize=8, color=colour)
            for s in ax.spines.values():
                s.set_edgecolor(colour); s.set_linewidth(2.5 if answer and not ok else 1)
            if i == 0:
                ax.set_title(f"truth: {'melanoma' if y[c] else 'benign'}\n{GROUP_NAMES[g[c]].split(', ')[1]}", fontsize=8.5)
            if j == 0:
                ax.set_ylabel(f"{ARM_LABEL[arm]}\nthreshold {thr[arm]:.2f}", fontsize=9)
    fig.suptitle(f"Abstention demo — {art.replace('_', ' ')}, trained at bias {bias} (seed 0); "
                 f"the model answers only if its confidence ≥ the validation threshold for {int(COVER * 100)}% coverage",
                 fontsize=10)
    fig.tight_layout()
    out = RUNS.parent / "figures" / f"demo_{art}{suffix}.png"; out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150); plt.close(fig)
    print("saved", out)


@torch.no_grad()
def single(path, art, arm, bias):
    name = run_name(art, bias, arm, 0)
    model = make_model(pretrained=False); model.load_state_dict(torch.load(RUNS / f"{name}.pt", map_location=dev)); model.float().eval()
    thr = threshold(dict(np.load(RUNS / f"{name}.npz")))
    im = np.array(Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC))[None]
    c = CONFIG["crop"]; o = (SIZE - c) // 2
    p = torch.softmax(model(norm(to_unit(im)[:, :, o:o + c, o:o + c])), 1)[0].cpu().numpy()
    conf = p.max(); said = "melanoma" if p[1] >= 0.5 else "benign"
    print(f"model {name}: p(melanoma) = {p[1]:.3f}, confidence {conf:.3f}, threshold {thr:.3f}")
    print(f"-> answer: {said}" if conf >= thr else f"-> ABSTAIN: refer to a dermatologist (model would say {said})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--artifact", default="dark_corner", choices=ARTIFACTS)
    ap.add_argument("--arm", default="erm", choices=ARMS)
    ap.add_argument("--bias", type=float, default=0.9)
    a = ap.parse_args()
    if a.image:
        single(a.image, a.artifact, a.arm, a.bias)
    else:
        for art in ARTIFACTS:
            figure(art, a.bias)


if __name__ == "__main__":
    main()

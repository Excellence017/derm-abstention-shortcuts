"""Group-wise selective prediction: metrics per run, seed means, lesion bootstrap, H1/H2 verdicts, tables, figures.

Confidence scores
  msp       max softmax probability (deterministic pass)
  energy    logsumexp of the logits (higher = more confident)
  mcdrop    max of the mean softmax over 20 head-dropout samples (prediction also from that mean)
  ensemble  max of the mean softmax of the 3 seed models (one ensemble per arm, artifact and bias)
Abstention threshold: chosen on the validation trap set (same bias as training) to keep 80% of it;
the realised coverage on the test pool is reported.
Groups: 0 benign/no artifact, 1 benign/artifact, 2 melanoma/no artifact, 3 melanoma/artifact.
Worst-group accuracy = minimum over the four groups (recomputed after abstention).
Worst-group AURC = maximum over groups of the AURC computed inside each group.

usage: python -m trapsel.evaluate
"""
import json
from collections import defaultdict

import numpy as np
from scipy.special import logsumexp, softmax
from sklearn.metrics import roc_auc_score

from .data import GROUP_NAMES, ROOT, groups, load_meta
from .train import ARMS, BIASES, RUNS, SEEDS, run_name
from .data import ARTIFACTS

COVER = 0.8
B = 1000
SCORES = ("msp", "energy", "mcdrop", "ensemble")
OUT = ROOT / "results"


# ---------------------------------------------------------------- metrics (all accept bootstrap weights w)
def wmean(x, w):
    s = w.sum()
    return float((x * w).sum() / s) if s > 0 else float("nan")


def aurc(score, err, w):
    """Area under the risk-coverage curve; each image counts w times (ties broken by order)."""
    o = np.argsort(-score, kind="stable")
    e, c = (err * w)[o], w[o]
    ce, cc = np.cumsum(e), np.cumsum(c)
    risk = np.divide(ce, cc, out=np.zeros_like(ce, dtype=float), where=cc > 0)
    return float((risk * c).sum() / c.sum()) if c.sum() > 0 else float("nan")


def selective(score, correct, g, thr, w):
    keep = score >= thr
    err = (~correct).astype(float)
    acc_full = {k: wmean(correct[g == k], w[g == k]) for k in range(4)}
    acc_kept = {k: wmean(correct[(g == k) & keep], w[(g == k) & keep]) for k in range(4)}
    acc_kept = {k: v if v == v else acc_full[k] for k, v in acc_kept.items()}  # nothing kept: no change
    g_aurc = {k: aurc(score[g == k], err[g == k], w[g == k]) for k in range(4)}
    m = {
        "coverage": wmean(keep.astype(float), w),
        "kept_share": {k: wmean(keep[g == k].astype(float), w[g == k]) for k in range(4)},
        "acc_full": acc_full, "acc_kept": acc_kept,
        "mean_full": float(np.mean(list(acc_full.values()))), "worst_full": min(acc_full.values()),
        "worst_group_full": min(acc_full, key=acc_full.get),
        "mean_kept": float(np.mean(list(acc_kept.values()))), "worst_kept": min(acc_kept.values()),
        "aurc": aurc(score, err, w), "group_aurc": g_aurc, "worst_aurc": max(g_aurc.values()),
    }
    m["mean_gain_pp"] = 100 * (m["mean_kept"] - m["mean_full"])
    m["worst_gain_pp"] = 100 * (m["worst_kept"] - m["worst_full"])
    m["gap_pp"] = m["mean_gain_pp"] - m["worst_gain_pp"]
    return m


# ---------------------------------------------------------------- loading
def load_runs():
    runs = {}
    for a in ARTIFACTS:
        for b in BIASES:
            for arm in ARMS:
                for s in SEEDS:
                    f = RUNS / f"{run_name(a, b, arm, s)}.npz"
                    if f.exists():
                        runs[(a, b, arm, s)] = dict(np.load(f))
    return runs


def score_sets(r):
    """score name -> (val score, val pred, test score, test pred, test p(mel))."""
    out = {}
    for split in ("val", "test"):
        lg = r[f"{split}_logits"]; p = softmax(lg, 1); mc = r[f"{split}_mc"]
        out.setdefault("msp", []).extend([p.max(1), p.argmax(1)])
        out.setdefault("energy", []).extend([logsumexp(lg, 1), p.argmax(1)])
        out.setdefault("mcdrop", []).extend([mc.max(1), mc.argmax(1)])
        if split == "test":
            for k in ("msp", "energy"): out[k].append(p[:, 1])
            out["mcdrop"].append(mc[:, 1])
    return out


def ensemble_set(rs):
    pv = np.mean([softmax(r["val_logits"], 1) for r in rs], 0)
    pt = np.mean([softmax(r["test_logits"], 1) for r in rs], 0)
    return [pv.max(1), pv.argmax(1), pt.max(1), pt.argmax(1), pt[:, 1]]


def models(runs, a, b, arm):
    """List of (seed label, score name, (vs, vp, ts, tp, pmel)) for one configuration."""
    rs = [runs[(a, b, arm, s)] for s in SEEDS if (a, b, arm, s) in runs]
    out = []
    for s, r in zip(SEEDS, rs):
        for name, v in score_sets(r).items():
            out.append((s, name, v))
    if len(rs) == len(SEEDS):
        out.append(("ens", "ensemble", ensemble_set(rs)))
    return out, rs


# ---------------------------------------------------------------- main
def main():
    d = load_meta(); runs = load_runs()
    y = d.y.to_numpy(); les = d.lesion_id.to_numpy()
    te = np.flatnonzero((d.pool == "test").to_numpy())
    yt = y[te]
    _, les_code = np.unique(les[te], return_inverse=True)
    n_les = les_code.max() + 1
    rng = np.random.default_rng(0)
    boot_w = np.stack([np.bincount(rng.integers(0, n_les, n_les), minlength=n_les)[les_code] for _ in range(B)]).astype(float)
    ones = np.ones(len(te))

    table = []          # one row per (artifact, bias, arm, score): seed means
    boot = {}           # (a, b, arm, score) -> B x stats, averaged over seeds inside each resample
    per_run = []
    for a in ARTIFACTS:
        g = groups(d, a)[te]
        for b in BIASES:
            for arm in ARMS:
                ms, rs = models(runs, a, b, arm)
                if not ms:
                    continue
                by_score = defaultdict(list)
                for s, name, (vs, vp, ts, tp, pmel) in ms:
                    thr = float(np.quantile(vs, 1 - COVER))
                    correct = tp == yt
                    m = selective(ts, correct, g, thr, ones)
                    m.update(auroc=float(roc_auc_score(yt, pmel)), err_auroc=float(roc_auc_score(~correct, -ts)),
                             threshold=thr, seed=s)
                    by_score[name].append((m, ts, correct, thr))
                    per_run.append({"artifact": a, "bias": b, "arm": arm, "score": name, **m})
                for name, lst in by_score.items():
                    ms_ = [x[0] for x in lst]
                    row = {"artifact": a, "bias": b, "arm": arm, "score": name, "n_models": len(ms_)}
                    for key in ("auroc", "err_auroc", "coverage", "mean_full", "worst_full", "mean_kept", "worst_kept",
                                "mean_gain_pp", "worst_gain_pp", "gap_pp", "aurc", "worst_aurc"):
                        v = np.array([m[key] for m in ms_])
                        row[key] = float(v.mean()); row[key + "_sd"] = float(v.std(ddof=1)) if len(v) > 1 else None
                    row["acc_full"] = {k: float(np.mean([m["acc_full"][k] for m in ms_])) for k in range(4)}
                    row["acc_kept"] = {k: float(np.mean([m["acc_kept"][k] for m in ms_])) for k in range(4)}
                    row["kept_share"] = {k: float(np.mean([m["kept_share"][k] for m in ms_])) for k in range(4)}
                    row["group_aurc"] = {k: float(np.mean([m["group_aurc"][k] for m in ms_])) for k in range(4)}
                    row["worst_group_full"] = [m["worst_group_full"] for m in ms_]
                    table.append(row)
                    # lesion bootstrap of the seed-mean statistics
                    st = np.zeros((B, 3))
                    for i in range(B):
                        vals = [selective(ts, c, g, thr, boot_w[i]) for _, ts, c, thr in lst]
                        st[i] = [np.mean([v["gap_pp"] for v in vals]), np.mean([v["worst_gain_pp"] for v in vals]),
                                 np.mean([v["worst_aurc"] for v in vals])]
                    boot[(a, b, arm, name)] = st
                    print(a, b, arm, name, "gap", round(row["gap_pp"], 2), "worst AURC", round(row["worst_aurc"], 4), flush=True)

    # ---- verdicts at bias 0.9
    def ci(x):
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    verdict = {}
    for a in ARTIFACTS:
        rows = [r for r in table if r["artifact"] == a and r["bias"] == 0.9 and r["arm"] == "erm"]
        if not rows:
            verdict[a] = {"H1": {"verdict": "no runs", "scores_with_gap_ci_above_0": 0, "of": 0, "rows": []},
                          "H2": {"verdict": {}, "rows": []}}
            continue
        h1 = []
        for r in rows:
            st = boot[(a, 0.9, "erm", r["score"])]
            h1.append({"score": r["score"], "mean_gain_pp": r["mean_gain_pp"], "worst_gain_pp": r["worst_gain_pp"],
                       "gap_pp": r["gap_pp"], "gap_ci95": ci(st[:, 0]), "worst_gain_ci95": ci(st[:, 1]),
                       "gap_excludes_0": bool(ci(st[:, 0])[0] > 0)})
        n_sup = sum(x["gap_excludes_0"] for x in h1)
        refuted = all(x["worst_gain_pp"] >= 3 for x in h1)
        h1v = "refuted" if refuted else "supported" if n_sup > len(h1) / 2 else "not supported"
        h2 = []
        for arm in ("groupdro", "insert"):
            for r in rows:
                key_e, key_a = (a, 0.9, "erm", r["score"]), (a, 0.9, arm, r["score"])
                if key_a not in boot:
                    continue
                ra = next(x for x in table if x["artifact"] == a and x["bias"] == 0.9 and x["arm"] == arm and x["score"] == r["score"])
                rel = 100 * (ra["worst_aurc"] - r["worst_aurc"]) / r["worst_aurc"]
                rel_b = 100 * (boot[key_a][:, 2] - boot[key_e][:, 2]) / boot[key_e][:, 2]
                c = ci(rel_b)
                h2.append({"arm": arm, "score": r["score"], "worst_aurc_erm": r["worst_aurc"], "worst_aurc_arm": ra["worst_aurc"],
                           "mean_acc_erm": r["mean_full"], "mean_acc_arm": ra["mean_full"],
                           "rel_change_pct": rel, "rel_change_ci95": c,
                           "lowered": bool(c[1] < 0), "lowered_10pct": bool(c[1] < 0 and rel <= -10)})

        def h2_verdict(arm):
            xs = [x for x in h2 if x["arm"] == arm]
            if not xs:
                return "no runs"
            if sum(x["lowered_10pct"] for x in xs) > len(xs) / 2:
                return "supported (>=10% lower for most scores)"
            if sum(x["lowered"] for x in xs) > len(xs) / 2:
                return "partly (lower, but < 10% for most scores)"
            return "refuted (not lower for most scores)"
        verdict[a] = {"H1": {"verdict": h1v, "scores_with_gap_ci_above_0": n_sup, "of": len(h1),
                             "rule": "supported: gap CI above 0 for most scores; refuted: every score raises worst group >= 3 pp",
                             "rows": h1},
                      "H2": {"rows": h2, "rule": "supported: CI of relative change below 0 and point <= -10% for most scores; "
                                                  "refuted: not significantly lower for most scores",
                             "verdict": {arm: h2_verdict(arm) for arm in ("groupdro", "insert")}}}

    OUT.mkdir(exist_ok=True)
    summary = {"coverage_target": COVER, "bootstrap": f"{B} lesion resamples of the test pool",
               "groups": GROUP_NAMES, "n_test": int(len(te)), "n_test_lesions": int(n_les),
               "test_group_n": {a: {k: int((groups(d, a)[te] == k).sum()) for k in range(4)} for a in ARTIFACTS},
               "verdict": verdict, "table": table}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    (OUT / "per_run.json").write_text(json.dumps(per_run, indent=1))
    write_tables(summary)
    from .figures import make_figures
    make_figures(d, runs, summary)


def write_tables(s):
    L = ["# Results (seed means; ± SD over 3 seeds; ensemble = 1 model)\n"]
    for a in ARTIFACTS:
        n = s["test_group_n"][a]
        L.append(f"\n## {a}  (test groups: " + ", ".join(f"{GROUP_NAMES[k]} {n[k]}" for k in range(4)) + ")\n")
        L.append("| bias | arm | score | AUROC | acc by group (full) | worst | mean | coverage | mean gain pp | worst gain pp | gap pp | AURC | worst-group AURC |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in s["table"]:
            if r["artifact"] != a:
                continue
            sd = lambda k, f=".1f": f" ± {r[k + '_sd']:{f}}" if r.get(k + "_sd") is not None else ""
            accs = " / ".join(f"{100 * r['acc_full'][k]:.0f}" for k in range(4))
            L.append(f"| {r['bias']} | {r['arm']} | {r['score']} | {r['auroc']:.3f} | {accs} | {100 * r['worst_full']:.1f} | "
                     f"{100 * r['mean_full']:.1f} | {100 * r['coverage']:.0f}% | {r['mean_gain_pp']:.1f}{sd('mean_gain_pp')} | "
                     f"{r['worst_gain_pp']:.1f}{sd('worst_gain_pp')} | {r['gap_pp']:.1f}{sd('gap_pp')} | {r['aurc']:.3f} | "
                     f"{r['worst_aurc']:.3f}{sd('worst_aurc', '.3f')} |")
        v = s["verdict"][a]
        L.append(f"\n**H1 ({a}, ERM, bias 0.9): {v['H1']['verdict']}** — gap CI above 0 for {v['H1']['scores_with_gap_ci_above_0']} of {v['H1']['of']} scores.\n")
        for x in v["H1"]["rows"]:
            L.append(f"- {x['score']}: mean gain {x['mean_gain_pp']:.1f} pp, worst gain {x['worst_gain_pp']:.1f} pp "
                     f"[{x['worst_gain_ci95'][0]:.1f}, {x['worst_gain_ci95'][1]:.1f}], gap {x['gap_pp']:.1f} pp "
                     f"[{x['gap_ci95'][0]:.1f}, {x['gap_ci95'][1]:.1f}]")
        L.append(f"\n**H2 ({a}, bias 0.9):** " + ", ".join(f"{k} {w}" for k, w in v["H2"]["verdict"].items()) + "\n")
        for x in v["H2"]["rows"]:
            L.append(f"- {x['arm']} / {x['score']}: worst-group AURC {x['worst_aurc_erm']:.3f} → {x['worst_aurc_arm']:.3f} "
                     f"({x['rel_change_pct']:+.0f}%, CI [{x['rel_change_ci95'][0]:+.0f}, {x['rel_change_ci95'][1]:+.0f}])")
    (OUT / "tables.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()

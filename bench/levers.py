"""Which levers would move the weak numbers? Run on data already generated.

The 3,000 evaluation questions have been analysed and reported, so from here on
they are development data: anything tuned on them must be confirmed on questions
that have never been looked at.
"""
import copy
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from abstain import cli
from abstain.conformal.selective import calibrate
from abstain.scorers import Fused
from abstain.scorers.base import Scorer

cli.ARTIFACTS = Path("artifacts/ablation")  # cached entailment judgements; CPU only
ONLY = set(sys.argv[1:])


def want(name):
    return not ONLY or name in ONLY


def coverage(scores, losses, *, alpha, n_cal, splits=50, groups=None):
    """Mean held-out coverage and risk over random splits; optionally pooled per group."""
    n = len(scores)
    cov, risk, cert = [], [], 0
    pooled = {}
    for k in range(splits):
        order = np.random.default_rng(k).permutation(n)
        cal, test = order[:n_cal], order[n_cal:]
        result = calibrate(scores[cal], losses[cal], alpha=alpha, delta=0.05, method="fallback")
        admitted = scores[test] <= result.threshold
        cov.append(admitted.mean())
        cert += result.feasible
        if admitted.any():
            risk.append(losses[test][admitted].mean())
        if groups is not None:
            for g in set(groups):
                mask = groups[test] == g
                a, e, t = pooled.get(g, (0, 0, 0))
                pooled[g] = (a + int(admitted[mask].sum()), e + int(losses[test][mask & admitted].sum()), t + int(mask.sum()))
    out = {"cov": float(np.mean(cov)), "risk": float(np.mean(risk)) if risk else float("nan"), "cert": cert / splits}
    if groups is not None:
        out["groups"] = {g: (a / max(t, 1), e / max(a, 1), t // splits) for g, (a, e, t) in pooled.items()}
    return out


def report(tag, scores, losses, n_cal=None, groups=None):
    n_cal = n_cal or int(0.6 * len(scores))
    line = f"{tag:<46} AUROC {roc_auc_score(losses, scores):.3f}"
    for alpha in (0.02, 0.03, 0.05):
        r = coverage(scores, losses, alpha=alpha, n_cal=n_cal, groups=groups if alpha == 0.05 else None)
        line += f" | {alpha:.0%}: {r['cov']:.1%} @ {r['risk']:.1%} (cert {r['cert']:.0%})"
        if alpha == 0.05 and groups is not None:
            last = r
    print(line, flush=True)
    if groups is not None:
        g = last["groups"]
        print("      per type at 5%: " + ", ".join(f"{k} {g[k][1]:.1%} wrong ({g[k][0]:.0%} answered, n={g[k][2]})" for k in ("what", "who", "how", "why", "other") if k in g), flush=True)


def fresh_fused(records, extra=()):
    scorers = cli._build_scorers(records, nli_model=cli.DEFAULT_NLI, skip_semantic=False, device="cpu")
    fused = next(s for s in scorers if s.name == "fused")
    if extra:
        fused = Fused(list(fused.members) + list(extra))
    return fused


class IsType(Scorer):
    """1.0 when the question is of one type. Label-free, so usable at inference."""

    def __init__(self, kind):
        self.kind = kind
        self.name = f"type_{kind}"

    def score(self, record):
        return float((record.group or "other") == self.kind)


started = time.time()
ev = cli._load_records("artifacts/squad_open.jsonl")
tr = cli._load_records("artifacts/squad_open_train.jsonl")
y_ev = np.array([r.loss for r in ev])
groups = np.array([r.group or "other" for r in ev])
print(f"loaded {len(ev)} evaluation and {len(tr)} training records ({time.time() - started:.0f}s)", flush=True)

if want("size"):
    print("\n== E1: how much training data does the fused score want? (evaluated on all 3,000)")
    for n in (500, 1000, 2000):
        fused = fresh_fused(ev + tr).fit(tr[:n])
        report(f"trained on {n} training questions", np.asarray(fused.score_many(ev)), y_ev, groups=groups if n == 2000 else None)

if want("clean"):
    print("\n== E2: training on cleaner, larger data (3-fold over the evaluation questions)")
    folds = np.random.default_rng(0).permutation(len(ev)) % 3
    for tag, base in (("train 2,000 + 2,000 evaluation-style", tr), ("2,000 evaluation-style only", [])):
        oof = np.full(len(ev), np.nan)
        for f in range(3):
            held = [ev[i] for i in np.where(folds == f)[0]]
            rest = [ev[i] for i in np.where(folds != f)[0]]
            fused = fresh_fused(ev + tr).fit(list(base) + rest)
            oof[folds == f] = fused.score_many(held)
        report(tag, oof, y_ev, groups=groups)
        np.save(f"artifacts/ablation/oof_{'mixed' if base else 'clean'}.npy", oof)

if want("types"):
    print("\n== E4: question type as a feature (trained on the 2,000 training questions)")
    kinds = ["what", "who", "when", "which", "how_many", "where", "how", "why", "how_much"]
    fused = fresh_fused(ev + tr, extra=[IsType(k) for k in kinds]).fit(tr)
    w = fused.weights
    print("      type weights: " + ", ".join(f"{k} {w.get('type_' + k, 0):+.2f}" for k in kinds))
    report("fused + question type", np.asarray(fused.score_many(ev)), y_ev, groups=groups)

if want("cal"):
    print("\n== E3: how much does calibration data buy? (the shipped score)")
    fused = fresh_fused(ev + tr).fit(tr)
    s = np.asarray(fused.score_many(ev))
    for n_cal in (600, 1200, 1800, 2400):
        report(f"{n_cal} calibration questions", s, y_ev, n_cal=n_cal)

print(f"\ndone in {(time.time() - started) / 60:.1f} min")

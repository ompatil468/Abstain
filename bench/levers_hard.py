"""Levers for the two hard settings: science without a passage, and SQuAD with the passage removed."""
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from abstain import cli
from abstain.conformal.selective import calibrate

cli.ARTIFACTS = Path("artifacts/ablation")


def coverage(scores, losses, *, alpha, n_cal, splits=50):
    n = len(scores)
    cov, risk, cert = [], [], 0
    for k in range(splits):
        order = np.random.default_rng(k).permutation(n)
        cal, test = order[:n_cal], order[n_cal:]
        result = calibrate(scores[cal], losses[cal], alpha=alpha, delta=0.05, method="fallback")
        admitted = scores[test] <= result.threshold
        cov.append(admitted.mean())
        cert += result.feasible
        if admitted.any():
            risk.append(losses[test][admitted].mean())
    return float(np.mean(cov)), float(np.mean(risk)) if risk else float("nan"), cert / splits


def report(tag, scores, losses, alphas, n_cal=None):
    n_cal = n_cal or int(0.6 * len(scores))
    line = f"{tag:<44} AUROC {roc_auc_score(losses, scores):.3f}"
    for alpha in alphas:
        c, r, cert = coverage(scores, losses, alpha=alpha, n_cal=n_cal)
        line += f" | {alpha:.0%}: {c:.1%} @ {r:.1%} (cert {cert:.0%})"
    print(line, flush=True)


def fused_for(records):
    scorers = cli._build_scorers(records, nli_model=cli.DEFAULT_NLI, skip_semantic=False, device="cpu")
    return next(s for s in scorers if s.name == "fused")


started = time.time()
sciq = cli._load_records("artifacts/sciq.jsonl")
sciq_tr = cli._load_records("artifacts/sciq_train.jsonl")
closed = cli._load_records("artifacts/squad_closed.jsonl")
y = np.array([r.loss for r in sciq])
yc = np.array([r.loss for r in closed])
everyone = sciq + sciq_tr + closed

print("== science, no passage: training size (evaluated on the 1,000)")
for n in (500, 1000, 1500):
    f = fused_for(everyone).fit(sciq_tr[:n])
    s = np.asarray(f.score_many(sciq))
    report(f"trained on {n}", s, y, (0.10, 0.20, 0.30))
print("== science, no passage: calibration size (trained on 1,500)")
for n_cal in (300, 600, 800):
    report(f"{n_cal} calibration questions", s, y, (0.10, 0.20, 0.30), n_cal=n_cal)

print("== passage removed (87% wrong): does a scorer trained on closed-book science transfer?")
f = fused_for(everyone).fit(sciq_tr)
sc = np.asarray(f.score_many(closed))
report("fused trained on 1,500 science questions", sc, yc, (0.30, 0.40, 0.50))
f2 = fused_for(everyone).fit(sciq_tr + sciq)
sc2 = np.asarray(f2.score_many(closed))
report("fused trained on 2,500 science questions", sc2, yc, (0.30, 0.40, 0.50))
order = np.argsort(sc2)
for top in (10, 20, 40, 60):
    print(f"   its {top} most confident answers: {yc[order[:top]].mean():.0%} wrong")
print(f"done in {(time.time() - started) / 60:.1f} min")

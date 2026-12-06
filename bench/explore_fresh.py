"""Extra looks at the fresh test, added after its results were seen.

    python bench/explore_fresh.py

None of these is in artifacts/fresh/PROTOCOL.md, none changes a number the
protocol reports, and nothing is tuned on them. They answer questions the planned
results raised:

  cal1800            The fresh set has 4,217 calibration questions where version 2
                     had 1,800. Rerunning with 1,800 separates "more calibration
                     data" from "these questions happen to be kinder".
  explanation at 10% The why/how/other group could not be given its own 5%
                     certificate. What promise can it afford?
  article overlap    The new score is fitted on older questions about the same
                     articles the fresh questions come from. Does that flatter it?
  sample to sample   Version 2's score does far better on the fresh questions
                     than on its own 3,000. Is that within what one random draw
                     of 3,000 questions does to a strict promise?
  old against fresh  The same score on both sets: how often its most confident
                     answers are wrong in each, and what all 10,029 give pooled.
  science controls   The no-passage science result doubled. The same separation
                     as cal1800: version 2's score on the fresh questions with its
                     600 calibration questions and with 2,400, and the new score
                     with 600.

Every file this writes has "explore" in its name. Entailment judgements are read
from the cache the planned run left, so it needs no GPU; it runs at low priority
and can overlap a generation run.
"""

from __future__ import annotations

import contextlib
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
if os.name == "nt":
    import ctypes

    kernel32 = ctypes.windll.kernel32
    kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000)  # below normal

from abstain import cli  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_all import Tee  # noqa: E402

FRESH = Path("artifacts/fresh")
STORE = "artifacts/squad_open_fresh.jsonl"
OLD_TRAIN = ["artifacts/squad_open_train.jsonl"]
NEW_TRAIN = ["artifacts/squad_open_train.jsonl", "artifacts/squad_open.jsonl"]
COMMON = ["--device", "cpu", "--method", "fallback"]


def runs() -> list[tuple[str, Path, list[str]]]:
    n = sum(1 for _ in open(STORE, encoding="utf-8"))
    as_v2 = f"{1800 / n:.6f}"  # the share of this set that is 1,800 questions
    plan = []
    for tag, train in (("explore_v2scorer_cal1800", OLD_TRAIN), ("explore_cal1800", NEW_TRAIN)):
        plan.append((
            tag, FRESH / f"squad_open_fresh_{tag}_alpha0.05_fallback_report.json",
            ["analyze", "--store", STORE, "--train", *train, "--alpha", "0.05", "--cal-frac", as_v2,
             "--sweep-scorer", "fused", "--tag", tag, "--no-plots", *COMMON],
        ))
    for alpha in ("0.075", "0.10"):
        plan.append((
            f"explanation questions at {alpha}",
            FRESH / f"squad_open_fresh_groups_merged_alpha{float(alpha):g}.json",
            ["groups", "--store", STORE, "--train", *NEW_TRAIN, "--scorer", "fused", "--alpha", alpha,
             "--merge", "explanation=why,how,other", "--rest", "fact", *COMMON],
        ))
    # The same separation for science questions without a passage, where version 2 had
    # 1,500 training questions and 600 calibration questions: its score on the fresh
    # questions with 600 and with the full 2,400, and the new score with 600.
    science = "artifacts/sciq_fresh.jsonl"
    n = sum(1 for _ in open(science, encoding="utf-8"))
    for tag, train, fraction in (
        ("explore_v2scorer_cal600", ["artifacts/sciq_train.jsonl"], f"{600 / n:.6f}"),
        ("explore_v2scorer", ["artifacts/sciq_train.jsonl"], None),
        ("explore_cal600", ["artifacts/sciq_train.jsonl", "artifacts/sciq.jsonl"], f"{600 / n:.6f}"),
    ):
        size = ["--cal-frac", fraction] if fraction else []
        plan.append((
            f"science {tag}", FRESH / f"sciq_fresh_{tag}_alpha0.2_fallback_report.json",
            ["analyze", "--store", science, "--train", *train, "--alpha", "0.2", *size,
             "--sweep-scorer", "fused", "--tag", tag, "--no-plots", *COMMON],
        ))
    return plan


def article_overlap(output: Path, splits: int = 50) -> None:
    """Does the new score owe anything to having seen other questions about the same articles?

    The fresh questions and the old evaluation questions come from the same 48
    Wikipedia articles, and the new score is fitted on the old ones. A certificate
    is valid either way, since its calibration and test questions are equally
    affected, but a score that has learned an article would look sharper here than
    it will on a new one.

    The articles are split in half. A score is fitted on the training split plus
    the old questions from one half only, and the fresh questions are scored by
    it. Every fresh question is then scored twice: once by the score that saw
    other questions about its article, once by the score that did not. Same
    questions, same amount of training data, one thing changed.
    """
    import json

    import numpy as np
    from sklearn.metrics import roc_auc_score

    from abstain.conformal.selective import calibrate

    fresh = cli._load_records(STORE)
    old = cli._load_records(NEW_TRAIN[1])
    train = cli._load_records(OLD_TRAIN[0])
    losses = np.array([r.loss for r in fresh])
    title = np.array([r.meta["title"] for r in fresh], dtype=object)
    titles = sorted(set(title))
    order = np.random.default_rng(0).permutation(len(titles))
    halves = [{titles[i] for i in order[: len(titles) // 2]}, {titles[i] for i in order[len(titles) // 2:]}]

    scores = []
    for half in halves:
        fit_on = train + [r for r in old if r.meta["title"] in half]
        fused = next(
            s for s in cli._build_scorers(
                fresh, nli_model=cli.DEFAULT_NLI, skip_semantic=False, device="cpu", train_records=fit_on
            ) if s.name == "fused"
        )
        scores.append((len(fit_on), np.asarray(fused.score_many(fresh), dtype=float)))

    def answered(s, y, alpha):
        """Mean held-out share answered over random 60/40 splits of these questions."""
        out = []
        for k in range(splits):
            perm = np.random.default_rng(k).permutation(len(s))
            cal, test = perm[: int(0.6 * len(s))], perm[int(0.6 * len(s)):]
            result = calibrate(s[cal], y[cal], alpha=alpha, delta=0.05, method="fallback")
            out.append(float((s[test] <= result.threshold).mean()) if result.feasible else 0.0)
        return float(np.mean(out))

    rows = []
    for index, half in enumerate(halves):
        here = np.array([t in half for t in title])
        for label, which in (("saw other questions about the article", index), ("did not", 1 - index)):
            size, s = scores[which]
            rows.append({
                "fresh_questions_from": f"half {index + 1} of the articles", "n": int(here.sum()),
                "score": label, "fitted_on": size,
                "auroc": float(roc_auc_score(losses[here], s[here])),
                **{f"answered_at_{a:g}": answered(s[here], losses[here], a) for a in (0.02, 0.03, 0.05)},
            })
    print(f"  {'fresh questions':<26} {'n':>5}  {'the score':<40} {'AUROC':>6} {'2%':>7} {'3%':>7} {'5%':>7}")
    for row in rows:
        print(
            f"  {row['fresh_questions_from']:<26} {row['n']:>5}  {row['score']:<40} {row['auroc']:>6.3f} "
            f"{row['answered_at_0.02']:>7.1%} {row['answered_at_0.03']:>7.1%} {row['answered_at_0.05']:>7.1%}"
        )
    mean = lambda label, key: float(np.mean([r[key] for r in rows if r["score"] == label]))  # noqa: E731
    summary = {
        key: {"saw": mean("saw other questions about the article", key), "did_not": mean("did not", key)}
        for key in ("auroc", "answered_at_0.02", "answered_at_0.03", "answered_at_0.05")
    }
    print("  mean of the two halves: " + ", ".join(
        f"{key} {cells['saw']:.3f} saw / {cells['did_not']:.3f} did not" for key, cells in summary.items()
    ))
    output.write_text(json.dumps({"articles": len(titles), "rows": rows, "mean": summary}, indent=2), encoding="utf-8")
    print(f"\nwrote {output}")


def subsample_spread(output: Path, draws: int = 60, splits: int = 10) -> None:
    """How much does a strict promise's coverage move from one 3,000-question sample to the next?

    Version 2's score, with version 2's 1,800 calibration questions, answers 39.2%
    of its own 3,000 questions at a 3% promise and 65.6% of the fresh ones. Either
    the two sets differ in some systematic way or a figure like that is simply
    noisy at this size. This draws 3,000 fresh questions at random, many times, and
    measures each draw exactly as version 2 was measured.
    """
    import json

    import numpy as np

    from abstain.conformal.selective import calibrate

    fresh = cli._load_records(STORE)
    train = cli._load_records(OLD_TRAIN[0])
    fused = next(
        s for s in cli._build_scorers(
            fresh, nli_model=cli.DEFAULT_NLI, skip_semantic=False, device="cpu", train_records=train
        ) if s.name == "fused"
    )
    scores = np.asarray(fused.score_many(fresh), dtype=float)
    losses = np.array([r.loss for r in fresh])
    alphas = (0.02, 0.03, 0.05)
    per_draw = {a: [] for a in alphas}
    base = []
    for d in range(draws):
        rng = np.random.default_rng(1000 + d)
        subset = rng.choice(len(fresh), size=3000, replace=False)
        s, y = scores[subset], losses[subset]
        base.append(float(y.mean()))
        for a in alphas:
            covs = []
            for k in range(splits):
                perm = np.random.default_rng(k).permutation(3000)
                cal, test = perm[:1800], perm[1800:]
                result = calibrate(s[cal], y[cal], alpha=a, delta=0.05, method="fallback")
                covs.append(float((s[test] <= result.threshold).mean()) if result.feasible else 0.0)
            per_draw[a].append(float(np.mean(covs)))
    report = {"draws": draws, "splits_per_draw": splits, "questions_per_draw": 3000, "calibration": 1800,
              "base_error": {"min": min(base), "max": max(base)}, "answered": {}}
    print(f"  {draws} random draws of 3,000 fresh questions, each measured over {splits} splits of 1,800 / 1,200")
    print(f"  {'promise':>8} {'lowest':>8} {'10th pct':>9} {'median':>8} {'90th pct':>9} {'highest':>8}   version 2's own 3,000")
    v2 = {0.02: 0.088, 0.03: 0.392, 0.05: 0.785}  # artifacts/squad_open_alpha0.05_fallback_report.json
    for a in alphas:
        values = np.array(per_draw[a])
        cells = {"min": float(values.min()), "p10": float(np.percentile(values, 10)),
                 "median": float(np.median(values)), "p90": float(np.percentile(values, 90)),
                 "max": float(values.max()), "share_at_or_below_v2": float((values <= v2[a]).mean()),
                 "version_2_reported": v2[a], "all": [round(float(v), 4) for v in values]}
        report["answered"][f"{a:g}"] = cells
        print(
            f"  {a:>8.0%} {cells['min']:>8.1%} {cells['p10']:>9.1%} {cells['median']:>8.1%} "
            f"{cells['p90']:>9.1%} {cells['max']:>8.1%}   {v2[a]:.1%} "
            f"({cells['share_at_or_below_v2']:.0%} of draws at or below it)"
        )
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {output}")


def old_against_fresh(output: Path, splits: int = 50) -> None:
    """Version 2's score on its own 3,000 questions, on the fresh 7,029, and on both together.

    The score is fitted on the training split only, so it has seen none of them.
    Two things are measured: how often its most confident answers are wrong in
    each set, with a test of whether the two sets differ by more than chance; and
    what a strict promise yields when all 10,029 questions are pooled, which is the
    least selective estimate of what version 2's method does.
    """
    import json

    import numpy as np
    from scipy.stats import fisher_exact
    from sklearn.metrics import roc_auc_score

    from abstain.conformal.selective import calibrate

    train = cli._load_records(OLD_TRAIN[0])
    sets = {"version 2's 3,000": cli._load_records(NEW_TRAIN[1]), "fresh 7,029": cli._load_records(STORE)}
    everyone = [r for records in sets.values() for r in records]
    fused = next(
        s for s in cli._build_scorers(
            everyone, nli_model=cli.DEFAULT_NLI, skip_semantic=False, device="cpu", train_records=train
        ) if s.name == "fused"
    )
    scored = {
        name: (np.asarray(fused.score_many(records), dtype=float), np.array([r.loss for r in records]))
        for name, records in sets.items()
    }
    report = {"sets": {}, "most_confident": [], "pooled": {}}
    for name, (s, y) in scored.items():
        report["sets"][name] = {"n": len(y), "wrong": float(y.mean()), "auroc": float(roc_auc_score(y, s))}
        print(f"  {name}: {len(y)} questions, {y.mean():.2%} wrong, AUROC {roc_auc_score(y, s):.3f}")
    (old_s, old_y), (new_s, new_y) = scored.values()
    print(f"  {'most confident':>15} {'version 2 set':>22} {'fresh set':>22} {'p (Fisher, two-sided)':>22}")
    for share in (0.3, 0.5, 0.7):
        cells = []
        for s, y in ((old_s, old_y), (new_s, new_y)):
            k = int(share * len(y))
            cells.append((int(y[np.argsort(s, kind="stable")[:k]].sum()), k))
        (e1, k1), (e2, k2) = cells
        p = float(fisher_exact([[e1, k1 - e1], [e2, k2 - e2]])[1])
        report["most_confident"].append({"share": share, "old": [e1, k1], "fresh": [e2, k2], "p": p})
        print(f"  {share:>15.0%} {f'{e1} of {k1} = {e1 / k1:.2%}':>22} {f'{e2} of {k2} = {e2 / k2:.2%}':>22} {p:>22.3f}")

    s, y = np.concatenate([old_s, new_s]), np.concatenate([old_y, new_y])
    print(f"  pooled: {len(y)} questions, 60% calibration, {splits} splits")
    for alpha in (0.02, 0.03, 0.05):
        covs, risks, certified = [], [], 0
        for k in range(splits):
            perm = np.random.default_rng(k).permutation(len(y))
            cal, test = perm[: int(0.6 * len(y))], perm[int(0.6 * len(y)):]
            result = calibrate(s[cal], y[cal], alpha=alpha, delta=0.05, method="fallback")
            admitted = s[test] <= result.threshold if result.feasible else np.zeros(len(test), bool)
            certified += bool(result.feasible)
            covs.append(float(admitted.mean()))
            if admitted.any():
                risks.append(float(y[test][admitted].mean()))
        report["pooled"][f"{alpha:g}"] = {
            "answered": float(np.mean(covs)), "wrong": float(np.mean(risks)) if risks else None,
            "certified_rate": certified / splits,
        }
        print(f"    promise {alpha:.0%}: answers {np.mean(covs):.1%}, {np.mean(risks):.1%} wrong, "
              f"certificate in {certified}/{splits} splits")
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {output}")


def self_rating(output: Path) -> None:
    """What the model says when asked how likely its own answer is to be right."""
    import json

    import numpy as np

    report = {}
    for name, path in (("version 2's 3,000", NEW_TRAIN[1]), ("fresh 7,029", STORE)):
        records = cli._load_records(path)
        rating = np.array([r.meta["verbalized"] for r in records], dtype=float)
        wrong = np.array([r.loss for r in records]) == 1.0
        top = rating >= 100.0
        report[name] = {
            "n": len(records), "said_100": float(top.mean()), "said_100_when_wrong": float(top[wrong].mean()),
            "mean_when_right": float(rating[~wrong].mean()), "mean_when_wrong": float(rating[wrong].mean()),
        }
        cells = report[name]
        print(f"  {name}: 100 for {cells['said_100']:.1%} of answers and {cells['said_100_when_wrong']:.1%} of the "
              f"wrong ones; mean {cells['mean_when_right']:.1f} when right, {cells['mean_when_wrong']:.1f} when wrong")
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {output}")


def main() -> None:
    cli.ARTIFACTS = FRESH
    with (FRESH / "exploratory.log").open("a", encoding="utf-8") as log, \
            contextlib.redirect_stdout(Tee(sys.stdout, log)):
        print(f"\n================ extra looks, {time.strftime('%Y-%m-%d %H:%M')} ================", flush=True)
        for name, output, argv in runs():
            if output.exists():
                print(f"\n######## {name}: already done ({output.name})", flush=True)
                continue
            print(f"\n######## {name}: abstain {' '.join(argv)}", flush=True)
            started = time.time()
            cli.main(argv)
            print(f"  ({time.time() - started:.0f}s)", flush=True)
        for name, output, work in (
            ("article overlap", FRESH / "explore_article_overlap.json", article_overlap),
            ("sample to sample", FRESH / "explore_subsample_spread.json", subsample_spread),
            ("old questions against fresh ones", FRESH / "explore_old_against_fresh.json", old_against_fresh),
            ("self-rating", FRESH / "explore_self_rating.json", self_rating),
        ):
            if output.exists():
                print(f"\n######## {name}: already done ({output.name})", flush=True)
                continue
            print(f"\n######## {name}", flush=True)
            started = time.time()
            work(output)
            print(f"  ({time.time() - started:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

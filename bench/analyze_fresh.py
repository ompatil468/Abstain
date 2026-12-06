"""The fresh test: every step artifacts/fresh/PROTOCOL.md lists, once.

    python bench/analyze_fresh.py            # run what has not been run yet
    python bench/analyze_fresh.py --list     # show the steps and which are done

The questions in the `*_fresh` stores had never been through the model when the
protocol was written, and the scorers here are fitted on everything version 2
used, old evaluation questions included. So this is the one place a number can be
read as "on new questions"; nothing is tuned on what it prints.

Each step writes one file under artifacts/fresh/. A step whose file exists is
skipped, which makes the run resumable and stops a result being quietly redone;
`--redo NAME` is for a step that failed for a technical reason, and says so in
the log. Everything printed is also appended to artifacts/fresh/analysis.log.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from abstain import cli

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_all import Tee  # noqa: E402

ARTIFACTS = Path("artifacts")
FRESH = ARTIFACTS / "fresh"
SCORER = "fused"

# evaluation store -> the stores its scorers are fitted on (PROTOCOL.md, "Scorers")
TRAINING = {
    "squad_open_fresh": ["squad_open_train", "squad_open"],
    "sciq_fresh": ["sciq_train", "sciq"],
    "sciq_open_fresh": ["sciq_open_train", "sciq_open"],
}
PROMISES = {
    "squad_open_fresh": ["0.05", "0.03", "0.02", "0.075"],
    "sciq_open_fresh": ["0.05", "0.03"],
    "sciq_fresh": ["0.20", "0.30", "0.40"],
    "squad_closed_fresh": ["0.40", "0.30", "0.50"],
}
SWEEPS = {
    "sciq_fresh": "0.10,0.15,0.20,0.25,0.30,0.40,0.50",
    "squad_closed_fresh": "0.20,0.30,0.40,0.50,0.60",
}
CLOSED_CANDIDATES = {
    "squad_closed_train": ["squad_closed_train"],
    "squad_closed_train + sciq_train + sciq": ["squad_closed_train", "sciq_train", "sciq"],
}


def closed_choice() -> Path:
    return FRESH / "closed_training_choice.json"


def store(name: str) -> str:
    return str(ARTIFACTS / f"{name}.jsonl")


def stores(names) -> list[str]:
    return [store(n) for n in names]


def choose_closed_training(device: str | None, skip_semantic: bool = False) -> None:
    """Pick the passage-removed training set on development data, as the protocol fixes.

    Each candidate is fitted and scored on the old `squad_closed` questions, which
    it has not seen; the higher AUROC wins. The fresh set plays no part.
    """
    from sklearn.metrics import roc_auc_score

    held_out = cli._load_records(store("squad_closed"))
    losses = np.array([r.loss for r in held_out])
    results = {}
    for label, names in CLOSED_CANDIDATES.items():
        train = [r for name in names for r in cli._load_records(store(name))]
        scorers = cli._build_scorers(
            held_out, nli_model=cli.DEFAULT_NLI, skip_semantic=skip_semantic, device=device,
            train_records=train,
        )
        fused = next(s for s in scorers if s.name == SCORER)
        results[label] = {
            "stores": names, "train_size": len(train),
            "auroc_on_squad_closed": float(roc_auc_score(losses, fused.score_many(held_out))),
        }
        print(f"  {label}: {len(train)} training questions, AUROC {results[label]['auroc_on_squad_closed']:.3f}")
    chosen = max(results, key=lambda label: results[label]["auroc_on_squad_closed"])
    print(f"  chosen: {chosen}; refitted with the old squad_closed questions added")
    closed_choice().write_text(
        json.dumps(
            {
                "rule": "higher AUROC on the old squad_closed (development questions)",
                "candidates": results, "chosen": chosen,
                "train_stores": results[chosen]["stores"] + ["squad_closed"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def closed_training() -> list[str]:
    return json.loads(closed_choice().read_text(encoding="utf-8"))["train_stores"]


def steps(method: str, device: str | None, skip_semantic: bool = False) -> list[tuple[str, Path, object]]:
    """(name, the file the step writes, a function giving `abstain` arguments or a callable).

    The third item is only called when the step is about to run, because the
    passage-removed steps read a choice an earlier step writes.
    """
    common = ["--method", method] + (["--device", device] if device else [])
    common += ["--no-semantic"] if skip_semantic else []
    plan: list[tuple[str, Path, object]] = []

    def analyze(name, alpha, train, *, tag=None, extra=()):
        label = f"{name} at {alpha}" + (f" ({tag})" if tag else "")
        report = FRESH / f"{name}{'_' + tag if tag else ''}_alpha{float(alpha):g}_{method}_report.json"
        sweep = ["--sweep", SWEEPS[name]] if name in SWEEPS else []
        plan.append((
            label, report,
            lambda: ["analyze", "--store", store(name), "--train", *stores(train()), "--alpha", alpha,
                     "--sweep-scorer", SCORER, *sweep, *(["--tag", tag] if tag else []), *extra, *common],
        ))

    passage = "squad_open_fresh"

    def fitted():
        return TRAINING[passage]

    # the headline setting first
    for alpha in PROMISES[passage]:
        analyze(passage, alpha, fitted)
    # the shipped version-2 certificate, unchanged, on questions it has never seen
    plan.append((
        "version 2 certificate on fresh questions",
        FRESH / "check_squad_open_on_squad_open_fresh.json",
        lambda: ["check", "--calibration", str(ARTIFACTS / "squad_open.calib.json"),
                 "--store", store(passage), *common],
    ))
    # version 2's scorer (fitted on the 2,000 training questions only): separates
    # the gain from new training data from the gain from more calibration data
    analyze(passage, "0.05", lambda: ["squad_open_train"], tag="v2scorer", extra=["--no-plots"])

    plan.append((
        "question types, one threshold each",
        FRESH / f"{passage}_groups_alpha0.05.json",
        lambda: ["groups", "--store", store(passage), "--train", *stores(fitted()),
                 "--scorer", SCORER, "--alpha", "0.05", *common],
    ))
    plan.append((
        "question types, explanation questions apart",
        FRESH / f"{passage}_groups_merged_alpha0.05.json",
        lambda: ["groups", "--store", store(passage), "--train", *stores(fitted()),
                 "--scorer", SCORER, "--alpha", "0.05",
                 "--merge", "explanation=why,how,other", "--rest", "fact", *common],
    ))

    for name in ("sciq_open_fresh", "sciq_fresh"):
        for alpha in PROMISES[name]:
            analyze(name, alpha, lambda name=name: TRAINING[name])

    plan.append((
        "passage removed: choose the training set", closed_choice(),
        lambda: (lambda: choose_closed_training(device, skip_semantic)),
    ))
    for alpha in PROMISES["squad_closed_fresh"]:
        analyze("squad_closed_fresh", alpha, closed_training)

    plan.append((
        "drift to science questions",
        FRESH / "drift_squad_open_fresh_to_sciq_fresh.json",
        lambda: ["drift", "--store", store(passage), "--train", *stores(fitted()),
                 "--deploy-store", store("sciq_fresh"), "--scorer", SCORER, "--alpha", "0.05", *common],
    ))
    for alpha, out in (("0.05", "squad_open_fresh.calib.json"), ("0.03", "squad_open_fresh_3pct.calib.json")):
        plan.append((
            f"certificate at {alpha}", FRESH / out,
            lambda alpha=alpha, out=out: [
                "certify", "--store", store(passage), "--train", *stores(fitted()), "--scorer", SCORER,
                "--alpha", alpha, "--out", str(FRESH / out), *common],
        ))
    return plan


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--method", default=cli.DEFAULT_METHOD)
    parser.add_argument("--device", default=None, help="where the entailment model runs")
    parser.add_argument("--only", nargs="*", help="run only steps whose name contains one of these")
    parser.add_argument("--redo", nargs="*", default=[], help="rerun these steps although their file exists")
    parser.add_argument("--list", action="store_true", help="show the steps and stop")
    parser.add_argument("--no-semantic", action="store_true",
                        help="leave the entailment model out: for a smoke run, not for results")
    args = parser.parse_args(argv)

    plan = steps(args.method, args.device, args.no_semantic)
    if args.list:
        for name, output, _ in plan:
            print(f"[{'x' if output.exists() else ' '}] {name:<50} {output.name}")
        return {}

    FRESH.mkdir(parents=True, exist_ok=True)
    # Entailment judgements for the old questions are already on disk; the fresh
    # run starts from a copy and adds its own, leaving version 2's files as they were.
    for cache in ARTIFACTS.glob("*.deberta-*.json"):
        if not (FRESH / cache.name).exists():
            shutil.copy2(cache, FRESH / cache.name)
    cli.ARTIFACTS = FRESH

    outcome = {}
    with (FRESH / "analysis.log").open("a", encoding="utf-8") as log, \
            contextlib.redirect_stdout(Tee(sys.stdout, log)):
        print(f"\n================ fresh test, {time.strftime('%Y-%m-%d %H:%M')} ================", flush=True)
        for name, output, build in plan:
            if args.only and not any(piece in name for piece in args.only):
                continue
            redo = any(piece in name for piece in args.redo)
            if output.exists() and not redo:
                print(f"\n######## {name}: already done ({output.name})", flush=True)
                outcome[name] = "already done"
                continue
            started = time.time()
            heading = f"\n######## {name}{' (REDONE)' if redo else ''}"
            try:
                work = build()
                if callable(work):
                    print(heading, flush=True)
                    work()
                else:
                    missing = [a for a in work if a.endswith(".jsonl") and not Path(a).exists()]
                    if missing:
                        print(f"{heading}: skipped, missing {missing}", flush=True)
                        outcome[name] = "skipped"
                        continue
                    print(f"{heading}: abstain {' '.join(work)}", flush=True)
                    cli.main(work)
                outcome[name] = "ok" if output.exists() else "ran, but wrote nothing"
            except (Exception, SystemExit) as exc:  # noqa: BLE001 - reported; the rest still run
                print(f"{heading}: FAILED: {type(exc).__name__}: {exc}", flush=True)
                outcome[name] = f"failed: {exc}"
            print(f"  ({time.time() - started:.0f}s)", flush=True)
        print("\n" + json.dumps(outcome, indent=2), flush=True)
    return outcome


if __name__ == "__main__":
    main()

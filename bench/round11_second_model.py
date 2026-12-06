"""Round 11: a second model, through `abstain setup`. Every step artifacts/round11/PROTOCOL.md lists, once.

    python bench/serve_openai.py models/Qwen2.5-3B-Instruct --quantize 4bit    # first, in the background
    python -u bench/round11_second_model.py generate                           # certificates, then unseen questions
    python -u bench/round11_second_model.py analyze                            # -> artifacts/round11/report.json
    python -u bench/round11_second_model.py analyze --only 1.5b                # the stored 1.5B answers alone
    python -u bench/round11_second_model.py smoke                              # against a --no-logprobs server
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "src")
import round10_proof as proof  # noqa: E402
from round11_check_samples import drawn  # noqa: E402

from abstain import cli  # noqa: E402
from abstain.data import load_examples  # noqa: E402
from abstain.records import RecordStore  # noqa: E402

OUT = Path("artifacts/round11")
THREE = OUT / "qwen3b"
VIEWS = OUT / "views"
URL = "http://127.0.0.1:8791/v1"
MODEL = "Qwen2.5-3B-Instruct"
PROMISES = (0.05, 0.10, 0.20)
SPLITS, MAX_REFUTED = 50, 5
CHECK_REPLIES = 3
# kind -> (fitting set, calibration set, unseen set, how many of each, where the unseen ones start)
KINDS = {
    "passage": ("squad_open_train", "squad_open", "squad_open_fresh", 500, 1500, 1500, 0),
    "memory": ("trivia_train", "trivia_fresh", "trivia_fresh", 500, 1500, 1000, 1500),
}
CACHES = ("clusters.deberta-v3-base-mnli-fever-anli.json", "grounding.deberta-v3-base-mnli-fever-anli.json")


def questions(kind: str):
    fit_set, cal_set, test_set, n_fit, n_cal, n_test, start = KINDS[kind]
    fit, cal = load_examples(fit_set, n_fit, seed=0), load_examples(cal_set, n_cal, seed=0)
    test = load_examples(test_set, start + n_test, seed=0)[start:]
    seen_ids = {e.qid for e in fit + cal}
    seen_text = {proof.normalized(e.question) for e in fit + cal}
    shared = [e.qid for e in test if e.qid in seen_ids or proof.normalized(e.question) in seen_text]
    if shared or len(test) != n_test:
        raise SystemExit(f"{kind}: {len(shared)} unseen questions were seen (first {shared[:1]}), {len(test)} of {n_test}")
    return fit, cal, test


def start_judgements() -> None:
    """One store of judgements for every view, starting from round 10's."""
    THREE.mkdir(parents=True, exist_ok=True)
    for name in CACHES:
        if not (THREE / name).exists() and (proof.OUT / name).exists():
            shutil.copyfile(proof.OUT / name, THREE / name)


def generate() -> None:
    from abstain.generators.remote import OpenAIBackend
    from abstain.pipeline import build_records

    with urllib.request.urlopen(f"{URL}/models", timeout=20) as response:
        print("server has", json.loads(response.read().decode("utf-8")), flush=True)
    start_judgements()
    for kind in KINDS:
        questions(kind)  # refuses before anything is spent
    for kind in KINDS:
        cli.main(["setup", "--provider", "openai", "--base-url", URL, "--model", MODEL, "--kind", kind,
                  "--questions", "2000", "--folder", str(THREE), "--concurrency", "4", "--timeout", "900", "--device", "cpu"])
    # Only now: every certificate this path will issue already exists.
    for kind in KINDS:
        backend = OpenAIBackend(MODEL, base_url=URL, logprobs=True, timeout=900, concurrency=4)
        _, _, test = questions(kind)
        stats = build_records(test, backend, THREE / f"{kind}.test.jsonl", k=10, with_verbalized=False,
                              with_hidden_state=False, seed=0)
        if stats.failed:
            stats = build_records(test, backend, THREE / f"{kind}.test.jsonl", k=10, with_verbalized=False,
                                  with_hidden_state=False, seed=0)
        print(f"{kind}: unseen questions done, {stats.failed} failed", flush=True)


def cut_down(record, *, text_only: bool, rng):
    """A stored record as a model that shows less would have given it."""
    record.greedy.hidden_state = None
    for key in ("check_hidden", "hidden_layers", "check_layer"):
        record.meta.pop(key, None)
    if text_only:
        record.greedy.token_logprobs = None
        for sample in record.samples:
            sample.token_logprobs = None
            sample.hidden_state = None
        record.meta["check"] = {kind: drawn(pair, CHECK_REPLIES, rng) for kind, pair in record.meta["check"].items()}
    return record


def source_records(model: str, kind: str, part: str, wanted: list) -> list:
    """The records of these questions, in this order, or a refusal if any is missing."""
    if model == "3b":
        path = THREE / f"{kind}.{part}.jsonl"
    else:
        fit_set, cal_set, test_set, *_ = KINDS[kind]
        path = Path("artifacts") / ({"fit": fit_set, "calibrate": cal_set, "test": test_set}[part] + ".jsonl")
    by_id = {r.qid: r for r in RecordStore(path).load()}
    missing = [e.qid for e in wanted if e.qid not in by_id]
    if missing:
        raise SystemExit(f"{path} lacks {len(missing)} of the questions (first {missing[0]})")
    return [by_id[e.qid] for e in wanted]


def prepare(view: str, kind: str, parts: dict) -> Path:
    """The stores of a view, written once."""
    model, access = view.split("_")
    folder = VIEWS / view
    if view == "3b_probabilities":
        return THREE
    rng = np.random.default_rng(11)
    for part, wanted in parts.items():
        path = folder / f"{kind}.{part}.jsonl"
        if path.exists() and sum(1 for _ in path.open("rb")) == len(wanted):
            continue
        path.unlink(missing_ok=True)
        with RecordStore(path) as store:
            for record in source_records(model, kind, part, wanted):
                store.append(cut_down(record, text_only=access == "text", rng=rng))
    return folder


def measure(view: str, kind: str) -> dict:
    fit, cal, test = questions(kind)
    folder = prepare(view, kind, {"fit": fit, "calibrate": cal, "test": test})
    cli.ARTIFACTS = THREE  # one store of judgements for every view
    stores = {part: folder / f"{kind}.{part}.jsonl" for part in ("fit", "calibrate", "test")}

    checks = {}
    for alpha in PROMISES:
        certificate = folder / f"{kind}-{alpha * 100:g}.calib.json"
        request = argparse.Namespace(store=str(stores["calibrate"]), train=[str(stores["fit"])], scorer="fused", alpha=alpha,
                                     delta=0.05, out=str(certificate), method=cli.DEFAULT_METHOD, model=view,
                                     nli_model=cli.DEFAULT_NLI, no_semantic=False, device="cpu")
        if folder != THREE and not certificate.exists():
            try:
                cli.cmd_certify(request)
            except SystemExit as exc:
                if "not certifiable" not in str(exc):
                    raise
        if not certificate.exists():
            checks[f"{alpha:.2f}"] = {"issued": False}
            continue
        target = folder / f"check_{kind}-{alpha * 100:g}.json"
        cli.cmd_check(argparse.Namespace(calibration=str(certificate), store=str(stores["test"]), out=str(target),
                                         nli_model=cli.DEFAULT_NLI, no_semantic=False, device="cpu"))
        checks[f"{alpha:.2f}"] = {"issued": True, **json.loads(target.read_text(encoding="utf-8"))}

    training = cli._load_records(str(stores["fit"]))
    calibrating, unseen = cli._load_records(str(stores["calibrate"])), cli._load_records(str(stores["test"]))
    pool = calibrating + unseen
    scorers = cli._build_scorers(pool, nli_model=cli.DEFAULT_NLI, skip_semantic=False, device="cpu", train_records=training)
    fused = cli._pick_scorer(scorers, "fused")
    y = np.array([r.loss for r in unseen])
    report = {"view": view, "kind": kind, "wrong_if_all": float(y.mean()),
              "auroc": float(roc_auc_score(y, np.asarray(fused.score_many(unseen), dtype=float))),
              "weights": fused.inner.weights, "checks": checks,
              "partitions": {k: v["fused"] for k, v in proof.promises(pool, [fused], SPLITS).items()}}
    report["broken"] = sorted(
        {a for a, c in checks.items() if c.get("verdict") == "REFUTED"}
        | {a for a, row in report["partitions"].items() if row["refuted"] * SPLITS > MAX_REFUTED}
    )
    (OUT / f"report_{view}_{kind}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{view} {kind}: wrong if all {y.mean():.1%}, ROC {report['auroc']:.3f}, broken {report['broken']}", flush=True)
    return report


def analyze(only: str | None) -> None:
    start_judgements()
    views = [v for v in ("1.5b_probabilities", "1.5b_text", "3b_probabilities", "3b_text") if not only or v.startswith(only)]
    reports = {}
    for view in views:
        for kind in KINDS:
            target = OUT / f"report_{view}_{kind}.json"
            reports[f"{view}/{kind}"] = json.loads(target.read_text(encoding="utf-8")) if target.exists() else measure(view, kind)
    names = {"passage": "Passage given", "memory": "From memory"}
    sets = []
    for view, label in (("3b_probabilities", "probabilities"), ("3b_text", "text only")):
        for kind in KINDS:
            report = reports.get(f"{view}/{kind}")
            if not report:
                continue
            cells = []
            for key in ("0.05", "0.10", "0.20"):
                row = report["partitions"][key]
                wrong = row["wrong_when_answered"]
                cells.append({"promise": round(float(key) * 100), "answered": round(row["answered"] * 100, 1),
                              "wrong": None if wrong != wrong else round(wrong * 100, 1), "refuted": round(row["refuted"] * SPLITS)})
            sets.append({"name": f"{names[kind]}, {label}", "questions": len(questions(kind)[1]) + len(questions(kind)[2]), "cells": cells})
    shelves = [{"at": "u-g", "title": "The second model: Qwen2.5-3B", "sets": sets,
                "note": "Share of questions answered, by the promise made, through the public connector. Refuted counts "
                        "the 50 partitions in which the promise was shown false."}] if sets else []
    (OUT / "report.json").write_text(json.dumps({"reports": reports, "shelves": shelves}, indent=2), encoding="utf-8")


def smoke() -> None:
    from abstain.generators.remote import OpenAIBackend
    from abstain.pipeline import build_records

    backend = OpenAIBackend(MODEL, base_url=URL, timeout=900, concurrency=1)
    backend.describe()
    if backend.returns_logprobs:
        raise SystemExit("this server reports probabilities; start it with --no-logprobs")
    wanted = load_examples("squad_open_train", 30, seed=0)
    store = OUT / "smoke_text_only.jsonl"
    stats = build_records(wanted, backend, store, k=10, with_verbalized=False, with_hidden_state=False, seed=0)
    records = RecordStore(store).load()
    checks = [r.meta["check"]["plain"] for r in records]
    print(f"text-only path: {stats.generated} generated, {stats.failed} failed; {backend.usage['calls']} calls; "
          f"no probabilities: {all(r.greedy.token_logprobs is None for r in records)}; "
          f"first checks {checks[:3]}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["generate", "analyze", "smoke"])
    parser.add_argument("--only", default=None, help="analyze only the views starting with this")
    args = parser.parse_args()
    if args.step == "generate":
        generate()
    elif args.step == "analyze":
        analyze(args.only)
    else:
        smoke()


if __name__ == "__main__":
    main()

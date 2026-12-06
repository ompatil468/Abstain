"""Round 8, part C: does the lookup know when it missed? PROTOCOL.md part C, once.

On each looked-up training store: the registered fused score and the same with the two
meaning signals, five-fold out of fold with round 7's folds. The fused score without them
must reproduce round 7's out-of-fold scores. CPU only; cached judgements only.

    python bench/round8_witness.py   # -> artifacts/round8/witness.json
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "src")
import round7_cascade as b  # noqa: E402  (round 7's loading, members and checks, unchanged)
from abstain import cli, entailment  # noqa: E402
from abstain.eval.risk_coverage import coverage_at_risk  # noqa: E402
from abstain.library import Library, ListSource  # noqa: E402
from abstain.retrieval import sciq_paragraphs, squad_paragraphs, trivia_paragraphs  # noqa: E402
from abstain.scorers import LookupMeaning, LookupMeaningRival  # noqa: E402
from abstain.scorers.fused import Fused  # noqa: E402
from abstain.scorers.signals import passage_of  # noqa: E402
from abstain.search import MeaningReader, passage_text  # noqa: E402

OUT = Path("artifacts/round8")
CANDIDATES = 50
STORES = {  # training store -> (its library, the evaluation set whose round-7 folds it was)
    "squad_lookup_train": (squad_paragraphs, "squad", "squad_lookup_fresh"),
    "sciq_lookup_train": (sciq_paragraphs, "sciq", "sciq_lookup_fresh"),
    "trivia_lookup_train": (trivia_paragraphs, "trivia", "trivia_lookup_fresh"),
}
MIN_GAIN, MAX_DROP, MIN_KINDS = 0.005, 0.002, 2


def witness(records, paragraphs, lib, reader):
    """Write the two cosines into each record's lookup, from the passage it was handed."""
    for record in records:
        ids, _ = lib.top(record.question, CANDIDATES)
        if not len(ids):
            continue  # shares no word with the library: nothing to read, the signals stay missing
        handed = passage_of(record)
        if not handed.startswith(paragraphs.paragraphs[int(ids[0])].strip()):
            raise SystemExit(f"{record.qid}: the best passage is not the one its answer was read from")
        texts = [passage_text(paragraphs.titles[i], paragraphs.paragraphs[i]) for i in ids]
        cos = reader.cosines(record.question, texts)
        lookup = dict(record.meta["lookup"])
        lookup["meaning"] = float(cos[0])
        lookup["meaning_rival"] = float(cos[1:].max() - cos[0]) if len(cos) > 1 else 0.0
        record.meta = {**record.meta, "lookup": lookup}


def out_of_fold(training):
    y = np.array([r.loss for r in training])
    base, wit = np.full(len(y), np.nan), np.full(len(y), np.nan)
    used = []
    for fold, (fit_idx, held_idx) in enumerate(
            StratifiedKFold(b.FOLDS, shuffle=True, random_state=0).split(np.zeros(len(y)), y)):
        full, _ = b.fresh_pair(training, training)
        members = [copy.copy(m) if m.needs_fit else m for m in full.members]
        witnessed = Fused(members + [LookupMeaning(), LookupMeaningRival()], name="fused_witness")
        part, held = [training[i] for i in fit_idx], [training[i] for i in held_idx]
        full.fit(part)
        witnessed.fit(part)
        base[held_idx] = full.score_many(held)
        wit[held_idx] = witnessed.score_many(held)
        used.append(sorted(set(witnessed.weights) & {"lookup_meaning", "lookup_meaning_rival"}))
        print(f"  fold {fold + 1}/{b.FOLDS} done", flush=True)
    return base, wit, y, used


def main() -> None:
    entailment.NLIEntailment = b.NoNewJudgements
    cli.ARTIFACTS = b.ROUND7
    reader = MeaningReader()
    report = {}
    for store, (make, index, evaluation) in STORES.items():
        paragraphs = make()
        lib = Library(OUT / f"{index}_index", ListSource(paragraphs.paragraphs, paragraphs.titles))
        training = b.load([store])
        witness(training, paragraphs, lib, reader)
        base, wit, y, used = out_of_fold(training)
        saved = np.load(b.ROUND7 / f"oof_{evaluation}.npz")
        if not np.allclose(base, saved["full"], atol=1e-9) or not np.array_equal(y, saved["y"]):
            raise SystemExit(f"{store}: the fused score does not reproduce round 7's out-of-fold scores")
        row = {"questions": len(y), "wrong": float(y.mean()), "signals_used_by_fold": used,
               "auroc": {"fused": float(roc_auc_score(y, base)), "with_meaning": float(roc_auc_score(y, wit))},
               "hindsight": {f"{a:.2f}": {"fused": float(coverage_at_risk(base, y, a)),
                                          "with_meaning": float(coverage_at_risk(wit, y, a))} for a in (0.05, 0.10)}}
        row["auroc_gain"] = row["auroc"]["with_meaning"] - row["auroc"]["fused"]
        report[store] = row
        print(store, json.dumps(row, indent=1), flush=True)
    gains = [report[s]["auroc_gain"] for s in STORES]
    joins = sum(g >= MIN_GAIN - 1e-12 for g in gains) >= MIN_KINDS and min(gains) >= -MAX_DROP - 1e-12
    report["verdict"] = {"gains": gains, "joins_the_fused_score": bool(joins)}
    print(f"\nthe meaning signals {'join' if joins else 'do not join'} the fused score: gains {gains}")
    (OUT / "witness.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Round 9 (week 3): a stronger model that still fits. The registered pilot. artifacts/round9/PROTOCOL.md.

The same 300 training questions, the first 100 of `squad_open_train`, `sciq_open_train` and
`trivia_enwiki_train`, each with the passage it was answered from, answered by the shipped model
(Qwen2.5-1.5B-Instruct, half precision) and by Qwen2.5-3B-Instruct with 4-bit weights. One model
per process, run one after the other, the GPU's only job, under the strict thermal guard. Every
record is made exactly as the stores are (answer, ten samples, the two self-checks, activations).

    python bench/round9_pilot.py run 1.5b   # -> artifacts/round9/pilot_1.5b_<store>.jsonl, pilot_1.5b.json
    python bench/round9_pilot.py run 3b
    python bench/round9_pilot.py compare    # -> artifacts/round9/pilot.json
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from abstain import cli  # noqa: E402
from abstain.data import Example  # noqa: E402

OUT = Path("artifacts/round9")
STORES = ("squad_open_train", "sciq_open_train", "trivia_enwiki_train")
PER_STORE = 100
MODELS = {"1.5b": ("models/Qwen2.5-1.5B-Instruct", None), "3b": ("models/Qwen2.5-3B-Instruct", "4bit")}
MIN_GAIN, MAX_SLOWDOWN, MAX_PEAK = 0.05, 2.5, 78.0


def examples(store: str) -> list[Example]:
    from abstain.scorers.signals import passage_of

    out = []
    for r in cli._load_records(f"artifacts/{store}.jsonl")[:PER_STORE]:
        meta = {"lookup": r.meta["lookup"]} if r.meta.get("lookup") else {}
        out.append(Example(qid=r.qid, question=r.question, gold=list(r.gold), context=passage_of(r),
                           dataset=f"pilot_{store}", group=r.group, meta=meta))
    return out


def run(key: str) -> None:
    import torch

    from abstain.generators import HFBackend
    from abstain.generators.hf import CLOSED_EXAMPLES
    from abstain.pipeline import build_records
    from abstain.thermal import ThermalGuard

    path, quantize = MODELS[key]
    report_path = OUT / f"pilot_{key}.json"
    if report_path.exists():
        raise SystemExit(f"{report_path} exists: the pilot runs once")
    guard = ThermalGuard(pause_at=75, resume_at=68, stop_at=86, max_pause_seconds=600, poll_seconds=5, strict=True)
    if not guard.available:
        raise SystemExit("the GPU temperature cannot be read, so the run cannot be guarded: not starting")
    began = time.time()
    backend = HFBackend(path, closed_examples=CLOSED_EXAMPLES, quantize=quantize)
    load_seconds = time.time() - began
    print(backend.memory_plan(), flush=True)
    torch.cuda.reset_peak_memory_stats()
    report = {"model": path, "quantize": quantize, "load_seconds": load_seconds,
              "weights_bytes": int(backend.model.get_memory_footprint()), "stores": {}}
    for store in STORES:
        paused = guard.paused_seconds
        stats = build_records(examples(store), backend, OUT / f"pilot_{key}_{store}.jsonl", k=10, guard=guard,
                              with_verbalized=False, window=4, resume=False)
        report["stores"][store] = {"generated": stats.generated, "failed": stats.failed, "seconds": stats.seconds,
                                   "paused_seconds": guard.paused_seconds - paused}
        print(store, stats.summary(), flush=True)
    report.update({"peak_temp": guard.peak_temp, "pauses": guard.pauses, "paused_seconds": guard.paused_seconds,
                   "peak_vram_bytes": int(torch.cuda.max_memory_allocated()), "oom_retries": backend.oom_retries})
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(guard.summary(), flush=True)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar test: b and c are the questions only one of the two got right."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def auroc(scores, wrong) -> float:
    from sklearn.metrics import roc_auc_score

    scores, wrong = np.asarray(scores, float), np.asarray(wrong, int)
    keep = ~np.isnan(scores)
    return float(roc_auc_score(wrong[keep], scores[keep])) if 0 < wrong[keep].sum() < keep.sum() else float("nan")


def compare() -> None:
    from abstain.scorers import NegMeanLogprob, SelfCheck

    records, timing = {}, {}
    for key in MODELS:
        timing[key] = json.loads((OUT / f"pilot_{key}.json").read_text(encoding="utf-8"))
        records[key] = {s: cli._load_records(str(OUT / f"pilot_{key}_{s}.jsonl")) for s in STORES}
    stored = {s: {r.qid: r for r in cli._load_records(f"artifacts/{s}.jsonl")[:PER_STORE]} for s in STORES}
    same_as_stored = np.mean([r.greedy.text == stored[s][r.qid].greedy.text for s in STORES for r in records["1.5b"][s]])
    result = {"questions": sum(len(records["1.5b"][s]) for s in STORES), "1.5b_reproduces_stored_answers": float(same_as_stored)}
    for key in MODELS:
        rows = [r for s in STORES for r in records[key][s]]
        t = timing[key]
        model_seconds = sum(v["seconds"] - v["paused_seconds"] for v in t["stores"].values())
        result[key] = {
            "wrong": float(np.mean([r.loss for r in rows])),
            "wrong_by_store": {s: float(np.mean([r.loss for r in records[key][s]])) for s in STORES},
            "seconds_per_question": model_seconds / len(rows),
            "peak_temp": t["peak_temp"], "peak_vram_gb": t["peak_vram_bytes"] / 2**30,
            "weights_gb": t["weights_bytes"] / 2**30, "oom_retries": t["oom_retries"],
            "auroc_plain_self_check": auroc(SelfCheck(informed=False).score_many(rows), [r.loss for r in rows]),
            "auroc_mean_logprob": auroc(NegMeanLogprob().score_many(rows), [r.loss for r in rows]),
        }
    small = {r.qid: r.loss for s in STORES for r in records["1.5b"][s]}
    big = {r.qid: r.loss for s in STORES for r in records["3b"][s]}
    shared = sorted(set(small) & set(big))
    only_big_right = sum(1 for q in shared if small[q] and not big[q])
    only_small_right = sum(1 for q in shared if big[q] and not small[q])
    gain = result["1.5b"]["wrong"] - result["3b"]["wrong"]
    slowdown = result["3b"]["seconds_per_question"] / result["1.5b"]["seconds_per_question"]
    p = mcnemar_exact(only_big_right, only_small_right)
    qualifies = (gain >= MIN_GAIN - 1e-12 and p < 0.05 and slowdown <= MAX_SLOWDOWN
                 and result["3b"]["peak_temp"] <= MAX_PEAK and result["3b"]["oom_retries"] == 0)
    result["verdict"] = {"error_gain": gain, "only_3b_right": only_big_right, "only_1.5b_right": only_small_right,
                         "mcnemar_p": p, "slowdown": slowdown, "qualifies": bool(qualifies)}
    (OUT / "pilot.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        run(sys.argv[2])
    elif sys.argv[1:2] == ["compare"]:
        compare()
    else:
        raise SystemExit(__doc__)

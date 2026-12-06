"""A tripwire for changed traffic: settings chosen on old data, then tried once on the fresh sets.

    python bench/tripwire.py choose   # version 2's retired data -> artifacts/round4/tripwire_choice.json
    python bench/tripwire.py run      # the fresh sets, once      -> artifacts/round4/tripwire_fresh.json

The rules are in artifacts/round4/PROTOCOL.md, part C, and were written before
either command had been run. Each command refuses to run again once its file
exists. Entailment judgements come from the caches the analyses left, so this
needs no GPU; it runs at low priority and can overlap a generation run.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

if __name__ == "__main__":  # as a script only: importing this must not change the process
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000)  # below normal

import numpy as np  # noqa: E402

from abstain import cli  # noqa: E402
from abstain.conformal.drift import Tripwire  # noqa: E402
from abstain.conformal.selective import calibrate  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_all import Tee  # noqa: E402

ROUND4 = Path("artifacts/round4")
CHOICE = ROUND4 / "tripwire_choice.json"
RESULT = ROUND4 / "tripwire_fresh.json"
CANDIDATES = [(block, p) for block in (50, 100, 200) for p in (1e-3, 1e-4)]
ALPHA, DELTA, SPLITS = 0.05, 0.05, 50


def scored(store: str, train: list[str], others: dict[str, str], artifacts: Path):
    """Fused scores and losses for the calibration set and for each set it will be followed by."""
    cli.ARTIFACTS = artifacts
    records = cli._load_records(store)
    train_records = [record for path in train for record in cli._load_records(path)]
    scorers = cli._build_scorers(
        records, nli_model=cli.DEFAULT_NLI, skip_semantic=False, device="cpu", train_records=train_records
    )
    scorer = cli._pick_scorer(scorers, "fused")

    def pair(rows):
        return np.asarray(scorer.score_many(rows), dtype=float), np.array([r.loss for r in rows], dtype=float)

    return pair(records), {name: pair(cli._load_records(path)) for name, path in others.items()}


def one_stream(base, other, *, n_cal: int, seed: int, block: int, p_alarm: float) -> dict | None:
    """One partition: certify on the calibration part, then run the held-out part and `other` past it."""
    scores, losses = base
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(scores))
    cal, test = order[:n_cal], order[n_cal:]
    certificate = calibrate(scores[cal], losses[cal], alpha=ALPHA, delta=DELTA, method="fallback")
    if not certificate.feasible:
        return None
    stream_scores, stream_losses = scores[test], losses[test]
    shift_at = len(test)
    if other is not None:
        after = rng.permutation(len(other[0]))
        stream_scores = np.concatenate([stream_scores, other[0][after]])
        stream_losses = np.concatenate([stream_losses, other[1][after]])

    tripped_at = Tripwire(scores[cal], block=block, p_alarm=p_alarm).watch(stream_scores)
    frozen = stream_scores <= certificate.threshold
    guarded = frozen.copy()
    if tripped_at is not None:
        guarded[tripped_at:] = False

    def counts(admitted, part):
        chosen = admitted[part]
        return int(chosen.sum()), int(stream_losses[part][chosen].sum())

    before, later = slice(0, shift_at), slice(shift_at, None)
    out = {"shift_at": shift_at, "tripped_at": tripped_at,
           "false_alarm": tripped_at is not None and tripped_at <= shift_at}
    for name, admitted in (("frozen", frozen), ("guarded", guarded)):
        answered_before, wrong_before = counts(admitted, before)
        answered_after, wrong_after = counts(admitted, later)
        answered = answered_before + answered_after
        out[name] = {
            "answered_before": answered_before, "wrong_before": wrong_before,
            "answered_after": answered_after, "wrong_after": wrong_after,
            "risk_overall": (wrong_before + wrong_after) / answered if answered else float("nan"),
            "risk_after": wrong_after / answered_after if answered_after else float("nan"),
        }
    return out


def summarize(runs: list[dict], *, shifted: bool) -> dict:
    """Fifty partitions of one stream, reduced to what the protocol says to report."""
    trips = [r["tripped_at"] is not None for r in runs]
    false_alarms = [r["false_alarm"] for r in runs]
    report = {"partitions": len(runs), "tripped": int(sum(trips)), "false_alarms": int(sum(false_alarms))}
    if shifted:
        caught = [r for r in runs if r["tripped_at"] is not None and not r["false_alarm"]]
        delays = [r["tripped_at"] - r["shift_at"] for r in caught]
        report["caught_after_the_change"] = len(caught)
        if delays:
            report["questions_after_the_change_until_it_tripped"] = {
                "median": float(np.median(delays)), "mean": float(np.mean(delays)), "max": int(max(delays))}
    for name in ("frozen", "guarded"):
        cells = {}
        for key in ("answered_before", "wrong_before", "answered_after", "wrong_after"):
            cells[key] = float(np.mean([r[name][key] for r in runs]))
        cells["wrong_after_worst"] = int(max(r[name]["wrong_after"] for r in runs))
        overall = [r[name]["risk_overall"] for r in runs]
        cells["risk_overall_mean"] = float(np.nanmean(overall))
        cells["risk_overall_worst"] = float(np.nanmax(overall))
        answered_after = sum(r[name]["answered_after"] for r in runs)
        cells["risk_after_pooled"] = (
            sum(r[name]["wrong_after"] for r in runs) / answered_after if answered_after else float("nan"))
        report[name] = cells
    return report


def partitions(base, other, *, n_cal, block, p_alarm) -> list[dict]:
    runs = [one_stream(base, other, n_cal=n_cal, seed=seed, block=block, p_alarm=p_alarm) for seed in range(SPLITS)]
    return [r for r in runs if r is not None]


def choose() -> None:
    """Pick the block size and alarm level on version 2's retired questions, by the rule fixed in advance."""
    base, others = scored(
        "artifacts/squad_open.jsonl", ["artifacts/squad_open_train.jsonl"],
        {"science": "artifacts/sciq.jsonl"}, Path("artifacts"),
    )
    n_cal = int(0.6 * len(base[0]))
    rows = []
    for block, p_alarm in CANDIDATES:
        quiet = summarize(partitions(base, None, n_cal=n_cal, block=block, p_alarm=p_alarm), shifted=False)
        moved = summarize(partitions(base, others["science"], n_cal=n_cal, block=block, p_alarm=p_alarm), shifted=True)
        row = {
            "block": block, "p_alarm": p_alarm,
            "false_alarm_partitions": quiet["false_alarms"],
            "admissible": quiet["false_alarms"] <= 1,
            "caught": moved["caught_after_the_change"],
            "wrong_let_through_after_the_change": moved["guarded"]["wrong_after"],
            "without_the_tripwire": moved["frozen"]["wrong_after"],
            "delay": moved.get("questions_after_the_change_until_it_tripped"),
        }
        rows.append(row)
        print(f"  block {block:>3}, alarm {p_alarm:g}: false alarms in {row['false_alarm_partitions']:>2} of {quiet['partitions']} "
              f"quiet streams | caught {row['caught']:>2} of {moved['partitions']} | wrong answers let through "
              f"{row['wrong_let_through_after_the_change']:.1f} (without it {row['without_the_tripwire']:.1f})", flush=True)
    admissible = [r for r in rows if r["admissible"]]
    if not admissible:
        raise SystemExit("no candidate is admissible; nothing is chosen and the fresh sets are not touched")
    best = min(admissible, key=lambda r: (round(r["wrong_let_through_after_the_change"], 6), -r["block"]))
    choice = {
        "rule": "no false alarm on the unshifted stream in at least 49 of 50 partitions; then fewest wrong answers "
                "let through after the shift; ties to the larger block",
        "data": "version 2's retired passage questions followed by its science questions, version 2's score",
        "candidates": rows, "block": best["block"], "p_alarm": best["p_alarm"],
    }
    CHOICE.write_text(json.dumps(choice, indent=2), encoding="utf-8")
    print(f"\nchosen: block {best['block']}, alarm level {best['p_alarm']:g} -> {CHOICE}")


def run() -> None:
    """The chosen tripwire on the fresh sets, once."""
    choice = json.loads(CHOICE.read_text(encoding="utf-8"))
    block, p_alarm = choice["block"], choice["p_alarm"]
    base, others = scored(
        "artifacts/squad_open_fresh.jsonl",
        ["artifacts/squad_open_train.jsonl", "artifacts/squad_open.jsonl"],
        {
            "then science, no passage": "artifacts/sciq_fresh.jsonl",
            "then passage removed": "artifacts/squad_closed_fresh.jsonl",
            "then science with a passage": "artifacts/sciq_open_fresh.jsonl",
        },
        Path("artifacts/fresh"),
    )
    n_cal = int(0.6 * len(base[0]))
    report = {"block": block, "p_alarm": p_alarm, "alpha": ALPHA, "n_calibration": n_cal,
              "n_stream_before": len(base[0]) - n_cal, "streams": {}}
    streams = {"passage only": None, **others}
    for name, other in streams.items():
        summary = summarize(partitions(base, other, n_cal=n_cal, block=block, p_alarm=p_alarm), shifted=other is not None)
        if other is not None:
            summary["n_after"] = len(other[0])
        report["streams"][name] = summary
        frozen, guarded = summary["frozen"], summary["guarded"]
        print(f"\n  {name}: tripped in {summary['tripped']} of {summary['partitions']} partitions, "
              f"{summary['false_alarms']} of them before any change")
        if other is not None:
            print(f"    after the change, frozen certificate : {frozen['answered_after']:.0f} answered, "
                  f"{frozen['wrong_after']:.1f} wrong ({frozen['risk_after_pooled']:.1%})")
            print(f"    after the change, with the tripwire  : {guarded['answered_after']:.0f} answered, "
                  f"{guarded['wrong_after']:.1f} wrong (worst partition {guarded['wrong_after_worst']})")
            print(f"    tripped {summary.get('questions_after_the_change_until_it_tripped')} questions after the change")
        print(f"    wrong among all answers over the whole stream: frozen {frozen['risk_overall_mean']:.1%}, "
              f"with the tripwire {guarded['risk_overall_mean']:.1%} (worst {guarded['risk_overall_worst']:.1%}); "
              f"promised at most {ALPHA:.0%}")
    RESULT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {RESULT}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["choose", "run"])
    args = parser.parse_args()
    ROUND4.mkdir(parents=True, exist_ok=True)
    output = CHOICE if args.step == "choose" else RESULT
    if output.exists():
        raise SystemExit(f"{output} exists: this step has run, and it runs once")
    if args.step == "run" and not CHOICE.exists():
        raise SystemExit("choose the settings first: python bench/tripwire.py choose")
    with (ROUND4 / "tripwire.log").open("a", encoding="utf-8") as log, \
            contextlib.redirect_stdout(Tee(sys.stdout, log)):
        print(f"\n================ tripwire: {args.step}, {time.strftime('%Y-%m-%d %H:%M')} ================", flush=True)
        (choose if args.step == "choose" else run)()


if __name__ == "__main__":
    main()

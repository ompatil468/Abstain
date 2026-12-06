"""Generate every dataset the analysis reads, in one process.

    python bench/generate_all.py                # the full plan
    python bench/generate_all.py --scale 0.02   # a fiftieth of it, as a smoke run

One process on purpose. A shell loop that launches a generator per dataset keeps
going when one of its children is killed, so "stopping the run" leaves a second
model loading behind it; on a 4 GB card the two then evict each other and both
crawl. Here there is one model load, one PID (written to artifacts/generation.pid)
and one thing to stop. The run is resumable: start it again and it continues.

Progress is also written to artifacts/generation.status.json after every window
of questions, for anything that wants to watch the run without parsing its log.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from abstain.data import load_examples
from abstain.generators import HFBackend
from abstain.generators.hf import CLOSED_EXAMPLES, GENERAL_EXAMPLES
from abstain.pipeline import build_records
from abstain.thermal import ThermalGuard, TooHot

# (dataset, questions, also ask for a self-rating). The two training sets come from
# the datasets' own training splits and exist only to fit the scorers that learn;
# nothing fitted ever sees a question it is later evaluated on. The self-rating is
# a baseline to be measured, so it is only collected where results are reported.
PLAN = [
    ("squad_open_train", 2000, False),
    ("squad_open", 3000, True),
    ("sciq_train", 1500, False),
    ("sciq", 1000, True),
    ("squad_closed", 400, True),
    ("sciq_open_train", 1000, False),
    ("sciq_open", 1000, False),
    # Drawn after the sets above had been analysed and reported, from questions that
    # had never been through the model: the place a later improvement is measured.
    ("squad_open_fresh", 7029, True),
    ("sciq_fresh", 4000, False),
    ("sciq_open_fresh", 883, False),
    ("squad_closed_train", 1500, False),
    ("squad_closed_fresh", 2000, False),
    # A later round: more of the two kinds of question the first fresh test was short of.
    ("sciq_open_fresh2", 4000, False),
    ("squad_explain_fresh", 3000, False),
    # General knowledge from memory: the from-memory setting had only met science questions.
    ("trivia_train", 1000, False),
    ("trivia_fresh", 2500, False),
    # Round 5: the explanation questions that follow round 4's, every one that is left (2,240),
    # for a grading rule fixed before any of their answers is graded.
    ("squad_explain_fresh2", 2240, False),
    # Round 5: the passage is looked up, not handed over (BM25 over every SQuAD paragraph).
    ("squad_lookup_train", 1000, False),
    ("squad_lookup_fresh", 2000, False),
    # The same for science, over SciQ's own paragraphs: the 3,002 science questions the
    # mixed set of round 4 answered from memory.
    ("sciq_lookup_train", 800, False),
    ("sciq_lookup_fresh", 3002, False),
    # Round 6: the quiz questions whose evidence is Wikipedia pages. From memory (the
    # "before"), then with a passage looked up among those 10,033 pages.
    ("trivia_wiki_fresh", 2500, False),
    ("trivia_lookup_train", 1000, False),
    ("trivia_lookup_fresh", 2500, False),
    # Round 8: the same training questions, the passage looked up in all of English Wikipedia.
    ("squad_enwiki_train", 1000, False),
    ("sciq_enwiki_train", 800, False),
    ("trivia_enwiki_train", 1000, False),
    # Round 10 (week 4), the proof: never-seen questions, the passage looked up in Wikipedia, and
    # never-seen SQuAD questions with their passage given.
    ("nq_enwiki_train", 1000, False),
    ("nq_enwiki_fresh", 3610, False),
    ("trivia_enwiki_fresh", 2500, False),
    ("squad_open_fresh3", 3000, False),
]

# The worked examples shown before a question that comes without a passage. Every
# set uses the science three it has always used, except the general-knowledge ones.
FROM_MEMORY_EXAMPLES = {
    "trivia_train": GENERAL_EXAMPLES, "trivia_fresh": GENERAL_EXAMPLES, "trivia_wiki_fresh": GENERAL_EXAMPLES,
}


def from_memory_examples(name: str) -> tuple:
    return FROM_MEMORY_EXAMPLES.get(name, CLOSED_EXAMPLES)


def keep_awake() -> None:
    """Ask Windows not to idle-sleep while this run is alive. A no-op elsewhere.

    The request belongs to this process and ends with it; no power setting changes.
    A sleeping laptop does not lose the run (it is resumable), it just stops it.
    """
    if os.name == "nt":
        import ctypes

        continuous, system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(continuous | system_required)


def write_status(path: Path, status: dict, *, attempts: int = 5, wait: float = 0.2) -> bool:
    """Replace the status file in one step, so readers never see a half-written one.

    The status is a courtesy to whoever is watching, and must never stop the run.
    On Windows the replace is refused while a reader has the file open; a run died
    of exactly that, one dataset from the end. So it is retried briefly and then
    skipped: the next progress report writes a newer status anyway.
    """
    scratch = path.with_suffix(".tmp")
    try:
        scratch.write_text(json.dumps(status), encoding="utf-8")
    except OSError:
        return False
    for attempt in range(attempts):
        try:
            os.replace(scratch, path)
            return True
        except OSError:
            if attempt < attempts - 1:
                time.sleep(wait)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="models/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out-dir", default="artifacts")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--only", nargs="*", help="generate just these datasets")
    parser.add_argument("--pause-at", type=float, default=81.0, help="GPU C to pause at")
    parser.add_argument("--resume-at", type=float, default=74.0, help="GPU C to resume at")
    parser.add_argument("--window", type=int, default=16, help="questions between temperature checks")
    parser.add_argument("--poll", type=float, default=5.0,
                        help="seconds between temperature readings while paused; the card cools in less than the default")
    parser.add_argument("--stop-at", type=float, default=86.0,
                        help="GPU C at which the run stops outright instead of pausing")
    parser.add_argument("--max-pause", type=float, default=600.0,
                        help="seconds a cooldown may take before the run stops")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "generation.pid").write_text(str(os.getpid()), encoding="utf-8")
    print(f"pid {os.getpid()}", flush=True)
    keep_awake()

    plan = [
        (name, max(1, int(n * args.scale)), rated)
        for name, n, rated in PLAN
        if not args.only or name in args.only
    ]
    status_path = out_dir / "generation.status.json"
    status = {
        "pid": os.getpid(),
        "started": time.time(),
        "state": "loading model",
        "pause_at": args.pause_at,
        "current": None,
        "datasets": [{"name": name, "total": n, "done": 0} for name, n, _ in plan],
    }

    def publish(**changes) -> None:
        status.update(changes, updated=time.time())
        write_status(status_path, status)

    publish()
    backend = HFBackend(args.model, closed_examples=CLOSED_EXAMPLES)
    print(backend.memory_plan(), flush=True)
    # Strict: this run is left alone for hours on a laptop that is charging. If the
    # card will not cool, gets past the stop limit or cannot be read, the run ends
    # where it is (it is resumable) instead of heating a machine whose cooling failed.
    guard = ThermalGuard(
        pause_at=args.pause_at, resume_at=args.resume_at, stop_at=args.stop_at,
        max_pause_seconds=args.max_pause, poll_seconds=args.poll, strict=True,
    )
    if not guard.available:
        raise SystemExit("the GPU temperature cannot be read, so the run cannot be guarded: not starting")
    print(
        f"thermal guard: pause at {guard.pause_at:.0f}C, resume at {guard.resume_at:.0f}C, "
        f"stop the run at {guard.stop_at:.0f}C or if a pause has not cooled it in "
        f"{guard.max_pause_seconds / 60:.0f} min",
        flush=True,
    )

    for index, (name, n, rated) in enumerate(plan):
        print(f"\n################ {name} (n={n}) ################", flush=True)
        examples = load_examples(name, n)
        entry = status["datasets"][index]
        entry["total"] = len(examples)

        def on_progress(*, done, total, rate, eta_min, failed, entry=entry):
            entry["done"] = done
            publish(state="running", rate=round(rate, 2), eta_min=round(eta_min, 1), failed=failed)

        publish(state="running", current=name)
        backend.closed_examples = from_memory_examples(name)
        try:
            build_records(
                examples, backend, out_dir / f"{name}.jsonl", k=args.k, guard=guard,
                with_verbalized=rated, on_progress=on_progress, window=args.window,
            )
        except TooHot as exc:
            # everything generated so far is in the store; say why and get off the GPU
            print(f"\nSTOPPED FOR HEAT: {exc}", flush=True)
            publish(state="stopped", reason=f"stopped for heat: {exc}")
            (out_dir / "generation.pid").unlink(missing_ok=True)
            raise SystemExit(3) from exc
        entry["done"] = entry["total"]
        publish()

    print("\nALL GENERATION COMPLETE", flush=True)
    publish(state="done", current=None, eta_min=0)
    (out_dir / "generation.pid").unlink(missing_ok=True)


if __name__ == "__main__":
    main()

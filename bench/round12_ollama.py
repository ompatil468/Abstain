"""Round 12: round 11's model and questions again, through a real Ollama. artifacts/round12/PROTOCOL.md.

    ollama serve                                     # first: Ollama 0.40.15, OLLAMA_NUM_PARALLEL=12, OLLAMA_CONTEXT_LENGTH=2048
    python -u bench/round12_ollama.py smoke          # 30 fitting questions; what Ollama honours
    python -u bench/round12_ollama.py generate       # `abstain setup --provider ollama`, then unseen questions
    python -u bench/round12_ollama.py supervise      # generate, started once more after a heat stop
    python -u bench/round12_ollama.py analyze        # -> artifacts/round12/report.json
    python -u bench/round12_ollama.py reload         # every certificate through `abstain.load`, 2 questions each

Round 11 drove Qwen2.5-3B through a server of our own. This drives the same model, as Ollama ships it,
through the door a person with Ollama would use: `--provider ollama`, Ollama's own address and defaults.
The measuring is round 11's, unchanged (`round11_second_model.measure`), on the same questions.

Ollama has no heat guard of its own, so every request waits here while the card is hot: pause at 75 C,
resume at 68 C. At 86 C, after a cooldown that has not worked in 10 minutes, or when the temperature
cannot be read, the run ends itself (exit code 3) and is resumable. Nothing about a request changes.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "src")
import round11_second_model as round11  # noqa: E402

from abstain import cli  # noqa: E402
from abstain.data import load_examples  # noqa: E402
from abstain.records import RecordStore  # noqa: E402

OUT = Path("artifacts/round12")
OLLAMA = OUT / "ollama"
VIEWS = OUT / "views"
SERVER = "http://127.0.0.1:11434"
MODEL = "qwen2.5:3b"
PRIMARY, TEXT = "ollama", "ollama_text"  # as Ollama gave them; the same with every probability removed
FROZEN = OUT / "certificates.sha256"  # `sha256sum` of every certificate and score, taken once they are all issued
HEAT_STOP = 3
CONCURRENCY = 4  # questions in flight at once; --concurrency sets it, to match OLLAMA_NUM_PARALLEL


class Gate:
    """Every request to the model passes here first, and waits while the card is too hot.

    One reading serves every request for a second, so four threads do not run nvidia-smi four times.
    A strict guard's refusal ends the process: the stores are written a line at a time and resume.
    """

    def __init__(self, log: Path):
        from abstain.thermal import ThermalGuard

        self.guard = ThermalGuard(pause_at=75, resume_at=68, stop_at=86, max_pause_seconds=600, poll_seconds=5,
                                  strict=True)
        if not self.guard.available:
            raise SystemExit("the card's temperature cannot be read; not starting without a heat guard")
        self.lock = threading.Lock()
        self.checked = 0.0
        self.log = log

    def wait(self) -> None:
        from abstain.thermal import TooHot

        with self.lock:
            if time.monotonic() - self.checked < 1.0:
                return
            pauses = self.guard.pauses
            try:
                self.guard.check()
            except TooHot as exc:
                self.note(f"HEAT STOP: {exc}")
                os._exit(HEAT_STOP)
            if self.guard.pauses != pauses:
                self.note(f"cooled after a pause; {self.guard.pauses} pauses, {self.guard.paused_seconds:.0f} s in all, "
                          f"peak {self.guard.peak_temp:.0f} C")
            self.checked = time.monotonic()

    def note(self, text: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
        print(line, flush=True)
        with self.log.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def guarded() -> Gate:
    """Put the gate in front of every request the connector sends."""
    from abstain.generators import remote

    OUT.mkdir(parents=True, exist_ok=True)
    gate = Gate(OUT / "heat.log")
    send = remote.OpenAIBackend._post

    def _post(self, body):
        gate.wait()
        return send(self, body)

    remote.OpenAIBackend._post = _post
    return gate


def served() -> dict:
    """What Ollama says it runs: its version and the model's digest, for the record."""
    with urllib.request.urlopen(f"{SERVER}/api/version", timeout=20) as response:
        version = json.loads(response.read().decode("utf-8"))["version"]
    with urllib.request.urlopen(f"{SERVER}/api/tags", timeout=20) as response:
        models = json.loads(response.read().decode("utf-8"))["models"]
    model = next((m for m in models if m["name"] == MODEL), None)
    if model is None:
        raise SystemExit(f"Ollama does not have {MODEL}: ollama pull {MODEL}")
    return {"ollama": version, "model": MODEL, "digest": model["digest"], "details": model.get("details", {})}


def frozen_changed() -> list[str]:
    """Certificates and scores whose SHA-256 no longer matches the fingerprints taken when they were issued."""
    import hashlib

    changed = []
    for line in FROZEN.read_text(encoding="utf-8").splitlines():
        digest, _, name = line.partition(" ")
        path = Path(name.lstrip("*"))
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            changed.append(path.name)
    return changed


def point_round11_here() -> None:
    """round11's measuring, on this round's folders."""
    round11.OUT, round11.THREE, round11.VIEWS = OUT, OLLAMA, VIEWS
    round11.prepare = prepare


def prepare(view: str, kind: str, parts: dict) -> Path:
    """The stores of a view: Ollama's as they came, or the same answers with every probability removed."""
    if view == PRIMARY:
        return OLLAMA
    if view != TEXT:
        raise ValueError(view)
    folder = VIEWS / view
    rng = np.random.default_rng(11)
    for part, wanted in parts.items():
        path = folder / f"{kind}.{part}.jsonl"
        if path.exists() and sum(1 for _ in path.open("rb")) == len(wanted):
            continue
        path.unlink(missing_ok=True)
        with RecordStore(path) as store:
            for record in round11.source_records("3b", kind, part, wanted):  # "3b" reads round11.THREE: Ollama's
                store.append(round11.cut_down(record, text_only=True, rng=rng))
    return folder


def start_judgements() -> None:
    """Entailment judgements start from round 11's: the same model often says the same thing."""
    OLLAMA.mkdir(parents=True, exist_ok=True)
    for name in round11.CACHES:
        source = Path("artifacts/round11/qwen3b") / name
        if not (OLLAMA / name).exists() and source.exists():
            shutil.copyfile(source, OLLAMA / name)


def connector():
    """The connector the passage certificates recorded: the one a person's `abstain.load` would build."""
    from abstain.generators.remote import from_spec

    spec = json.loads((OLLAMA / "passage-5.calib.json").read_text(encoding="utf-8"))["connector"]
    backend = from_spec(spec)
    backend.timeout, backend.concurrency = 900, CONCURRENCY
    return backend


def smoke() -> None:
    """30 fitting questions through the connector, and what Ollama did with what was asked."""
    from abstain.generators.remote import connect
    from abstain.pipeline import build_records

    guarded()
    print("server:", served(), flush=True)
    backend = connect("ollama", MODEL, timeout=900, concurrency=CONCURRENCY)
    backend.describe()
    print(f"probabilities come back: {backend.returns_logprobs}; refused so far: {sorted(backend._unsupported)}", flush=True)
    wanted = load_examples("squad_open_train", 30, seed=0)
    store = OUT / ("smoke.jsonl" if CONCURRENCY == 4 else f"smoke_c{CONCURRENCY}.jsonl")
    store.unlink(missing_ok=True)
    started = time.time()
    stats = build_records(wanted, backend, store, k=10, with_verbalized=False, with_hidden_state=False, seed=0)
    took = time.time() - started
    records = RecordStore(store).load()
    distinct = [len({s.text for s in r.samples}) for r in records]
    print(f"{stats.generated} answered, {stats.failed} failed, {took:.0f} s ({stats.generated / took:.2f} questions/s); "
          f"{backend.usage['calls']} calls; refused: {sorted(backend._unsupported)}; probabilities on every answer: "
          f"{all(r.greedy.token_logprobs for r in records)}; distinct samples per question: median "
          f"{sorted(distinct)[len(distinct) // 2]}, fewest {min(distinct)}; right: {sum(r.correct for r in records)} of "
          f"{len(records)}; first checks {[r.meta['check'] for r in records[:2]]}", flush=True)


def generate() -> None:
    from abstain.pipeline import build_records

    guarded()
    record = served()
    print("server:", record, flush=True)
    (OUT / "served.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    start_judgements()
    for kind in round11.KINDS:
        round11.questions(kind)  # refuses before anything is spent
    if FROZEN.exists():
        # A restart after the certificates were fingerprinted: they are checked, never written again.
        changed = frozen_changed()
        if changed:
            raise SystemExit(f"certificates differ from {FROZEN}: {', '.join(changed)}")
        print(f"certificates match {FROZEN}; setup is not run again", flush=True)
    else:
        for kind in round11.KINDS:
            cli.main(["setup", "--provider", "ollama", "--model", MODEL, "--kind", kind, "--questions", "2000",
                      "--folder", str(OLLAMA), "--concurrency", str(CONCURRENCY), "--timeout", "900", "--device", "cpu"])
    # Only now: every certificate this round will issue already exists.
    for kind in round11.KINDS:
        backend = connector()
        _, _, test = round11.questions(kind)
        store = OLLAMA / f"{kind}.test.jsonl"
        stats = build_records(test, backend, store, k=10, with_verbalized=False, with_hidden_state=False, seed=0)
        if stats.failed:
            stats = build_records(test, backend, store, k=10, with_verbalized=False, with_hidden_state=False, seed=0)
        print(f"{kind}: unseen questions done, {stats.failed} failed", flush=True)


def supervise() -> int:
    """generate, started again once after a heat stop, once the card has cooled to 60 C; never after anything else.

    Exit code 3 is the gate's heat stop. Anything else (the watchdog, the memory guard, an error) leaves the run
    stopped for a person to read the reason, as the overnight rule says.
    """
    from abstain.thermal import gpu_stats

    OUT.mkdir(parents=True, exist_ok=True)
    log = Gate.note.__get__(argparse.Namespace(log=OUT / "heat.log"))
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "generate", "--concurrency", str(CONCURRENCY)]
    for attempt in (1, 2):
        code = subprocess.call(command)
        log(f"generate ended with exit code {code} (attempt {attempt} of 2)")
        if code != HEAT_STOP or attempt == 2:
            return code
        cooling_since = time.monotonic()
        while time.monotonic() - cooling_since < 1800:
            stats = gpu_stats()
            if stats and stats["temperature_c"] <= 60:
                break
            time.sleep(10)
        else:
            log("the card did not cool to 60 C in 30 minutes; leaving the run stopped")
            return code
        log("cooled to 60 C; starting generate once more")
    return code


def analyze() -> None:
    changed = frozen_changed()
    if changed:
        raise SystemExit(f"certificates differ from {FROZEN}: {', '.join(changed)}")
    point_round11_here()
    start_judgements()
    reports = {}
    for view in (PRIMARY, TEXT):
        for kind in round11.KINDS:
            target = OUT / f"report_{view}_{kind}.json"
            reports[f"{view}/{kind}"] = (json.loads(target.read_text(encoding="utf-8")) if target.exists()
                                         else round11.measure(view, kind))
    (OUT / "report.json").write_text(json.dumps({"served": json.loads((OUT / "served.json").read_text(encoding="utf-8")),
                                                 "reports": reports}, indent=2), encoding="utf-8")


def reload() -> None:
    """Each certificate, loaded the way a person loads one, asks the real model round 11's two questions."""
    import abstain
    import round11_reload_check as check

    guarded()
    results = []
    for path in sorted(OLLAMA.glob("*.calib.json")):
        ai = abstain.load(path)
        for question, context in check.QUESTIONS[path.name.split("-")[0]]:
            answer = ai.ask(question, context=context)
            row = {"certificate": path.name, "question": question, "status": answer.status, "text": answer.text,
                   "score": float(answer.score), "threshold": float(answer.threshold)}
            results.append(row)
            print(row, flush=True)
    (OUT / "reload_check.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(results)} questions through {len(list(OLLAMA.glob('*.calib.json')))} reloaded certificates", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["smoke", "generate", "supervise", "analyze", "reload"])
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    global CONCURRENCY
    CONCURRENCY, step = args.concurrency, args.step
    if step == "supervise":
        sys.exit(supervise())
    {"smoke": smoke, "generate": generate, "analyze": analyze, "reload": reload}[step]()


if __name__ == "__main__":
    main()

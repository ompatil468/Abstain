"""`abstain setup`: attach abstain to a model, and get a certificate for that model.

    abstain setup                                      # asks which model
    abstain setup --provider ollama --model llama3.2
    abstain setup --provider claude --model claude-haiku-5-5 --questions 1000

The answer always comes from the model. What setup does is measure when that model can be trusted:
it asks labelled questions, fits the score on a quarter of them and certifies a threshold on the
rest, at each promise. A certificate says nothing about any other model, or about another version
of this one, which is why nobody can do this step for you.

Everything is kept in `~/.abstain/<provider>-<model>/`. A run that stops, for any reason, picks up
where it was without paying for a question twice. No API key is ever written there.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import re
from pathlib import Path

__all__ = ["KINDS", "PROMISES", "read_questions", "setup"]

# Questions to calibrate on, by the kind of question the model will be asked: the fitting questions
# and the calibration questions are separate splits, so separate documents as well as questions.
KINDS = {
    "passage": ("squad_open_train", "squad_open", "questions about a passage handed to the model"),
    "memory": ("trivia_train", "trivia_fresh", "general knowledge, answered from memory"),
}
PROMISES = (0.05, 0.10, 0.20)
FIT_SHARE = 0.25
TRIAL_QUESTIONS = 5
MIN_QUESTIONS = 200
# Questions the model never answered are not in the calibration, so past this they could matter.
MAX_FAILED_SHARE = 0.02
SAMPLES = 10
CHOICES = (
    ("claude", "Claude (needs ANTHROPIC_API_KEY)"),
    ("openai", "OpenAI, or any hosted server speaking its protocol (needs a key)"),
    ("ollama", "Ollama, on this machine"),
    ("lmstudio", "LM Studio, on this machine"),
    ("llamacpp", "llama.cpp server, on this machine"),
    ("hf", "A Hugging Face model, loaded here (the most signals)"),
)


def _ask(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except EOFError:
        raise SystemExit(
            "no one to ask: give --provider and --model, and --yes to accept the cost, to run unattended"
        ) from None


def _agreed(prompt: str, *, already: bool) -> bool:
    return already or _ask(f"{prompt} [y/N] ").lower() in ("y", "yes")


def _choose(args: argparse.Namespace) -> None:
    """Fill in whatever was not given on the command line by asking."""
    from abstain.generators.remote import SERVERS, OpenAIBackend

    if not args.provider:
        print("Which model should abstain attach to?")
        for number, (_, label) in enumerate(CHOICES, 1):
            print(f"  {number}. {label}")
        reply = _ask("> ")
        if not reply.isdigit() or not 1 <= int(reply) <= len(CHOICES):
            raise SystemExit(f"choose a number from 1 to {len(CHOICES)}")
        args.provider = CHOICES[int(reply) - 1][0]
    if not args.model:
        known = []
        if args.provider in SERVERS:
            server = OpenAIBackend("", base_url=args.base_url or SERVERS[args.provider], api_key_env=args.api_key_env)
            known = server.available_models()
        if known:
            print("This server has: " + ", ".join(known))
        args.model = _ask("Model name: ")
        if not args.model:
            raise SystemExit("a certificate belongs to one model: name it")
    if not args.questions_file and not args.kind:
        print("What will it be asked?")
        for number, (kind, (_, _, label)) in enumerate(KINDS.items(), 1):
            print(f"  {number}. {label}")
        reply = _ask("> ")
        names = list(KINDS)
        if not reply.isdigit() or not 1 <= int(reply) <= len(names):
            raise SystemExit(f"choose a number from 1 to {len(names)}")
        args.kind = names[int(reply) - 1]


def read_questions(path: str | Path, *, seed: int = 0) -> list:
    """Labelled questions from a file of JSON lines: `question`, `answers`, and optionally `context`.

    These are the best questions to calibrate on, when they exist: a promise holds for questions
    like the ones it was calibrated on, and these are the ones the model will actually be asked.
    """
    from abstain.data import Example, question_type

    path = Path(path)
    examples, seen = [], set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise SystemExit(f"{path}:{number} is not JSON: {exc}") from None
        answers = row.get("answers", row.get("answer"))
        answers = [answers] if isinstance(answers, str) else answers
        answers = [a.strip() for a in answers or [] if isinstance(a, str) and a.strip()]
        question = str(row.get("question") or "").strip()
        if not question or not answers:
            raise SystemExit(f'{path}:{number} needs a "question" and its "answers"')
        context = str(row.get("context") or "")
        qid = hashlib.sha1(f"{question}\0{context}".encode("utf-8")).hexdigest()[:16]
        if qid not in seen:
            seen.add(qid)
            examples.append(Example(qid=f"own:{qid}", question=question, gold=answers, context=context,
                                    dataset=path.stem, group=question_type(question)))
    random.Random(seed).shuffle(examples)
    return examples


def _questions(args: argparse.Namespace) -> tuple[str, list, list]:
    """A name for this set of questions, the ones to fit on and the ones to calibrate on."""
    if args.questions_file:
        examples = read_questions(args.questions_file, seed=args.seed)
        if len(examples) < MIN_QUESTIONS:
            raise SystemExit(f"{args.questions_file} has {len(examples)} different questions; "
                             f"a promise needs at least {MIN_QUESTIONS}, and 1,000 or more answers far more of them")
        fit = int(len(examples) * FIT_SHARE)
        return Path(args.questions_file).stem, examples[:fit], examples[fit:]
    if args.questions < MIN_QUESTIONS:
        raise SystemExit(f"a promise needs at least {MIN_QUESTIONS} questions")
    if importlib.util.find_spec("datasets") is None:
        raise SystemExit('reading the public question sets needs: pip install "abstain[connect]" '
                         "(or give your own with --questions-file)")
    from abstain.data import load_examples

    fit_set, calibrate_set, _ = KINDS[args.kind]
    fit = int(args.questions * FIT_SHARE)
    print(f"reading {args.questions} questions ({fit_set}, {calibrate_set})", flush=True)
    return args.kind, load_examples(fit_set, fit, seed=args.seed), load_examples(calibrate_set, args.questions - fit, seed=args.seed)


def _backend(args: argparse.Namespace):
    if args.provider == "hf":
        from abstain.generators.hf import CLOSED_EXAMPLES, HFBackend

        return HFBackend(args.model, device=args.device, closed_examples=CLOSED_EXAMPLES)
    from abstain.generators.remote import ClaudeBackend, connect

    options = {"check_replies": args.check_replies, "concurrency": args.concurrency}
    if args.provider == "claude":
        return ClaudeBackend(args.model, effort=args.effort, **options)
    return connect(args.provider, args.model, base_url=args.base_url, api_key_env=args.api_key_env,
                   timeout=args.timeout, **options)


def _signals(backend) -> str:
    if getattr(backend, "returns_hidden_states", True):
        return "activations and probabilities"
    return "probabilities, no activations" if backend.returns_logprobs else "text only"


def _spec(backend, args: argparse.Namespace) -> dict:
    return backend.spec() if hasattr(backend, "spec") else {"provider": "hf", "model": args.model, "logprobs": True}


def _is_paid(backend) -> bool:
    """Whether questions cost someone money: anything not on this machine."""
    from abstain.generators.remote import _is_local

    base_url = getattr(backend, "base_url", None)
    if not hasattr(backend, "usage"):
        return False
    return base_url is None or not _is_local(base_url)


def _generate(examples: list, backend, store: Path, *, seed: int, guard):
    from abstain.pipeline import build_records

    hidden = getattr(backend, "returns_hidden_states", True)
    return build_records(examples, backend, store, k=SAMPLES, with_verbalized=False, with_hidden_state=hidden,
                         seed=seed, guard=guard)


def _estimate(per_question: dict, remaining: int, args: argparse.Namespace) -> str:
    calls = per_question["calls"] * remaining
    tokens_in = per_question["input_tokens"] * remaining
    tokens_out = per_question["output_tokens"] * remaining
    line = f"{remaining} questions left: about {calls:,.0f} calls, {tokens_in:,.0f} input and {tokens_out:,.0f} output tokens"
    if args.price_in is not None and args.price_out is not None:
        line += f", about ${(tokens_in * args.price_in + tokens_out * args.price_out) / 1e6:,.2f}"
    return line


def _certify(store: Path, fit_store: Path, out: Path, *, alpha: float, backend, args, folder: Path, no_semantic: bool,
             spec: dict, signals: str) -> dict | None:
    """One certificate, or None if this promise cannot be made on these questions."""
    from abstain import cli

    device = args.device if args.provider == "hf" else (args.device or "cpu")
    request = argparse.Namespace(
        store=str(store), train=[str(fit_store)], scorer="fused", alpha=alpha, delta=args.delta, out=str(out),
        method=cli.DEFAULT_METHOD, model=backend.name, nli_model=args.nli_model, no_semantic=no_semantic, device=device,
    )
    previous, cli.ARTIFACTS = cli.ARTIFACTS, folder  # the entailment judgements are kept with the model's records
    try:
        cli.cmd_certify(request)
    except SystemExit as exc:
        if "not certifiable" not in str(exc):
            raise
        return None
    finally:
        cli.ARTIFACTS = previous
    certificate = json.loads(out.read_text(encoding="utf-8"))
    certificate.update(connector=spec, signals=signals)
    out.write_text(json.dumps(certificate, indent=2), encoding="utf-8")
    return certificate


def setup(args: argparse.Namespace) -> list[Path]:
    """Connect, try a few questions, say what the rest will cost, generate, fit, certify."""
    from abstain.thermal import ThermalGuard

    _choose(args)
    backend = _backend(args)
    paid = _is_paid(backend)
    if paid:
        most = TRIAL_QUESTIONS * (SAMPLES + 1 + 2 * args.check_replies) + 1
        if not _agreed(f"{args.model} is a paid service. Try {TRIAL_QUESTIONS} questions first (at most {most} calls)?",
                       already=args.yes):
            raise SystemExit("nothing was sent")
    if hasattr(backend, "describe"):
        try:
            backend.describe()
        except Exception as exc:  # noqa: BLE001 - whatever the service said, it is what the person needs to read
            raise SystemExit(f"could not get an answer from {args.model}: {exc}") from None
    signals = _signals(backend)
    print(f"{args.model} lets abstain see: {signals}", flush=True)
    if signals != "activations and probabilities":
        print("  a model that shows less answers fewer questions; the promise itself does not loosen", flush=True)

    name, fit, calibrate = _questions(args)
    slug = re.sub(r"[^a-z0-9.]+", "-", f"{args.provider}-{args.model}".lower()).strip("-")
    folder = Path(args.folder) if args.folder else Path.home() / ".abstain" / slug
    folder.mkdir(parents=True, exist_ok=True)
    fit_store, calibrate_store = folder / f"{name}.fit.jsonl", folder / f"{name}.calibrate.jsonl"

    # A store is about one model, one version and one way of asking it.
    spec = _spec(backend, args)
    state_file = folder / f"{name}.setup.json"
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {}
    if state.get("spec") not in (None, spec):
        raise SystemExit(f"{folder} holds records from {state['spec']}, and this run is {spec}; a certificate cannot "
                         "mix them, so give another --folder (or move that one away)")
    state["spec"] = spec
    state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")

    guard = ThermalGuard(pause_at=args.pause_at, resume_at=args.resume_at) if args.provider == "hf" else None
    from abstain.records import RecordStore

    all_examples = [*fit, *calibrate]
    def left() -> int:
        done = RecordStore(fit_store).existing_qids() | RecordStore(calibrate_store).existing_qids()
        return sum(e.qid not in done for e in all_examples)

    # The trial's answers are kept: these are questions the run needs anyway.
    if hasattr(backend, "usage") and "per_question" not in state:
        before = dict(backend.usage)
        trial = _generate(fit[:TRIAL_QUESTIONS], backend, fit_store, seed=args.seed, guard=guard)
        if trial.generated == 0 and trial.failed:
            raise SystemExit(f"{args.model} did not answer any of the trial questions: the reason is above")
        state["per_question"] = {key: (backend.usage[key] - before[key]) / max(trial.generated, 1) for key in before}
        state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")
    if "per_question" in state and left():
        line = _estimate(state["per_question"], left(), args)
        print(line, flush=True)
        if paid and not _agreed("Go ahead?", already=args.yes):
            raise SystemExit("stopped; your answers so far are kept, and the same command picks up from here")

    def answered(examples: list, store: Path) -> int:
        stats = _generate(examples, backend, store, seed=args.seed, guard=guard)
        if stats.failed:  # often a moment's trouble at the other end
            print(f"{stats.failed} questions failed; asking them once more", flush=True)
            stats = _generate(examples, backend, store, seed=args.seed, guard=guard)
        return stats.failed

    failed = answered(fit, fit_store) + answered(calibrate, calibrate_store)
    if failed > MAX_FAILED_SHARE * len(all_examples):
        raise SystemExit(f"{failed} of {len(all_examples)} questions never got an answer: the reasons are above. "
                         "Run the same command again; what is done is kept")

    no_semantic = args.no_semantic
    if not no_semantic and not all(importlib.util.find_spec(m) for m in ("torch", "transformers")):
        print('the entailment signals are off: they need pip install "abstain[local]". The certificate holds without '
              "them, on fewer answers", flush=True)
        no_semantic = True

    # The score learns what this model's wrong answers look like, so it has to have seen some.
    from abstain import cli

    fit_right = [r.correct for r in cli._load_records(str(fit_store))]
    every_right = [r.correct for r in cli._load_records(str(calibrate_store))] + fit_right
    print(f"\n{args.model} was right on {sum(every_right) / len(every_right):.1%} of {len(every_right)} questions", flush=True)
    if all(fit_right):
        raise SystemExit(f"{args.model} got all {len(fit_right)} fitting questions right, so there is nothing to learn its "
                         "mistakes from: give more questions (--questions), or harder ones (--questions-file)")
    if not any(fit_right):
        raise SystemExit(f"{args.model} got all {len(fit_right)} fitting questions wrong. If its answers look fine in "
                         f"{fit_store}, they may be too long to be graded as short answers")

    # Every answer is stored. A model loaded here would leave a small card no room for the entailment judge.
    if hasattr(backend, "unload"):
        backend.unload()

    certificates = []
    outcome = []
    alphas = [float(a) for a in str(args.alpha).split(",")]
    for alpha in alphas:
        out = folder / f"{name}-{alpha * 100:g}.calib.json"
        certificate = _certify(calibrate_store, fit_store, out, alpha=alpha, backend=backend, args=args, folder=folder,
                               no_semantic=no_semantic, spec=spec, signals=signals)
        if certificate is None:
            outcome.append(f"  at most {alpha:.0%} wrong: not possible on these questions")
            continue
        certificates.append(out)
        if failed:
            certificate["questions_failed"] = failed
            out.write_text(json.dumps(certificate, indent=2), encoding="utf-8")
        outcome.append(f"  at most {alpha:.0%} wrong: answers {certificate['coverage']:.1%} of the "
                       f"{certificate['n_calibration']} calibration questions")

    print(f"\n{args.model}, {signals}:")
    print("\n".join(outcome))
    if hasattr(backend, "usage"):
        used = backend.usage
        print(f"\nthis run: {used['calls']:,} calls, {used['input_tokens']:,} input and {used['output_tokens']:,} output tokens"
              + (f"; {used['cut_short']} replies were cut off before any text" if used["cut_short"] else ""))
    if not certificates:
        raise SystemExit("no promise could be made: more questions, or a higher --alpha, may change that")
    print(f"\nkept in {folder}\nuse it:\n  abstain ask --calibration \"{certificates[0]}\" \"your question\"")
    print(f"  ai = abstain.load(r\"{certificates[0]}\")")
    return certificates

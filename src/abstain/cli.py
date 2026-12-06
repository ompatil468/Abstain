"""Command line entry point: setup, generate, analyze, certify, replay, groups, drift, check, ask."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from abstain.conformal.selective import calibrate, certificate_floor
from abstain.data import load_examples
from abstain.eval.correctness import GRADERS, answer_key, grade_all, read_labels
from abstain.experiment import alpha_sweep, make_splits, repeated_splits, run_experiment
from abstain.records import RecordStore
from abstain.text import ANSWER_MAX_WORDS, SAMPLE_MAX_WORDS, extract_short_answer

_LOCAL_MODEL = Path("models/Qwen2.5-1.5B-Instruct")
DEFAULT_MODEL = str(_LOCAL_MODEL) if _LOCAL_MODEL.exists() else "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_NLI = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
ARTIFACTS = Path("artifacts")
DEFAULT_METHOD = "fallback"
# Analysis shares the laptop with nothing else, so it can afford to pause early.
ANALYSIS_PAUSE_AT = 80.0
ANALYSIS_RESUME_AT = 72.0
# Past this, or if a pause does not cool the card, the analysis stops (thermal.TooHot)
# instead of going on: its judgements are cached, so it picks up where it was.
ANALYSIS_STOP_AT = 86.0


# The grading rule in force for every store a command loads. `--grader` sets it.
GRADER = "short_answer"
# How far apart, in the share of questions accepting more than one answer, a certificate's
# calibration questions and the questions it is checked on may be before `check` says the
# answer keys differ (round 10: 53% against 0% turned a held 5% promise into 7.6% wrong).
ANSWER_KEY_TOLERANCE = 0.10


def _load_records(store_path: str):
    records = RecordStore(store_path).load()
    if not records:
        raise SystemExit(f"no records in {store_path}; run `abstain generate` first")
    # Re-derive answers and correctness on every load. Both are functions of the
    # stored raw completion and a rule, so recomputing them keeps one rule in force
    # across every record and lets a rule be fixed without touching the generations.
    for record in records:
        if record.greedy.raw_text is not None:
            record.greedy.text = extract_short_answer(record.greedy.raw_text, ANSWER_MAX_WORDS)
        for generation in record.samples:
            if generation.raw_text is not None:
                generation.text = extract_short_answer(generation.raw_text, SAMPLE_MAX_WORDS)
    grade_all(records, GRADERS[GRADER])
    return records


def _cooldown(device: str | None):
    """A between-batches pause for work that runs on the GPU, or None off it.

    Analysis judges tens of thousands of answer pairs in one go, and that heats a
    laptop GPU as surely as generation does.
    """
    if device is not None and not device.startswith("cuda"):
        return None
    from abstain.thermal import ThermalGuard

    guard = ThermalGuard(
        pause_at=ANALYSIS_PAUSE_AT, resume_at=ANALYSIS_RESUME_AT, stop_at=ANALYSIS_STOP_AT, strict=True
    )
    return guard.throttled() if guard.available else None


def _build_scorers(
    records, *, nli_model: str, skip_semantic: bool, device: str | None, train_records=None
):
    """Every scorer this data can support, fixed ones first.

    With `train_records`, the scorers that learn are fitted on them here and
    returned frozen, so the caller can treat the whole list as fixed functions and
    spend every evaluation record on calibration and test.
    """
    from abstain.scorers import (
        ActivationProbe,
        AnswerLength,
        AnswerSupport,
        FirstTokenLogprob,
        Frozen,
        Fused,
        Grounding,
        GroundingCache,
        LexicalDiversity,
        LookupAmbiguity,
        LookupWeakness,
        MinTokenLogprob,
        NegMeanLogprob,
        NotInPassage,
        PredictiveEntropy,
        SelfCheck,
        SemanticClusterCount,
        SemanticEntropy,
        SumLogprob,
        VerbalizedConfidence,
    )

    v1_fixed = [
        VerbalizedConfidence(),
        NegMeanLogprob(),
        PredictiveEntropy(),
        LexicalDiversity(),
    ]
    signals = [
        SumLogprob(),
        MinTokenLogprob(),
        FirstTokenLogprob(),
        AnswerSupport(),
        AnswerLength(),
        NotInPassage(),
        SelfCheck(informed=True),
        SelfCheck(informed=False),
    ]
    # Only where a passage was looked up. Elsewhere these have nothing to read, and
    # a signal that is missing everywhere is left out of the fused score, so no
    # score fitted before they existed changes.
    if any(r.meta.get("lookup") for r in records + list(train_records or [])):
        signals += [LookupAmbiguity(), LookupWeakness()]
    if not skip_semantic:
        from abstain.entailment import ClusterCache, NLIEntailment

        loaded = []

        def load_judge():
            if not loaded:
                print(f"loading entailment judge {nli_model} on {device or 'auto'}", flush=True)
                loaded.append(
                    NLIEntailment(nli_model, device=device, between_batches=_cooldown(device))
                )
            return loaded[0]

        slug = nli_model.split("/")[-1].lower()
        clusters = ClusterCache(
            ARTIFACTS / f"clusters.{slug}.json", load_judge, judge_name=nli_model
        )
        v1_fixed += [SemanticEntropy(clusters), SemanticClusterCount(clusters)]
        grounding = GroundingCache(
            ARTIFACTS / f"grounding.{slug}.json", lambda: load_judge().probabilities
        )
        signals += [Grounding(grounding), Grounding(grounding, contradiction=True)]

    # Composite scores. The sampling-based scores are coarse -- half of an easy
    # dataset can tie at zero -- so each is also offered with its ties ordered by
    # the answer's own log-probability.
    from abstain.scorers.combine import Ensemble, TieBroken

    by_name = {s.name: s for s in v1_fixed}
    logprob = by_name["neg_mean_logprob"]
    composites = [TieBroken(by_name["lexical_diversity"], logprob, name="lexical+logprob")]
    if "semantic_entropy" in by_name:
        composites.append(
            TieBroken(by_name["semantic_entropy"], logprob, name="semantic+logprob")
        )
        # Meaning first, wording second. Samples that agree in meaning but not in
        # wording turn out to be less reliable than samples that agree verbatim,
        # so string disagreement orders what semantic entropy leaves tied.
        composites.append(
            TieBroken(
                by_name["semantic_entropy"], by_name["lexical_diversity"],
                name="semantic+lexical",
            )
        )

    # Scorers that learn. The two probes read activations; `ensemble` is the first
    # version's combiner over its handful of scores; `fused` is everything at once.
    everyone = records + list(train_records or [])
    probes = []
    if all(r.greedy.hidden_state is not None for r in everyone):
        probes.append(ActivationProbe())
    if all(r.meta.get("check_hidden") for r in everyone):
        probes.append(ActivationProbe(source="check"))
    fused_members = [s for s in v1_fixed if s.name != "verbalized_confidence"] + signals
    learned = probes + [
        Ensemble(v1_fixed),
        Fused(fused_members + [copy.copy(p) for p in probes]),
    ]
    if train_records:
        print(f"fitting {len(learned)} learned scorers on {len(train_records)} training questions", flush=True)
        frozen = []
        for scorer in learned:
            try:
                frozen.append(Frozen(scorer.fit(train_records)))
            except Exception as exc:  # noqa: BLE001 - reported, and the rest still run
                print(f"  {scorer.name}: could not be fitted ({type(exc).__name__}: {exc})", flush=True)
        learned = frozen
        fused = next((f.inner for f in learned if f.name == "fused"), None)
        if fused is not None:
            ranked = sorted(fused.weights.items(), key=lambda kv: -abs(kv[1]))
            print("  fused leans on: " + ", ".join(f"{k} {v:+.2f}" for k, v in ranked[:8]), flush=True)
    return v1_fixed + signals + composites + learned


def _train_stores(args: argparse.Namespace) -> list[str]:
    given = getattr(args, "train", None) or []
    return [given] if isinstance(given, str) else list(given)


def _train_records(args: argparse.Namespace):
    """Every record of every --train store, or None when there is none."""
    stores = _train_stores(args)
    if not stores:
        return None
    records, seen = [], set()
    for store in stores:
        for record in _load_records(store):
            if record.qid in seen:
                raise SystemExit(f"{store} repeats question {record.qid} from another --train store")
            seen.add(record.qid)
            records.append(record)
    return records


def _refuse_overlap(records, train_records, what: str = "--store") -> None:
    """Stop if a question being evaluated was also used to fit the scorers.

    A scorer has seen the right answer to every question it was fitted on, so
    scoring those again flatters it, and a certificate calibrated on them is void.
    """
    if not train_records:
        return
    fitted_on = {r.qid for r in train_records}
    shared = [r.qid for r in records if r.qid in fitted_on]
    if shared:
        raise SystemExit(
            f"{len(shared)} questions in {what} are also in --train (first: {shared[0]}); "
            "scorers must be fitted on questions the evaluation never sees"
        )


def _split_fractions(train_records) -> dict:
    """How evaluation records are divided: no probe split once scorers are pre-fitted."""
    if train_records:
        return {"probe_frac": 0.0, "cal_frac": 0.60}
    return {"probe_frac": 0.20, "cal_frac": 0.50}


def _pick_scorer(scorers, name: str):
    scorer = next((s for s in scorers if s.name == name), None)
    if scorer is None:
        raise SystemExit(f"scorer {name!r} unavailable; have {[s.name for s in scorers]}")
    return scorer


def cmd_generate(args: argparse.Namespace) -> None:
    from abstain.generators import HFBackend
    from abstain.pipeline import build_records
    from abstain.thermal import ThermalGuard

    out = Path(args.out or ARTIFACTS / f"{args.dataset}.jsonl")
    examples = load_examples(args.dataset, args.n, seed=args.seed)
    print(f"{args.dataset}: {len(examples)} examples -> {out}", flush=True)
    guard = None if args.no_thermal_guard else ThermalGuard(
        pause_at=args.pause_at, resume_at=args.resume_at
    )
    if guard is not None:
        print(
            f"thermal guard: pause at {guard.pause_at:.0f}C, resume at "
            f"{guard.resume_at:.0f}C (GPU {'found' if guard.available else 'not found'})",
            flush=True,
        )
    backend = HFBackend(args.model, device=args.device, max_new_tokens=args.max_new_tokens)
    print(backend.memory_plan(), flush=True)
    build_records(
        examples,
        backend,
        out,
        k=args.k,
        temperature=args.temperature,
        with_verbalized=not args.no_verbalized,
        with_hidden_state=not args.no_hidden_state,
        seed=args.seed,
        guard=guard,
    )


def cmd_analyze(args: argparse.Namespace) -> None:
    records = _load_records(args.store)
    train_records = _train_records(args)
    _refuse_overlap(records, train_records)
    scorers = _build_scorers(
        records, nli_model=args.nli_model, skip_semantic=args.no_semantic, device=args.device,
        train_records=train_records,
    )
    # Scorers fitted on separate training questions leave nothing to learn here, so
    # no evaluation record is spent on a probe split.
    fractions = _split_fractions(train_records)
    probe_frac = fractions["probe_frac"]
    cal_frac = args.cal_frac if args.cal_frac is not None else fractions["cal_frac"]
    name = Path(args.store).stem
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    print(
        f"\n{name}: {len(records)} questions. A certificate for alpha={args.alpha:.0%} "
        f"needs at least {certificate_floor(args.alpha, args.delta)} answered calibration "
        f"points (delta={args.delta}).\n",
        flush=True,
    )

    # 1. one partition, in detail
    splits = make_splits(records, seed=args.seed, probe_frac=probe_frac, cal_frac=cal_frac)
    # named after the store: a store pooled from several datasets is not its first question's
    result = run_experiment(
        records, scorers, alpha=args.alpha, delta=args.delta, seed=args.seed,
        splits=splits, verbose=False, method=args.method, dataset=name,
    )
    print("ONE SPLIT (seed %d)" % args.seed)
    print(result.summary())

    # 2. the same experiment over many partitions
    usable = [s for s in scorers if not next(o for o in result.outcomes if o.name == s.name).error]
    repeated = repeated_splits(
        records, usable, alpha=args.alpha, delta=args.delta, n_splits=args.splits,
        seed=args.seed, method=args.method, probe_frac=probe_frac, cal_frac=cal_frac,
    )
    print(f"\nOVER {args.splits} RANDOM SPLITS (target risk <= {args.alpha:.1%}, search: {args.method})")
    for row in repeated:
        print("  " + row.row())

    # 3. what the guarantee costs: for the scorer named in advance, or else for
    # the one that yields the most at this target
    best_name = next((r.name for r in repeated if r.name == args.sweep_scorer), None)
    if best_name is None:
        best_name = next((r.name for r in repeated if r.certified_rate > 0), None)
    if best_name is None:
        # nothing certifies at this target: sweep the scorer that ranks best
        best_name = max(repeated, key=lambda r: r.mean_auroc).name if repeated else scorers[0].name
    best_scorer = next(s for s in scorers if s.name == best_name)
    sweep = alpha_sweep(
        records, best_scorer, delta=args.delta, n_splits=args.splits, seed=args.seed,
        method=args.method, alphas=tuple(float(a) for a in args.sweep.split(",")),
        probe_frac=probe_frac, cal_frac=cal_frac,
    )
    print(f"\nPRICE OF THE GUARANTEE ({best_name}, mean over {args.splits} splits)")
    print(
        f"  {'target':>7} {'certified':>10} {'coverage':>9} {'test risk':>10} {'ceiling':>8} "
        f"{'wrong blocked':>14} {'right kept':>11}"
    )
    for row in sweep:
        risk = f"{row['test_risk']:.1%}" if row["test_risk"] == row["test_risk"] else "-"
        print(
            f"  {row['alpha']:>7.1%} {row['certified_rate']:>10.0%} "
            f"{row['certified_coverage']:>9.1%} {risk:>10} {row['oracle_coverage']:>8.1%} "
            f"{row['wrong_blocked']:>14.1%} {row['right_kept']:>11.1%}"
        )

    report = {
        "grader": GRADER,
        # labels reached by reading an answer, which the grader was not asked about
        **({"read_labels": read_labels(records)} if read_labels(records) else {}),
        "error_rate": float(np.mean([r.loss for r in records])),  # every record, under that grader
        "train_store": _train_stores(args),
        "train_size": len(train_records or []),
        "split": {"probe_frac": probe_frac, "cal_frac": cal_frac},
        "one_split": result.to_json(),
        "repeated_splits": [vars(r) for r in repeated],
        "alpha_sweep": {"scorer": best_name, "rows": sweep},
    }
    tag = f"_{args.tag}" if getattr(args, "tag", None) else ""
    out = ARTIFACTS / f"{name}{tag}_alpha{args.alpha:g}_{args.method}_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")

    if not args.no_plots:
        from abstain.eval.plots import plot_guarantee_price, plot_risk_coverage

        # Five series, weakest signal to strongest, in fixed palette order. Scored on
        # every record: these are fixed functions of a question, so no split is
        # needed and the curves are less jagged than on a 300-question test set.
        shown = [
            ("verbalized_confidence", "self-rated confidence"),
            ("neg_mean_logprob", "token log-probability"),
            ("lexical_diversity", "string disagreement"),
            ("semantic_entropy", "semantic entropy"),
            ("semantic+lexical", "meaning, then wording (v1 best)"),
            ("fused", "fused: every signal (v2)"),
        ]
        by_name = {s.name: s for s in scorers}
        all_losses = [r.loss for r in records]
        curves = {}
        for key, label in shown:
            if key in by_name and not by_name[key].needs_fit:
                curves[label] = by_name[key].score_many(records)
        curves = {k: v for k, v in curves.items() if np.all(np.isfinite(v))}
        figure = plot_risk_coverage(
            curves, all_losses, ARTIFACTS / f"{name}_risk_coverage.png",
            title=f"{name}: how the error rate grows as more questions are answered",
        )
        print(f"wrote {figure}")
        price = plot_guarantee_price(
            sweep, ARTIFACTS / f"{name}_price.png", dataset=f"{name} ({best_name})"
        )
        print(f"wrote {price}")


def cmd_certify(args: argparse.Namespace) -> None:
    """Calibrate on every labelled record and save the certificate for deployment."""
    from abstain.abstainer import LOOKED_UP, Abstainer

    records = _load_records(args.store)
    train_records = _train_records(args)
    _refuse_overlap(records, train_records)
    scorers = _build_scorers(
        records, nli_model=args.nli_model, skip_semantic=args.no_semantic, device=args.device,
        train_records=train_records,
    )
    scorer = _pick_scorer(scorers, args.scorer)
    if scorer.needs_fit:
        raise SystemExit(
            f"{scorer.name} learns from data. Fit it on separate questions with "
            "--train <training store>; fitting and certifying on the same records "
            "would void the certificate"
        )
    out = Path(args.out or ARTIFACTS / f"{Path(args.store).stem}.calib.json")

    # A scorer that was fitted is saved beside the certificate, which records the
    # file's digest: the threshold belongs to that function and to no other.
    fitted = getattr(scorer, "inner", None)
    scorer_path = scorer_file = digest = None
    if fitted is not None:
        if not hasattr(fitted, "save"):
            raise SystemExit(
                f"{scorer.name} was fitted but cannot be saved for deployment; "
                "certify `fused` or a scorer that does not learn"
            )
        scorer_path = out.with_name(out.name.replace(".calib.json", "") + ".scorer.npz")
        digest = fitted.save(scorer_path)
        scorer_file = scorer_path.name

    k = len(records[0].samples)
    # no model is loaded to certify; the name only documents what produced the records
    ab = Abstainer(argparse.Namespace(name=args.model), scorer, k=k, scorer_digest=digest)
    cal = ab.calibrate(records, alpha=args.alpha, delta=args.delta, method=args.method)
    print(f"\n{Path(args.store).stem}: {len(records)} labelled questions, k={k}")
    print("  " + cal.summary())
    print("  " + ab.guarantee)
    if not cal.feasible:
        raise SystemExit("nothing to save: this risk target is not certifiable on this data")
    ab.save_calibration(out, scorer_file=scorer_file)  # with the answer key its questions accepted
    notes = {}
    if GRADER != "short_answer":
        # which answers counted as wrong when this was calibrated: part of what the promise means
        notes["grader"] = GRADER
    if read_labels(records):
        notes["read_labels"] = read_labels(records)
    if all(r.meta.get("lookup") for r in records):
        # and so is where the passage came from: `ask` must then look its passages up too
        notes["passage"] = LOOKED_UP
    if notes:
        saved = json.loads(Path(out).read_text(encoding="utf-8"))
        Path(out).write_text(json.dumps({**saved, **notes}, indent=2), encoding="utf-8")
    print(f"\nwrote {out}" + (f" and {scorer_path}" if scorer_path else ""))


def cmd_replay(args: argparse.Namespace) -> None:
    """Show the wrapper deciding on held-out questions, using stored generations.

    Nothing is generated: the model's answers and samples are read back from the
    store, a threshold is certified on the calibration split, and the decisions on
    the test split are printed one by one. It is the quickest way to see what the
    system does, and it runs without a GPU.
    """
    records = _load_records(args.store)
    train_records = _train_records(args)
    _refuse_overlap(records, train_records)
    scorers = _build_scorers(
        records, nli_model=args.nli_model, skip_semantic=args.no_semantic, device=args.device,
        train_records=train_records,
    )
    scorer = _pick_scorer(scorers, args.scorer)

    splits = make_splits(records, seed=args.seed, **_split_fractions(train_records))
    if scorer.needs_fit:
        scorer.fit(splits.probe_train)
    cal = calibrate(
        scorer.score_many(splits.calibration),
        [r.loss for r in splits.calibration],
        alpha=args.alpha, delta=args.delta, scorer=scorer.name, method=args.method,
    )
    print(f"\ncertified on {len(splits.calibration)} calibration questions:\n  {cal.summary()}\n")

    test_scores = scorer.score_many(splits.test)
    shown = 0
    for record, score in zip(splits.test, test_scores):
        if shown >= args.n:
            break
        answered = score <= cal.threshold
        verdict = "right" if record.correct else "WRONG"
        question = record.question if len(record.question) <= 88 else record.question[:85] + "..."
        print(f"Q  {question}")
        if answered:
            print(f"A  {record.greedy.text}   [{verdict}]   score {score:.2f} <= {cal.threshold:.2f}")
        else:
            print(
                f"-  refused   (it would have said: {record.greedy.text!r}, which is {verdict})"
                f"   score {score:.2f} > {cal.threshold:.2f}"
            )
        distinct = list(dict.fromkeys(record.sample_texts))
        print(f"   {len(record.samples)} samples said: {', '.join(repr(d) for d in distinct[:5])}"
              + (" ..." if len(distinct) > 5 else "") + "\n")
        shown += 1

    admitted = test_scores <= cal.threshold
    losses = np.array([r.loss for r in splits.test])
    n = len(splits.test)
    print(f"ALL {n} HELD-OUT QUESTIONS")
    print(f"  answered everything : {1 - losses.mean():6.1%} right, {losses.mean():6.1%} wrong")
    if admitted.any():
        print(
            f"  with the wrapper    : answers {admitted.mean():.1%} of them, "
            f"{1 - losses[admitted].mean():.1%} right, {losses[admitted].mean():.1%} wrong "
            f"(promised <= {args.alpha:.0%})"
        )
    else:
        print("  with the wrapper    : refuses everything")
    refused = ~admitted
    if refused.any():
        print(
            f"  what it refused     : {refused.mean():.1%} of questions, of which "
            f"{losses[refused].mean():.1%} would have been wrong"
        )


def _merge_map(merge: list[str] | None, rest: str | None) -> dict[str, str]:
    """`["explanation=why,how"]` -> {"why": "explanation", "how": "explanation"}."""
    mapping: dict[str, str] = {}
    for item in merge or []:
        name, _, members = item.partition("=")
        types = [t.strip() for t in members.split(",") if t.strip()]
        if not name.strip() or not types:
            raise SystemExit(f"--merge wants NAME=type,type,... and got {item!r}")
        for t in types:
            if t in mapping:
                raise SystemExit(f"--merge puts {t!r} in two groups")
            mapping[t] = name.strip()
    return mapping


def _merged(group, mapping: dict[str, str], rest: str | None) -> str:
    return mapping.get(str(group), rest if rest else str(group))


def cmd_groups(args: argparse.Namespace) -> None:
    """Show what a single global threshold hides inside subgroups, out of sample.

    For each random partition the thresholds are certified on the calibration split
    and applied to the test split; answers and errors are then pooled per group
    across partitions. Pooling reuses questions, so the per-group rates are
    estimates with the precision of roughly one test split, not of the pooled
    count -- small groups stay noisy, and the group sizes are printed for that
    reason.
    """
    from collections import defaultdict

    from abstain.conformal.grouped import calibrate_by_group

    records = _load_records(args.store)
    train_records = _train_records(args)
    _refuse_overlap(records, train_records)
    fractions = _split_fractions(train_records)
    cal_frac = getattr(args, "cal_frac", None)
    if cal_frac is not None:
        fractions = {**fractions, "cal_frac": cal_frac}
    scorers = _build_scorers(
        records, nli_model=args.nli_model, skip_semantic=args.no_semantic, device=args.device,
        train_records=train_records,
    )
    scorer = _pick_scorer(scorers, args.scorer)
    if scorer.needs_fit:
        raise SystemExit(
            "groups compares fixed scores; pick one that does not learn, or fit the "
            "learned ones on separate questions with --train"
        )

    scores = scorer.score_many(records)
    losses = np.array([r.loss for r in records])
    groups = np.array([r.group for r in records], dtype=object)
    # `groups` is what the table is broken down by; `policy` is what gets a
    # threshold of its own. They differ once question types are merged.
    merge = _merge_map(args.merge, args.rest)
    policy = np.array([_merged(g, merge, args.rest) for g in groups], dtype=object)
    index = {r.qid: i for i, r in enumerate(records)}

    tally = {
        mode: defaultdict(lambda: {"seen": 0, "answered": 0, "errors": 0})
        for mode in ("marginal", "grouped")
    }
    by_policy = {
        mode: defaultdict(lambda: {"seen": 0, "answered": 0, "errors": 0})
        for mode in ("marginal", "grouped")
    }
    certified = defaultdict(int)
    marginal_ok = 0
    for k in range(args.splits):
        splits = make_splits(records, seed=args.seed + k, **fractions)
        cal = np.array([index[r.qid] for r in splits.calibration])
        test = np.array([index[r.qid] for r in splits.test])

        marginal = calibrate(
            scores[cal], losses[cal], alpha=args.alpha, delta=args.delta, method=args.method
        )
        marginal_ok += marginal.feasible
        try:
            grouped = calibrate_by_group(
                scores[cal], losses[cal], policy[cal], alpha=args.alpha, delta=args.delta,
                min_group_size=args.min_group_size, method=args.method,
            )
        except ValueError:
            grouped = None
        if grouped is not None:
            for g in grouped.certified_groups:
                certified[g] += 1

        for i in test:
            g = groups[i]
            for mode, admitted in (
                ("marginal", scores[i] <= marginal.threshold),
                ("grouped", grouped is not None and grouped.admits(scores[i], policy[i])),
            ):
                for cell in (tally[mode][g], by_policy[mode][policy[i]]):
                    cell["seen"] += 1
                    cell["answered"] += int(admitted)
                    cell["errors"] += int(admitted and losses[i] == 1.0)

    def total(mode):
        seen = sum(c["seen"] for c in tally[mode].values())
        answered = sum(c["answered"] for c in tally[mode].values())
        errors = sum(c["errors"] for c in tally[mode].values())
        return answered / max(seen, 1), errors / max(answered, 1)

    name = Path(args.store).stem
    print(
        f"\n{name}: {len(records)} questions, scorer {scorer.name}, target risk <= "
        f"{args.alpha:.1%}, {args.splits} random splits, held-out results pooled"
    )
    print(f"one global threshold was certifiable in {marginal_ok}/{args.splits} splits\n")
    print(
        f"  {'group':<10} {'n':>4}   {'ONE THRESHOLD':<24}   {'ONE THRESHOLD PER GROUP':<34}"
    )
    print(
        f"  {'':<10} {'':>4}   {'answered':>9} {'risk':>7}          "
        f"{'certified':>9} {'answered':>9} {'risk':>7}"
    )
    rows = []
    for g in sorted(set(groups), key=lambda x: -int((groups == x).sum())):
        n = int((groups == g).sum())
        m, c = tally["marginal"][g], tally["grouped"][g]
        m_cov = m["answered"] / max(m["seen"], 1)
        m_risk = m["errors"] / m["answered"] if m["answered"] else float("nan")
        c_cov = c["answered"] / max(c["seen"], 1)
        c_risk = c["errors"] / c["answered"] if c["answered"] else float("nan")
        flag = "  ABOVE" if m_risk == m_risk and m_risk > args.alpha else "       "
        risk_m = f"{m_risk:7.1%}" if m_risk == m_risk else "      -"
        risk_c = f"{c_risk:7.1%}" if c_risk == c_risk else "      -"
        own = _merged(g, merge, args.rest)
        print(
            f"  {g:<10} {n:>4}   {m_cov:>9.1%} {risk_m}{flag}   "
            f"{certified[own] / args.splits:>9.0%} {c_cov:>9.1%} {risk_c}"
            + (f"   (in {own})" if own != g else "")
        )
        rows.append(
            {
                "group": str(g), "n": n, "calibrated_as": str(own),
                "marginal_coverage": m_cov, "marginal_risk": m_risk,
                "grouped_certified_rate": certified[own] / args.splits,
                "grouped_coverage": c_cov, "grouped_risk": c_risk,
            }
        )
    m_cov, m_risk = total("marginal")
    c_cov, c_risk = total("grouped")
    print(
        f"  {'ALL':<10} {len(records):>4}   {m_cov:>9.1%} {m_risk:7.1%}          "
        f"{'':>9} {c_cov:>9.1%} {c_risk:7.1%}"
    )
    merged_rows = []
    if merge or args.rest:
        print("\n  the groups that were given a threshold of their own:")
        for g in sorted(set(policy), key=lambda x: -int((policy == x).sum())):
            m, c = by_policy["marginal"][g], by_policy["grouped"][g]
            cells = {
                "group": str(g), "n": int((policy == g).sum()),
                "members": sorted({str(t) for t in groups[policy == g]}),
                "marginal_coverage": m["answered"] / max(m["seen"], 1),
                "marginal_risk": m["errors"] / m["answered"] if m["answered"] else float("nan"),
                "grouped_certified_rate": certified[g] / args.splits,
                "grouped_coverage": c["answered"] / max(c["seen"], 1),
                "grouped_risk": c["errors"] / c["answered"] if c["answered"] else float("nan"),
            }
            merged_rows.append(cells)
            print(
                f"  {g:<12} {cells['n']:>5}   one threshold: {cells['marginal_coverage']:6.1%} answered, "
                f"{cells['marginal_risk']:5.1%} wrong   own threshold: certified "
                f"{cells['grouped_certified_rate']:4.0%}, {cells['grouped_coverage']:6.1%} answered, "
                f"{cells['grouped_risk']:5.1%} wrong   ({', '.join(cells['members'])})"
            )
    suffix = "_merged" if (merge or args.rest) else ""
    # another share of the questions to calibrate on is another analysis, and gets a file of its own
    suffix += f"_cal{round(100 * cal_frac)}" if cal_frac is not None else ""
    out = ARTIFACTS / f"{name}_groups{suffix}_alpha{args.alpha:g}.json"
    out.write_text(
        json.dumps(
            {
                "scorer": scorer.name, "alpha": args.alpha, "splits": args.splits,
                "split": fractions,
                **({"read_labels": read_labels(records)} if read_labels(records) else {}),
                "marginal_certified_rate": marginal_ok / args.splits,
                "overall": {
                    "marginal_coverage": m_cov, "marginal_risk": m_risk,
                    "grouped_coverage": c_cov, "grouped_risk": c_risk,
                },
                "groups": rows,
                "policy_groups": merged_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nwrote {out}")


def cmd_drift(args: argparse.Namespace) -> None:
    """Freeze a certificate on one distribution, then deploy it on another."""
    from abstain.conformal.drift import AdaptiveThreshold, score_drift

    cal_records = _load_records(args.store)
    deploy_records = _load_records(args.deploy_store)
    train_records = _train_records(args)
    _refuse_overlap(cal_records, train_records)
    _refuse_overlap(deploy_records, train_records, what="--deploy-store")
    scorers = _build_scorers(
        cal_records, nli_model=args.nli_model, skip_semantic=args.no_semantic, device=args.device,
        train_records=train_records,
    )
    scorer = _pick_scorer(scorers, args.scorer)
    splits = make_splits(cal_records, seed=args.seed, **_split_fractions(train_records))
    if scorer.needs_fit:
        scorer.fit(splits.probe_train)
    cal_scores = scorer.score_many(splits.calibration)
    cal = calibrate(
        cal_scores, [r.loss for r in splits.calibration],
        alpha=args.alpha, delta=args.delta, scorer=scorer.name, method=args.method
    )
    print(f"\ncertified on {Path(args.store).stem}:\n  {cal.summary()}")

    rng = np.random.default_rng(args.seed)
    in_dist = list(splits.test)
    rng.shuffle(in_dist)
    out_dist = list(deploy_records)
    rng.shuffle(out_dist)
    stream = in_dist + out_dist
    shift_at = len(in_dist)

    stream_scores = scorer.score_many(stream)
    stream_losses = np.array([r.loss for r in stream])

    report = score_drift(cal_scores, stream_scores[shift_at:])
    print(f"  drift check on the new traffic: {report.summary()}")

    adaptive = AdaptiveThreshold(
        alpha=args.alpha, level=cal.coverage, lr=args.lr, initial_scores=cal_scores
    )
    # Risk is tracked over a trailing window of answers rather than cumulatively:
    # a running average since the start dilutes what happens after the shift with
    # everything that went right before it.
    from collections import deque

    window = args.window
    names = ("fixed", "adaptive")
    recent = {n: deque(maxlen=window) for n in names}
    history = {n: [] for n in names}
    phase = {n: {"before": [0, 0], "after": [0, 0]} for n in names}

    for step, (score, loss) in enumerate(zip(stream_scores, stream_losses)):
        when = "before" if step < shift_at else "after"
        decisions = {"fixed": score <= cal.threshold, "adaptive": adaptive.admits(score)}
        adaptive.observe(score, float(loss) if decisions["adaptive"] else None)
        for n in names:
            if decisions[n]:
                phase[n][when][0] += 1
                phase[n][when][1] += int(loss)
                recent[n].append(loss)
            enough = len(recent[n]) >= min(30, window)
            history[n].append(float(np.mean(recent[n])) if enough else float("nan"))

    def cell(counts):
        answered, errors = counts
        return f"answered {answered:4d}, {errors / answered:5.1%} wrong" if answered else "answered    0"

    n_after = len(stream) - shift_at
    print(
        f"\n  {'':<19} {'before the shift (%d q)' % shift_at:<30} "
        f"{'after the shift (%d q)' % n_after:<30}"
    )
    labels = {"fixed": "frozen threshold", "adaptive": "adaptive threshold"}
    for n in names:
        after = phase[n]["after"]
        broke = after[0] and after[1] / after[0] > args.alpha
        print(
            f"  {labels[n]:<19} {cell(phase[n]['before']):<30} {cell(after):<30}"
            f"{'  <-- promised <= %s' % format(args.alpha, '.1%') if broke else ''}"
        )
    tail = {n: (float(np.mean(recent[n])) if recent[n] else float("nan")) for n in names}
    print(
        f"  over the final {window} answers: frozen {tail['fixed']:.1%} wrong, "
        f"adaptive {tail['adaptive']:.1%} wrong"
    )

    deploy_name = Path(args.deploy_store).stem
    out = ARTIFACTS / f"drift_{Path(args.store).stem}_to_{deploy_name}.json"
    out.write_text(
        json.dumps(
            {
                "scorer": scorer.name, "alpha": args.alpha, "threshold": cal.threshold,
                "certified_coverage": cal.coverage, "risk_ucb": cal.risk_ucb,
                "ks_statistic": report.statistic, "ks_p_value": report.p_value,
                "shift_at": shift_at, "n_after": n_after, "window": window,
                "phases": {
                    n: {k: {"answered": v[0], "errors": v[1]} for k, v in phase[n].items()}
                    for n in names
                },
                "final_window_risk": tail,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nwrote {out}")

    if not args.no_plots:
        from abstain.eval.plots import plot_drift

        p = plot_drift(
            history, ARTIFACTS / f"drift_to_{deploy_name}.png", alpha=args.alpha,
            shift_at=shift_at, window=window,
        )
        print(f"wrote {p}")


def cmd_check(args: argparse.Namespace) -> None:
    """Apply a saved certificate, unchanged, to labelled questions it has never seen.

    The certificate promises an error rate on traffic that resembles what it was
    calibrated on. Splitting one dataset many ways examines that promise from the
    inside; this examines it from the outside: one frozen threshold, one frozen
    scorer, new questions, and a count of how many answers came out wrong.
    """
    from abstain.conformal.selective import binomial_risk_ucb
    from abstain.experiment import blocked_and_kept, excess_risk_p_value, verdict
    from abstain.scorers import Fused, file_digest

    calibration = Path(args.calibration)
    certificate = json.loads(calibration.read_text(encoding="utf-8"))
    records = _load_records(args.store)
    by_name = {
        s.name: s
        for s in _build_scorers(
            records, nli_model=args.nli_model, skip_semantic=args.no_semantic, device=args.device
        )
    }

    name = certificate.get("scorer", "semantic_entropy")
    scorer_file = certificate.get("scorer_file")
    if scorer_file:
        path = calibration.parent / scorer_file
        if not path.exists():
            raise SystemExit(f"the certificate needs its fitted scorer, {path}, which is missing")
        if file_digest(path) != certificate.get("scorer_sha256"):
            raise SystemExit(f"{path} is not the scorer this certificate was issued for")

        def member(member_name: str):
            if member_name not in by_name:
                raise SystemExit(f"the scorer reads {member_name!r}, which these records cannot supply")
            return by_name[member_name]

        scorer = Fused.load(path, member)
        fitted_on = scorer.fitted_qids & {r.qid for r in records}
        if fitted_on:
            raise SystemExit(
                f"{len(fitted_on)} of these questions were used to fit the scorer; "
                "a check has to be on questions it has never seen"
            )
    elif name in by_name and not by_name[name].needs_fit:
        scorer = by_name[name]
    else:
        raise SystemExit(f"certificate is for scorer {name!r}, which cannot be rebuilt here")

    k = len(records[0].samples)
    if certificate.get("k") not in (None, k):
        raise SystemExit(f"the certificate is for k={certificate['k']} samples; these records have {k}")

    alpha, threshold = float(certificate["alpha"]), float(certificate["threshold"])
    scores = np.asarray(scorer.score_many(records), dtype=float)
    losses = np.array([r.loss for r in records])
    admitted = scores <= threshold
    answered, errors = int(admitted.sum()), int(losses[admitted].sum())
    blocked, kept = blocked_and_kept(admitted, losses)
    risk = errors / answered if answered else float("nan")
    reading = verdict(errors, answered, alpha)
    upper = binomial_risk_ucb(errors, answered, 0.05) if answered else float("nan")

    store_name = Path(args.store).stem
    print(
        f"\n{calibration.name}: answer when {name} <= {threshold:.4f}, promised at most "
        f"{alpha:.1%} wrong (calibrated on {certificate.get('n_calibration', '?')} questions)"
    )
    print(f"applied unchanged to {store_name}: {len(records)} labelled questions")
    print(f"  wrong if everything is answered : {losses.mean():.1%}")
    if answered:
        print(
            f"  answered                        : {answered} ({answered / len(records):.1%}), "
            f"{errors} wrong = {risk:.2%}  (95% upper bound {upper:.2%})"
        )
    else:
        print("  answered                        : none")
    print(f"  wrong answers blocked           : {blocked:.1%}; right answers kept: {kept:.1%}")
    print(f"  the promise                     : {reading}")
    key = _compare_answer_keys(certificate.get("answer_key"), answer_key(records))
    print(f"  the answer key                  : {key['reading']}")

    out = Path(args.out or ARTIFACTS / f"check_{calibration.name.replace('.calib.json', '')}_on_{store_name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "certificate": calibration.name, "grader": GRADER, "scorer": name, "threshold": threshold,
                "alpha": alpha, "n_calibration": certificate.get("n_calibration"),
                "store": store_name, "n": len(records), "base_error": float(losses.mean()),
                "answered": answered, "errors": errors, "coverage": answered / len(records),
                "risk": risk, "risk_upper_95": upper,
                "p_value_risk_above_alpha": excess_risk_p_value(errors, answered, alpha),
                "verdict": reading, "wrong_blocked": blocked, "right_kept": kept,
                "answer_key": {k: v for k, v in key.items() if k != "reading"},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nwrote {out}")


def _compare_answer_keys(certified: dict | None, checked: dict) -> dict:
    """Whether the questions are graded against the key the certificate was calibrated under.

    Compared on the share of questions accepting more than one answer, which two draws of
    one source keep within a few points of each other; past ANSWER_KEY_TOLERANCE the keys
    differ, and a verdict reached under the other one says little about the promise.
    """
    if certified is None:
        return {"certificate": None, "store": checked, "differs": None,
                "reading": f"not recorded in this certificate; these questions accept "
                           f"{checked['accepted_per_question']:.1f} answers each, "
                           f"{checked['more_than_one']:.0%} more than one"}
    differs = abs(certified["more_than_one"] - checked["more_than_one"]) > ANSWER_KEY_TOLERANCE
    reading = (f"{certified['more_than_one']:.0%} of the calibration questions accepted more than one answer, "
               f"{checked['more_than_one']:.0%} of these do")
    if differs:
        reading += ("; DIFFERENT. The promise was made under the other key, so this verdict "
                    "measures the key as much as the certificate")
    return {"certificate": certified, "store": checked, "differs": differs, "reading": reading}


def _scorer_for_certificate(certificate: dict, folder: Path, reader):
    """`api.scorer_for_certificate`, with its refusals as the command line's."""
    from abstain.api import CertificateError, scorer_for_certificate

    try:
        return scorer_for_certificate(certificate, folder, reader)
    except CertificateError as exc:
        raise SystemExit(str(exc))


def cmd_ask(args: argparse.Namespace) -> None:
    """Answer or refuse live questions under a saved certificate."""
    from abstain.abstainer import LOOKED_UP
    from abstain.api import CertificateError, certificate_path, load

    context = args.context or ""
    if args.context_file:
        context = Path(args.context_file).read_text(encoding="utf-8")

    certificate = json.loads(certificate_path(args.calibration).read_text(encoding="utf-8"))
    # A certificate belongs to one kind of question: said before the model is loaded.
    looked_up = certificate.get("passage") == LOOKED_UP
    if looked_up and not args.lookup:
        raise SystemExit(
            "this certificate was calibrated on questions whose passage was looked up; "
            "run it with --lookup squad (or sciq, or trivia: the corpus it was calibrated over)"
        )
    if args.lookup and not looked_up:
        raise SystemExit(
            "this certificate was calibrated on questions that came with their passage; "
            "it promises nothing about passages that are looked up"
        )
    if args.lookup and context:
        raise SystemExit("--lookup finds the passage; give it no --context")
    paragraphs = None
    if args.lookup:
        from abstain.retrieval import CORPORA

        paragraphs = CORPORA[args.lookup]()
        print(f"looking passages up among {len(paragraphs)} paragraphs")
    try:
        ab = load(args.calibration, lookup=paragraphs, model=args.model, device=args.device,
                  nli_model=args.nli_model, nli_device=args.nli_device, k=args.k)
    except CertificateError as exc:
        raise SystemExit(str(exc))
    print(f"\nguarantee: {ab.guarantee}")
    if context:
        print(f"passage: {context[:100]}{'...' if len(context) > 100 else ''}")
    print()

    def handle(question: str) -> None:
        answer = ab.ask(question, context)
        distinct = list(dict.fromkeys(answer.samples))
        print(f"Q  {question}")
        if answer.lookup is not None:
            found = answer.lookup
            print(f"   looked up: {found.title.replace('_', ' ')} "
                  f"(score {found.score:.1f}, next best {found.runner_up:.1f})")
        print(f"{'A ' if answer.answered else '- '} {answer}")
        if answer.decided_early:
            print("   decided on the answer and its plain self-check alone; no samples drawn\n")
        else:
            print(f"   {len(answer.samples)} samples said: {', '.join(repr(d) for d in distinct[:6])}\n")

    if args.questions:
        for question in args.questions:
            handle(question)
        return

    print("ask a question (empty line to quit)")
    while True:
        try:
            question = input("> ").strip()
        except EOFError:
            break
        if not question:
            break
        handle(question)


def cmd_setup(args: argparse.Namespace) -> None:
    """Attach abstain to a model: ask it labelled questions and certify the result."""
    from abstain.attach import setup

    setup(args)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="abstain", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--device", default=None)
        p.add_argument("--nli-model", default=DEFAULT_NLI)
        p.add_argument("--no-semantic", action="store_true")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument(
            "--grader", default="short_answer", choices=sorted(GRADERS),
            help="the rule that decides whether an answer was right, for every store this command loads",
        )
        p.add_argument(
            "--train", nargs="+", default=None, metavar="STORE",
            help="records from separate training questions, for the scorers that learn "
                 "(several stores are pooled)",
        )
        p.add_argument(
            "--method",
            default=DEFAULT_METHOD,
            choices=["fallback", "multi_start", "fixed_sequence", "bonferroni"],
            help="how the threshold grid is searched",
        )

    g = sub.add_parser("generate", help="run the model over a dataset and store records")
    g.add_argument(
        "--dataset", required=True,
        choices=["squad_open", "squad_closed", "sciq", "sciq_open",
                 "squad_open_train", "sciq_train", "sciq_open_train",
                 "squad_open_fresh", "squad_closed_fresh", "squad_closed_train",
                 "sciq_fresh", "sciq_open_fresh", "sciq_open_fresh2", "squad_explain_fresh",
                 "trivia_train", "trivia_fresh", "squad_explain_fresh2",
                 "squad_lookup_train", "squad_lookup_fresh", "sciq_lookup_train", "sciq_lookup_fresh",
                 "trivia_wiki_fresh", "trivia_lookup_train", "trivia_lookup_fresh",
                 "squad_enwiki_train", "sciq_enwiki_train", "trivia_enwiki_train",
                 "nq_enwiki_train", "nq_enwiki_fresh", "trivia_enwiki_fresh", "squad_open_fresh3"],
    )
    g.add_argument("-n", type=int, default=1200)
    g.add_argument("--model", default=DEFAULT_MODEL)
    g.add_argument("--k", type=int, default=10)
    g.add_argument("--temperature", type=float, default=1.0)
    g.add_argument("--max-new-tokens", type=int, default=32)
    g.add_argument("--out", default=None)
    g.add_argument("--no-verbalized", action="store_true")
    g.add_argument("--no-hidden-state", action="store_true")
    g.add_argument("--device", default=None)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--pause-at", type=float, default=84.0, help="GPU C to pause at")
    g.add_argument("--resume-at", type=float, default=78.0, help="GPU C to resume at")
    g.add_argument("--no-thermal-guard", action="store_true")
    g.set_defaults(func=cmd_generate)

    a = sub.add_parser("analyze", help="score, certify, and report on held-out data")
    a.add_argument("--store", required=True)
    a.add_argument("--cal-frac", type=float, default=None, help="share of records used to calibrate")
    a.add_argument("--alpha", type=float, default=0.05)
    a.add_argument("--delta", type=float, default=0.05)
    a.add_argument("--splits", type=int, default=50, help="random partitions to average over")
    a.add_argument(
        "--sweep", default="0.02,0.03,0.05,0.075,0.10,0.15,0.20",
        help="risk targets for the price-of-the-guarantee table",
    )
    a.add_argument(
        "--sweep-scorer", default=None,
        help="scorer for that table (default: whichever answers most at --alpha)",
    )
    a.add_argument("--no-plots", action="store_true")
    a.add_argument("--tag", default=None, help="added to the report's file name, to keep two runs apart")
    common(a)
    a.set_defaults(func=cmd_analyze)

    c = sub.add_parser("certify", help="calibrate on all labelled data and save the certificate")
    c.add_argument("--store", required=True)
    c.add_argument("--alpha", type=float, default=0.05)
    c.add_argument("--delta", type=float, default=0.05)
    c.add_argument("--scorer", default="semantic_entropy")
    c.add_argument("--out", default=None)
    c.add_argument("--model", default=DEFAULT_MODEL, help="recorded in the certificate")
    common(c)
    c.set_defaults(func=cmd_certify)

    r = sub.add_parser("replay", help="watch the wrapper decide on held-out questions (no GPU)")
    r.add_argument("--store", required=True)
    r.add_argument("--alpha", type=float, default=0.05)
    r.add_argument("--delta", type=float, default=0.05)
    r.add_argument("--scorer", default="semantic_entropy")
    r.add_argument("-n", type=int, default=12, help="questions to print")
    common(r)
    r.set_defaults(func=cmd_replay)

    gr = sub.add_parser("groups", help="marginal vs group-conditional calibration")
    gr.add_argument("--store", required=True)
    gr.add_argument("--alpha", type=float, default=0.10)
    gr.add_argument("--delta", type=float, default=0.05)
    gr.add_argument("--scorer", default="semantic_entropy")
    gr.add_argument("--min-group-size", type=int, default=50)
    gr.add_argument("--splits", type=int, default=50)
    gr.add_argument("--cal-frac", type=float, default=None, help="share of records used to calibrate")
    gr.add_argument(
        "--merge", action="append", metavar="NAME=TYPE,TYPE",
        help="calibrate these question types together as one group (repeatable)",
    )
    gr.add_argument("--rest", default=None, help="one group for every type not merged")
    common(gr)
    gr.set_defaults(func=cmd_groups)

    d = sub.add_parser("drift", help="deploy a frozen certificate on shifted traffic")
    d.add_argument("--store", required=True)
    d.add_argument("--deploy-store", required=True)
    d.add_argument("--alpha", type=float, default=0.10)
    d.add_argument("--delta", type=float, default=0.05)
    d.add_argument("--scorer", default="semantic_entropy")
    d.add_argument("--lr", type=float, default=0.03)
    d.add_argument("--window", type=int, default=100, help="answers in the trailing risk window")
    d.add_argument("--no-plots", action="store_true")
    common(d)
    d.set_defaults(func=cmd_drift)

    ch = sub.add_parser("check", help="apply a saved certificate to labelled questions it never saw")
    ch.add_argument("--calibration", required=True)
    ch.add_argument("--store", required=True)
    ch.add_argument("--out", default=None)
    common(ch)
    ch.set_defaults(func=cmd_check)

    k = sub.add_parser("ask", help="answer or refuse a question with a saved certificate")
    k.add_argument("questions", nargs="*", help="omit to be prompted interactively")
    k.add_argument("--calibration", required=True, help="a certificate file, or the name of a shipped one")
    k.add_argument("--context", default=None, help="a passage the questions are about")
    k.add_argument("--context-file", default=None)
    k.add_argument(
        "--lookup", default=None, choices=["squad", "sciq", "trivia"],
        help="find the passage by keyword among SQuAD's paragraphs (or SciQ's, or the Wikipedia pages "
        "of TriviaQA) instead of being given one; for a certificate calibrated that way",
    )
    k.add_argument("--model", default=None, help="default: the model the certificate names")
    k.add_argument("--k", type=int, default=10)
    k.add_argument("--nli-device", default="cpu")
    common(k)
    k.set_defaults(func=cmd_ask)

    s = sub.add_parser("setup", help="attach abstain to any model and certify it (asks which, if not told)")
    s.add_argument("--provider", default=None, choices=["claude", "openai", "ollama", "lmstudio", "llamacpp", "hf"],
                   help="use openai with --base-url for any other server speaking that protocol")
    s.add_argument("--model", default=None, help="the model's name, as its provider knows it")
    s.add_argument("--base-url", default=None, help="where an OpenAI-style server listens")
    s.add_argument("--api-key-env", default="OPENAI_API_KEY",
                   help="the environment variable holding an OpenAI-style server's key; the key is never saved")
    s.add_argument("--kind", default=None, choices=["passage", "memory"], help="what the model will be asked")
    s.add_argument("--questions", type=int, default=2000, help="how many to ask: a quarter fit the score, the rest calibrate")
    s.add_argument("--questions-file", default=None,
                   help='your own questions, as JSON lines with "question", "answers" and optionally "context"')
    s.add_argument("--alpha", default="0.05,0.1,0.2", help="the promises to certify: share of answers allowed to be wrong")
    s.add_argument("--delta", type=float, default=0.05)
    s.add_argument("--folder", default=None, help="where to keep everything (default: ~/.abstain/<provider>-<model>)")
    s.add_argument("--yes", action="store_true", help="accept the cost without asking")
    s.add_argument("--price-in", type=float, default=None, help="dollars per million input tokens, to show a cost")
    s.add_argument("--price-out", type=float, default=None, help="dollars per million output tokens")
    s.add_argument("--check-replies", type=int, default=3, help="self-check replies, for a model without probabilities")
    s.add_argument("--concurrency", type=int, default=8, help="requests at once")
    s.add_argument("--timeout", type=float, default=300.0, help="seconds to wait for one reply from a server")
    s.add_argument("--effort", default=None, help="Claude's effort setting; part of what is certified")
    s.add_argument("--pause-at", type=float, default=84.0, help="GPU C to pause at, for a model loaded here")
    s.add_argument("--resume-at", type=float, default=78.0, help="GPU C to resume at")
    common(s)
    s.set_defaults(func=cmd_setup)

    args = parser.parse_args(argv)
    global GRADER
    previous, GRADER = GRADER, getattr(args, "grader", GRADER)
    try:
        args.func(args)
    finally:
        GRADER = previous


if __name__ == "__main__":
    main()

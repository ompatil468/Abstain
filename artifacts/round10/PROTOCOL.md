# Round 10: the proof

Written 2026-10-27, at 08:40, before any answer to any question below exists: not one of these
questions has been through a model. The plan it belongs to is `ROADMAP.md` (week 4): a registered
fresh test of several thousand questions of several kinds, one dataset abstain has never touched,
the library nobody prepared, promises of 2, 3, 5 and 10%.

## The questions

Four new stores, drawn by `abstain.data` as written before this entry; each was checked to hold 0
questions already in any store (`artifacts/**/*.jsonl`).

| store | questions | kind | passage |
|---|---|---|---|
| `nq_enwiki_train` | 1,000 | Natural Questions (open), training split | looked up in English Wikipedia |
| `nq_enwiki_fresh` | 3,610 | Natural Questions (open), the whole validation split | looked up in English Wikipedia |
| `trivia_enwiki_fresh` | 2,500 | TriviaQA, Wikipedia questions after every earlier draw | looked up in English Wikipedia |
| `squad_open_fresh3` | 3,000 | SQuAD training split, past the scorers' 2,000 | handed over (the question's own paragraph) |

- **Natural Questions** are real search-engine queries; abstain has never used them. The training
  and validation questions share none (checked, after normalising case and spaces).
- **The quiz questions** come after every TriviaQA draw of rounds 5, 6 and 8, and leave out the
  questions of round 5's `trivia_fresh` (which came from the same validation split).
- **SQuAD questions** come from the training split past position 2,000 (the scorers' questions).
  Only the factoid kinds (who, what, when, where, which, how many / much / long), because the
  explanation sets of rounds 4 to 6 took the "why", "how" and "other" ones from that same stretch.
  This is a limit, and it is reported with every SQuAD number: about 6% of SQuAD questions are of
  the explanation kinds, the kinds one threshold served worst.
- **The library** for the looked-up questions is round 8's: English Wikipedia (20231101), 37.6
  million passages, keyword top 50 put in order by keyword and meaning together (part D), three
  passages joined (as for every quiz lookup). The lookups are made by `bench/lookup_many.py` and
  stored; the first three of each store are checked against a live lookup when the store is built.

## The model

Round 9's rule decides. If the 3B model qualifies there, it answers every store of this round,
training stores included: `squad_open_train`, `squad_open`, `trivia_enwiki_train` and the four
above, regenerated under the same names in `artifacts/round10/3b/`. Otherwise the shipped 1.5B
model answers the four new stores, with the same prompts, ten samples at temperature 1, both
self-checks, activations, as every store before. Generation runs under the strict guard (window
4, pause 75, resume 68, stop 86) with the watchdog at 84 C, the GPU's only job.

## The analysis (`bench/round10_proof.py`, written before any of these stores exists, run once)

**The scores, fixed now.** The registered fused score, unchanged (built as round 7's `fresh_pair` builds it), fitted on
training questions only and then frozen:

| fresh set | fitted on | questions |
|---|---|---|
| `squad_open_fresh3` | `squad_open_train` + `squad_open` | 5,000 |
| `nq_enwiki_fresh` | `nq_enwiki_train` + `trivia_enwiki_train` | 2,000 |
| `trivia_enwiki_fresh` | `nq_enwiki_train` + `trivia_enwiki_train` | 2,000 |

The two looked-up sets share one score: both are short questions about the world, looked up the
same way in the same library, and the probe on the activations has always gained from more
training questions (0.665 on 200 in version 1, 0.792 on 2,000 in version 2). **One secondary score**, reported and
never used for a headline: on `nq_enwiki_fresh`, the score fitted on `trivia_enwiki_train` alone,
which has never seen a Natural Questions question.

**Measured on each fresh set.** The error rate if everything were answered; the area under the
ROC curve of the frozen score; then, over 50 partitions (60% calibrating, 40% shown; fallback
search; delta 0.05; seed 0), at promises of 2, 3, 5, 10 and 20%: the mean share answered (a
partition with no certificate answers nothing), the share wrong among the shown answers, in how
many partitions a certificate exists, and in how many the promise is refuted. The 20% promise is
there for H1 below; the headline promises are 2, 3, 5 and 10%.

**Refuted** means what it has meant in every round: in a partition, the shown answers' wrong share
is above the promise, and an exact binomial test says that excess is not chance (p < 0.05;
`experiment.verdict`). With delta 0.05 a certificate is allowed to fail in up to 5% of partitions;
**the promise counts as broken on a set if it is refuted in more than 5 partitions of 50 at any
promise.**

**The certificate as an object.** The certificate the README opens with, for passage questions at
5% (`artifacts/fresh/squad_open_fresh.calib.json`, calibrated on the first fresh test's 7,029
SQuAD validation questions) and its 3% twin (`squad_open_fresh_3pct.calib.json`) are applied unchanged to all 3,000
of `squad_open_fresh3` by `abstain check`: answered, wrong among them, the 95% upper bound, the
verdict. Its questions come from another split of SQuAD (the training split, on which the model is
wrong more often: 15.2% on `squad_open_train` against 9.4% on `squad_open`), so this is a test
under a shift nobody planned for, not the same draw again. There is no shipped certificate for
the looked-up kinds with this library; none is issued before this test.

**H1, registered in round 7 for this test (`artifacts/round7/PROTOCOL.md`).** At promises of 10%
and 20%, the cheap score alone (round 7's `fused_cheap`: the fused score without the ten samples'
signals, fitted on the same training questions) answers no more than 1.0 point less than the full
score, on every kind of question in the fresh test. Measured over the same 50 partitions; H1 holds
only if it holds on all three sets at both promises.

**The judgements** (meaning comparison of the ten samples, passage check) are made on the
processor by the same second model and kept in round 10's caches, which start as a copy of round
8's. Nothing in the analysis may change after the first fresh store is read; if the script fails,
the failure and its fix are written here before it runs again.

## What I expect

From round 8's training stores (out of fold, 600 calibrating) and the first fresh test (passage
questions, 4,217 calibrating), adjusted for these sizes:

| | wrong if all | ROC area | 2% | 3% | 5% | 10% |
|---|---|---|---|---|---|---|
| `squad_open_fresh3` | 12 to 16% | 0.86 to 0.90 | 30 to 55% | 50 to 70% | 70 to 85% | 92 to 100% |
| `trivia_enwiki_fresh` | 30 to 38% | 0.87 to 0.91 | 0 to 5% | 0 to 15% | 15 to 35% | 45 to 60% |
| `nq_enwiki_fresh` | 45 to 60% | 0.83 to 0.88 | 0% | 0 to 3% | 0 to 10% | 10 to 30% |

(Shares answered.) No promise is refuted in more than 2 partitions of 50 anywhere. The shipped 5%
certificate holds on `squad_open_fresh3`, with 3.5 to 5% of its answers wrong and 75 to 85% of
questions answered. H1: holds on the quiz and SQuAD sets, fails on Natural Questions at 10%,
where the score has the fewest right answers to sort; so H1 as registered fails. The secondary NQ
score (never shown an NQ question) answers 2 to 8 points less at 10% than the primary one.

What would count against abstain, written now so it cannot be explained away later: a refuted
rate above 5 partitions in 50 at any promise on any set, or the shipped certificate refuted on
`squad_open_fresh3`.

## Before any result: the model, a test of the script, and judgements made ahead (2026-10-27, 11:28)

- **The model.** Round 9's rule decided at 08:59: the 3B model does not qualify, so the shipped
  1.5B model answers every store of this round, and no training store is regenerated.
- **The analysis script was tested** on retired stores only (`--dry-run`: `squad_explain_fresh`
  and `trivia_lookup_fresh`, 5 partitions, written outside `artifacts/`). The first test stopped
  at its own check: the full score had lost both activation probes. The machine had under 1 GB of
  memory free (four Wikipedia lookups and a generation run beside it), and the fused score was
  treating the out-of-memory error inside the probes' fit as "a signal these questions cannot
  supply". Running out of memory now stops a fit instead (`scorers/fused.py`, with a test); the
  change alters nothing when memory suffices, and rounds 7 and 8 checked that both probes were
  used in every fit they report. Run again with memory free, the test went through every step and the probes were used.
  The script itself is unchanged since its registration.
- **Judgements made ahead.** The meaning comparison and the passage check, which take hours on
  the processor, are made for each finished store by `bench/round10_judge.py` while the card is
  still answering the next one. It fits no score and reads no label; it fills round 10's caches,
  which the proof then reads.
- **The lookups** (`bench/lookup_many.py`, 09:02 to 11:14): every question has 50 candidates and
  a valid order. The text handed over holds an answer for 41.6% of `nq_enwiki_train`, 43.2% of
  `nq_enwiki_fresh` and 77.6% of `trivia_enwiki_fresh` (counted when the stores are built, before
  any answer exists). My expectation for Natural Questions (45 to 60% wrong if all answered) was
  written without this number and is left as it was.

## Outcome (2026-10-27, 20:26; written 20:45)

The proof ran once, from 20:24 to 20:26, after the four stores were judged (18:11 to 20:24). It
stopped at none of its checks. Everything below is copied from `artifacts/round10/proof.json`,
`proof_*.json` and `check_*.json`.

| | wrong if all | ROC area | 2% | 3% | 5% | 10% | 20% |
|---|---|---|---|---|---|---|---|
| `squad_open_fresh3` (3,000) | 14.2% | 0.842 | 0% (0 of 50) | 5.1% (6) | 49.3% (43) | 86.3% (50) | 100.0% (50) |
| `trivia_enwiki_fresh` (2,500) | 33.6% | 0.900 | 3.0% (7) | 5.0% (10) | 33.5% (50) | 55.6% (50) | 74.1% (50) |
| `nq_enwiki_fresh` (3,610) | 68.6% | 0.814 | 0% (0) | 0% (0) | 0% (0) | 0% (0) | 2.8% (24) |

(The share answered, averaged over the 50 partitions; in brackets, in how many of the 50 a
certificate existed. Wrong among the shown answers, where any were shown: SQuAD 3.7 / 3.7 / 8.1 /
14.1% at 3 / 5 / 10 / 20%; quiz 1.7 / 1.7 / 2.7 / 7.9 / 17.1% at 2 to 20%; Natural Questions 14.7%
at 20%.)

**Broken promises: none.** The registered score was refuted in 0 partitions of 50 at every
promise on every set; its cheap twin in 1 of 50, once (SQuAD, 3%). By the first criterion written
above, nothing counts against abstain.

**The shipped certificate: refuted.** Applied unchanged to the 3,000 questions of
`squad_open_fresh3`, the 5% certificate answered 2,539 (84.6%), 193 of them wrong: 7.60%, 95% upper
bound 8.52%. Its 3% twin answered 2,247 (74.9%), 124 wrong: 5.52%, upper bound 6.38%. Both
refuted. By the second criterion written above, **this counts against abstain**, and it is reported
as that.

**H1 holds.** The cheap score alone answers at most 0.97 points less than the full score (SQuAD
at 10%); on the quiz 0.28 and 0.13 points, on Natural Questions 0 and −0.56 (it answers more).
On Natural Questions at 10% it holds because neither score answers anything there.

**The secondary score** (fitted on the quiz questions alone) has ROC area 0.812 on Natural
Questions against 0.814, answers nothing at 10% (as the primary does) and 2.0% at 20% against 2.8%.

### Each expectation, judged

| expected | measured | |
|---|---|---|
| SQuAD: 12 to 16% wrong if all | 14.2% | right |
| SQuAD: ROC area 0.86 to 0.90 | 0.842 | wrong |
| SQuAD: answered 30–55 / 50–70 / 70–85 / 92–100% at 2 / 3 / 5 / 10% | 0 / 5.1 / 49.3 / 86.3% | wrong, all four, far below |
| quiz: 30 to 38% wrong, ROC area 0.87 to 0.91 | 33.6%, 0.900 | right |
| quiz: answered 0–5 / 0–15 / 15–35 / 45–60% | 3.0 / 5.0 / 33.5 / 55.6% | right, all four |
| Natural Questions: 45 to 60% wrong, ROC area 0.83 to 0.88 | 68.6%, 0.814 | wrong |
| Natural Questions: answered 0 / 0–3 / 0–10 / 10–30% | 0 / 0 / 0 / 0% | right at 2, 3 and 5%; wrong at 10% |
| no promise refuted in more than 2 partitions of 50 | at most 1 (cheap twin), 0 for the score | right |
| the shipped 5% certificate holds, 3.5 to 5% wrong, 75 to 85% answered | refuted: 7.6% wrong, 84.6% answered | wrong |
| H1 fails, on Natural Questions at 10% | H1 holds | wrong |
| the secondary NQ score answers 2 to 8 points less at 10% | both answer nothing at 10% | wrong |

On Natural Questions the lookup is what fails: of the 1,560 questions whose handed-over text holds
an answer the model gets 37.3% wrong; of the 2,050 whose text does not, 92.3%. abstain then
refuses nearly everything under every promise, which is the right thing for it to do.

### After the outcome: why the certificate was refuted (exploratory, `bench/round10_references.py`)

Written after the outcome above and changing none of it. The protocol noted that these SQuAD
questions come from the training split, where the model is wrong more often, and called it a shift
nobody planned for. The likely reason is the answer key. A validation question in SQuAD lists
several accepted answers (the certificate's 7,029 average 1.7 distinct ones; 3,717 list more than
one); a training question lists exactly one. A right answer worded unlike that one is graded
wrong, and nothing the model does can show it.

The test: the certificate's own 7,029 calibration questions, with the same answers, the same
score and the same threshold, graded again with only their first listed answer, and checked by
`abstain check` unchanged (`artifacts/round10/references/`):

| the certificate's own questions | wrong if all | 5% certificate | 3% certificate | ROC area of its score |
|---|---|---|---|---|
| graded with every listed answer | 9.7% | 83.9% answered, 3.97% wrong: held | 74.2%, 2.47%: held | 0.883 |
| graded with the first listed answer only | 14.7% | 83.9% answered, 7.85% wrong: refuted | 74.2%, 5.94%: refuted | 0.842 |
| `squad_open_fresh3`, one listed answer each | 14.2% | 84.6% answered, 7.60% wrong: refuted | 74.9%, 5.52%: refuted | 0.842 |

The first row gives back the certificate's own numbers exactly (5,895 answered, 234 wrong). Grading
with one answer alone reproduces, on questions the certificate was calibrated on, the error rate,
the refutation and the ROC area seen on the new questions. So the failure does not need harder
questions or a score that stopped working: "wrong" was measured against a stricter key than the
one the certificate was calibrated under, and that alone accounts for what was seen. That is still a broken
promise for anyone grading that way, and it is the lesson: **a certificate is a promise about a
grading rule as well as about the questions**, and it should say which. Some of the 7.6% are
probably right answers worded differently; how many was not measured.

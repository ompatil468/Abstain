# Round 7: the cheap path

Written 2026-10-27, at 00:12. Nothing of this round has been run. The plan it belongs to
is `ROADMAP.md` (week 1).

## Why there is a round 7

Every question today costs the same: a greedy answer with its hidden state, ten samples,
two self-check questions (one listing the samples), a meaning comparison of the samples
and a check of the answer against the passage. Most questions are not close calls. If
the signals that cost least already say "clearly right" or "clearly wrong", the rest is
spent for nothing. Round 7 asks how much of that cost can be skipped without weakening
any promise.

Reading the code before measuring anything (`generators/hf.py`, `pipeline.py`) changed
the question. The ten samples are decoded in the same passes as the greedy answer, and a
pass costs about the same on this laptop whatever its size, so skipping the samples may
save little. The passage, on the other hand, is read three times: once to answer and once
in each self-check. So part A measures before part B designs.

## Part A: where the time goes (a measurement)

`bench/profile_cost.py`, once. The first 120 questions of two training stores
(`squad_open_train`: a passage handed over; `trivia_lookup_train`: three looked-up
passages), in chunks of 24, each stage timed alone between CUDA synchronisations, never
across a cooldown: greedy answer alone; greedy answer plus ten samples; plain self-check;
informed self-check; and, on the CPU for the first 48 questions, the meaning comparison
of the ten samples plus the passage check. Prompts are the stored ones. Heat: pause at
75 C, resume at 68 C, stop at 86 C, the watchdog at 84 C. Output:
`artifacts/round7/profile_cost.json` and `.out`.

Nothing in part A is graded, and no fresh question is touched. Its numbers decide which
stages part B tries to skip; they are not results.

What I expect, written before running it: the greedy answer alone costs at least half of
the answer-plus-samples stage; the two self-checks together cost more than the answer
stage; the CPU meaning comparison costs more per question than everything on the GPU.

## Part B: deciding early (registered after part A, before it runs)

Registered 2026-10-27 at 00:18, after reading part A's first 144 timed questions (all
120 passage questions, 24 quiz ones) and before any line of part B has run.

**What part A said so far.** Per question, passage given: answer alone 0.33 s, answer
plus ten samples 0.53 s, plain self-check 0.07 s, informed self-check 0.08 s, meaning
comparison and passage check on the CPU 0.84 s. Quiz questions with three passages:
0.37, 0.87, 0.13, 0.14 and 1.40 s. Two of my three written expectations were wrong: the
self-checks are cheap, and the samples cost more than I guessed on long prompts. The CPU
meaning comparison is the largest single cost, as expected.

**The two scores.** *Full* is the registered fused score, unchanged. *Cheap* is a fused
score over only the signals that need no samples (`CHEAP_SIGNALS` in
`src/abstain/scorers/cascade.py`): the answer's own likelihood (four forms), its length,
whether it is a phrase of the passage, the two lookup signals where a lookup was made,
the plain self-check, the passage check (both directions) and the hidden-state probe.
Both are fitted on the same training stores each earlier headline used.

**The cascade.** The cheap score where it is at or below `low` or at or above `high`, the
full score in between. The cut points are chosen on training questions only: five-fold
out-of-fold cheap and full scores for every training question; a grid of `low` at the
0, 5, ..., 60% quantiles of the cheap score and `high` at 40, 45, ..., 100%; the band that
sends the fewest training questions to the full score while losing at most 1.0 point of
hindsight coverage against the full score at each of 2, 3, 5 and 10%. No evaluation
question is used to choose anything.

**The test.** `bench/round7_cascade.py`, once, on the five evaluation sets of the earlier
rounds (`squad_open_fresh`, `sciq_open_fresh`, `squad_lookup_fresh`, `sciq_lookup_fresh`,
`trivia_lookup_fresh`) with their registered training stores: full, cheap and cascade
certified over the same 50 partitions, 60% calibrating, fallback search, delta 0.05, at
2, 3, 5, 10 and 20%. Every meaning comparison and passage check comes from the earlier
rounds' caches, merged; a missing one stops the run. The why/how set is left out: its
labels were changed by two readers and its scores were fitted with them; it will be in
the week-4 fresh test.

**The quality gate, fixed now.** The cascade ships if, on every one of the five sets and
at every promise where the full score certifies in at least 45 of 50 partitions, it
answers no more than 1.0 point less than the full score and is refuted in at most one
partition more. Separately, the cheap score alone is reported against the same gate: where
it passes, that kind of question needs no samples at all.

**What I expect.** The cheap score alone loses 1 to 3 points at 5% on passage questions
and more at 2%, and more on looked-up questions, where sample agreement carries more. The
cascade sends 25 to 50% of questions to the full score and passes the gate on at least
four of the five sets. If it passes, the cost per question falls by roughly half to two
thirds, most of it the CPU meaning comparison that is no longer run for most questions.

## Part B: outcome (2026-10-27, 00:34)

Run once on all five sets (`artifacts/round7/cascade_<set>.json`, `cascade.out`), judged by
`bench/round7_gate.py cascade` (`gate_cascade.json`). Every number of the full score matches
the earlier rounds' registered results (passage questions 84.6 / 72.8 / 60.7% at 5 / 3 / 2%;
quiz questions 42.5% at 5%), so the simulation reproduces what shipped.

**The cascade fails the gate on four sets of five**; it passes only on quiz questions. The
losses are at the strictest promise each set certifies: passage questions at 2% (58.5% against
60.7%), science with a passage at 5% (86.0 against 87.9), passage-removed at 5% (41.7 against
43.1), science looked up at 5% (63.7 against 67.0). The band chosen on 800 to 5,000 training
questions did not carry over. It sent 20 to 49% of questions on to the full score.

**The cheap score alone passes on no set.** It loses 1.3 to 8.9 points at the strictest
promise of every set (passage questions: 51.8% against 60.7% at 2%, 68.3 against 72.8 at 3%).
So the ten samples and their meaning comparison are not wasted: they are what the strict
promises are made of. Two of my three written expectations held (the cheap score loses most
at the strictest promise; the cascade sent 20 to 49% on); the third, that the cascade would
pass on four sets, did not.

**Seen after the fact, not a result:** at promises of 10% and 20% the cheap score alone is
within 1.0 point of the full score on all five sets. Because I noticed it in these results,
it is recorded as hypothesis H1 for the week-4 fresh test, not claimed here.

## Part C: early decisions that know the promise (registered 2026-10-27, 00:34, after part B's outcome)

A second attempt, designed after seeing where part B lost: at the strict end, where the
threshold sits among the most confident questions, so a band fixed for every promise at once
puts the cheap score's mistakes exactly where they cost most. Reported after part B, not
instead of it.

**The rule, per evaluation set and per promise a.** From five-fold out-of-fold cheap and full
scores on the training questions (the same folds as part B): `t` is the hindsight threshold
of the full score at risk a on those questions (the largest set whose error is at most a);
`D` is "the full score would answer" (full <= t). Early accept below the largest cheap cut
where at most 0.25% of training questions are accepted early although `D` would refuse
them; early reject above the smallest cheap cut where at most 0.25% are refused early
although `D` would answer them. In between, the full score. The early-accepted are ranked
before everything (cheap score minus 2) and the early-refused after everything (cheap score
plus 2), so the two scores' scales are never compared. If no cut meets a condition, that
side makes no early decisions. A certificate is calibrated on the result as on any score.

**The test and the gate.** As part B (`bench/round7_guarded.py`, once, same five sets,
partitions, promises and gate), each promise with its own early-decision cuts. The share
of evaluation questions sent on to the full score is reported per promise: that is the cost.

**What I expect.** Passes the gate on at least four sets. At 5% it sends 40 to 70% of
passage questions and 30 to 60% of looked-up questions on to the full score, so it saves
less than part B promised, and most where it matters most: looked-up questions, which cost
2.9 s each.

## Hypotheses for the week-4 fresh test (registered 2026-10-27, 00:34)

- **H1.** At promises of 10% and 20%, the cheap score alone answers no more than 1.0 point
  less than the full score, on every kind of question in the fresh test.

## Part C: outcome (2026-10-27, 00:45)

Run once on all five sets (`artifacts/round7/guarded_<set>.json`, `guarded.out`), judged by
`bench/round7_gate.py guarded` (`gate_guarded.json`). The full score's numbers again match
the registered results.

**Early decisions fail the gate on four sets of five**; they pass only on science questions
with a looked-up passage, where at 5% they send 20% of questions on to the full score and
answer 66.8% against 67.0%. Elsewhere the loss is at the strictest promise each set
certifies: passage questions 54.4% against 60.7% at 2% and 70.0 against 72.8 at 3% (while
sending 46% and 42% on), science with a passage 84.7 against 87.9 at 5%, passage-removed 41.9
against 43.1 at 5%, quiz questions 40.8 against 42.5 at 5%. The share sent on matched the
training estimate within a few points on every set, so the cuts carried over; what did not
hold is the idea that 0.25% of disagreements is small. An early accept is ranked above every
other answer, so each wrong one sits where no threshold can remove it, and at a 2% promise
with 60% coverage a quarter of a percent of all questions is a fifth of the error budget.

My written expectation (passes on at least four sets) was wrong a second time.

**What round 7 concludes.** On this model and these questions, no rule tried here lets the
cheap signals stand in for the samples at the strict promises, which are the ones this project
exists for. Two attempts were registered and both are reported; no third variant is tried on
these evaluation sets, because each further try would be a choice made on them. The samples
stay. What remains open is to make the full score itself cheaper without changing it (part D),
and H1, which the week-4 fresh test decides.

## Part D: the same judgements, faster (added after part C; recorded 2026-10-27, 00:58)

Not registered in this file before it ran: its one rule was written into the docstring of
`bench/profile_nli_exact.py` before the script first ran, and is copied here. A variant counts
only if it judges exactly as today: the same entailment label for every pair, and passage-check
probabilities within 1e-4. Measured on the pairs the meaning comparison and the passage check
ask for the first 48 training questions of `squad_open_train` and `trivia_lookup_train`
(268 and 586 pairs, 48 checks each); no evaluation question.

**Outcome** (`artifacts/round7/profile_nli_exact.json`). Judging the pairs shortest first, in
the same batches of 32 and 16 at the processor's default of 8 threads, takes 0.377 s per
question in place of 0.445 with a passage given (15% less) and 0.990 in place of 1.228 with three
looked-up passages (19% less). Every label is the same; the largest probability change is 1e-6.
Sixteen threads would save a few points more (17% and 26%), but they are the processor's second
hardware threads, which the graphics card's driver also needs while generating, so the default
stays. Kept: `NLIEntailment` now judges shortest first. No certificate changes, because no
judgement does.

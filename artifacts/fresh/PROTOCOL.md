# The fresh test: rules fixed before looking

Written 2026-10-10 17:10, while the fresh questions were still being generated
(96 of 7,029 passage questions done) and before any fresh record had been read,
scored or graded by anything but the generator. Not to be edited afterwards
except by appending a dated section called "Deviations".

## Why this exists

Version 2 was measured on 3,000 passage questions. Those results were then
studied: which answers were refused, which "why" questions went wrong, how much
calibration data would have helped, whether cleaner training labels would have
helped. Anything changed after that study has in effect been tuned on those
3,000 questions, so they can no longer say whether a change is a real
improvement. From here on they are development data, and the improvement is
measured once on questions that had never been through the model.

## What stays exactly as in version 2

Model (Qwen2.5-1.5B-Instruct), prompts, 10 samples at temperature 1.0, answer
extraction, the grader, the `fused` scorer's members and settings, the
`fallback` threshold search, 95% confidence (delta 0.05), a 60/40
calibration/test split repeated over 50 random splits with the same seeds.
No new signal, no new feature, no change to how an answer is judged right.

## What changes

1. **More calibration data.** The fresh evaluation sets are larger, so 60% of
   them is a larger calibration set.
2. **More and cleaner training data for the fused score.** It is now fitted on
   the old training questions *plus* the old evaluation questions, which are
   retired from evaluation.

These two were chosen from experiments on the development data only
(`scratchpad/levers.py`, numbers in FAILURES.md): calibration size and training
labels moved the strict-promise numbers; training-set size beyond 1,000 and
question-type features did not.

## Data

| set | questions | where it comes from | used for |
|---|---|---|---|
| `squad_open_fresh` | 7,029 | SQuAD validation, seed-0 shuffle, positions 3000-4000 and 4500-end | evaluation, with passage |
| `sciq_fresh` | 4,000 | SciQ test split (998) + training-split positions 1500 onward (3,002) | evaluation, science, no passage |
| `sciq_open_fresh` | 883 | SciQ test split, questions that ship with a passage | evaluation, science with passage |
| `squad_closed_fresh` | 2,000 | first 2,000 of `squad_open_fresh`, passage withheld | evaluation, passage removed |
| `squad_closed_train` | 1,500 | SQuAD training split, passage withheld | fitting only |

Excluded from every fresh set: the 3,000 version-2 evaluation questions, the 500
questions the prompt wording was chosen on (positions 4000-4500), every SciQ
question already evaluated or fitted on, and any question whose text repeats one
of those.

## Scorers

| evaluated on | `fused` is fitted on |
|---|---|
| `squad_open_fresh` | `squad_open_train` (2,000) + `squad_open` (3,000) |
| `sciq_fresh` | `sciq_train` (1,500) + `sciq` (1,000) |
| `sciq_open_fresh` | `sciq_open_train` (1,000) + `sciq_open` (887) |
| `squad_closed_fresh` | see below |

Passage removed: two candidates, (a) `squad_closed_train` alone and
(b) `squad_closed_train` + `sciq_train` + `sciq`. Whichever has the higher AUROC
on the old `squad_closed` (400 questions, development data) is used, refitted
with those 400 added. The choice is made without the fresh set.

## What is run, once

| set | error-rate promises |
|---|---|
| `squad_open_fresh` | 2%, 3%, 5%, 7.5% |
| `sciq_open_fresh` | 3%, 5% |
| `sciq_fresh` | 20%, 30%, 40% |
| `squad_closed_fresh` | 30%, 40%, 50% |

For each: share of held-out questions answered, error rate among the answered,
share of splits in which a certificate could be issued, share of splits in which
the held-out error rate refutes the promise, AUROC, the hindsight ceiling. Two
figures are added to every report and always shown together:

- **wrong answers blocked**: of the held-out questions the model gets wrong, the
  share the wrapper refuses;
- **right answers kept**: of the held-out questions the model gets right, the
  share the wrapper still answers.

A split with no certificate refuses everything: 100% blocked, 0% kept.

Also run once:

- **Replication of the shipped version-2 certificate.** The saved certificate and
  scorer file (`artifacts/squad_open.calib.json`, `squad_open.scorer.npz`,
  threshold 0.6786, promise 5%) applied unchanged to all 7,029 fresh passage
  questions: answered share and error rate among the answered. This is the one
  number that tests the certificate itself on data it has never seen.
- **Version 2's scorer on the fresh set** (fused fitted on `squad_open_train`
  only), same promises, so the gain from the new training data is separated from
  the gain from the larger calibration set.
- **Question types** on `squad_open_fresh` at a 5% promise: answered share and
  error rate per type under one threshold, as in version 2; and under a
  two-group policy fixed here: "explanation" questions (types `why`, `how`,
  `other`) get their own threshold and certificate, all other types share one,
  the confidence budget split evenly between the two.
- **Drift**: the 5% certificate from `squad_open_fresh` applied to `sciq_fresh`.
- **The new shipped certificate**: 5% promise, calibrated on all of
  `squad_open_fresh`.

## How it will be reported

Every number as it comes out, in `artifacts/fresh/`, including any that got
worse than version 2. Version 2's numbers stay in the write-up beside the new
ones, labelled as measured on what is now development data. If a step fails for
a technical reason it is fixed and rerun; if it gives a disappointing number it
is not rerun with different settings.

## What I expect (so that surprises are visible)

From the development experiments: 3% promise around 55-65% answered (was
39.2%), 2% promise around 25-40% (was 8.8%), 5% promise around 80% (was 78.5%),
science without a passage at a 20% promise around 25-30% (was 20.4%). "Why"
questions: unknown, the old figure rested on 40 questions. Passage removed: I
expect little or nothing to certify even at 50%; the model is wrong on about 87%
of those and the honest output there is refusal.

## Deviations and additions

### 2026-10-10, after the passage steps had run

**Order.** The plan was to run everything after all generation had finished. The
laptop ran warm and generation took longer than expected, so generation was paused
once the 7,029 passage questions were complete, the ten passage steps were run,
and generation of the other four sets was resumed. Each step still ran once.

**Extra looks, not in the plan** (`bench/explore_fresh.py`; every file it writes
has `explore` in its name, and none replaces a planned result):

1. *The same runs with 1,800 calibration questions* (what version 2 had), for
   version 2's score and for the new one. Reason: to separate "more calibration
   data" from "different questions".
2. *The explanation-question group at 7.5% and 10%.* Reason: it could not be given
   its own 5% certificate, and the planned result does not say what it can afford.
3. *Article overlap.* Reason: noticed only after the run that the new score is
   fitted on older questions about the same 48 articles the fresh questions come
   from. A certificate is valid either way, but the score could look sharper here
   than on a new article.
4. *Sample-to-sample spread, and the old set against the fresh one.* Reason: the
   first extra look showed version 2's own score doing far better on the fresh
   questions than on version 2's 3,000, with the calibration size held equal. That
   needed explaining before any of the improvement could be credited to a change.

**What I expected against what came out** (passage questions): 3% promise 55-65%
expected, 72.8% measured; 2% promise 25-40% expected, 60.7% measured; 5% promise
about 80% expected, 84.6% measured. The surprise is explained by look 4, not by
the method: most of the distance from version 2's figures is the question sample.

### 2026-10-10, 22:03, before any science or passage-removed result existed

**A crash, and the order again.** Generation stopped one dataset early. The script
that writes the generator's progress file was refused by Windows while the status
page was reading that file, and the error ended the run just as the last set
(2,000 questions with the passage removed) was about to start. No record was
lost: 13,412 of the 15,412 fresh questions were already on disk, complete, and
the store is append-only. The progress write now retries and can no longer stop a
run (`tests/test_generation_status.py`).

Because the graphics card was free at that moment, the science steps and the
changed-traffic step run now, and the last set is generated after them, followed
by the passage-removed steps. Nothing about any step changes, and each still runs
once.

### 2026-10-11, after the science and changed-traffic steps had run

**One more extra look, not in the plan** (`bench/explore_fresh.py`, files with
`explore` in the name):

5. *The science result taken apart.* At a 20% promise the no-passage science
   setting answered 39.9% of questions where version 2 reported 20.4%. Before
   crediting that to anything, the same separation as look 1: version 2's score
   (fitted on 1,500 questions) on the fresh questions with 600 calibration
   questions, as version 2 had (24.4%), and with the 2,400 the fresh set allows
   (39.9%); and the new score with 600 (27.2%). So the sample is worth about four
   points, the refitted score nothing once calibration is large, and the rest is
   calibration data.

**What I expected against what came out** (science, no passage): 25-30% at a 20%
promise expected, 39.9% measured (58.9% at 30%, 76.6% at 40%). The development
experiment that produced the expectation had at most 800 calibration questions to
try, and look 5 shows the gain keeps coming well past that. Science
with a passage: 87.9% at 5%; a 3% certificate in 8 partitions of 50, which is
worse than version 2's 17 of 50 and is recorded as such. Changed traffic: the 5%
certificate delivered 30.4% wrong on science questions (version 2: 28.9%).

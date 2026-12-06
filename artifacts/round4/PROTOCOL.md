# Round 4: the three numbers the fresh test left small

Written 2026-10-11, at 01:50, while the first of the two new question sets was
being generated and before any of its answers had been scored, and before the
tripwire below had been run on any data.

## Why there is a round 4

The fresh test (`artifacts/fresh/PROTOCOL.md`) left four numbers small:

1. Science questions with a passage: a 3% promise could be issued in 8 partitions
   of 50. Only 883 such questions existed in the part of SciQ that test used.
2. "How", "why" and "other" questions: wrong more often than the 5% promise under
   one shared threshold (6.9% for "how"), and the 407 of them were too few to give
   the group its own certificate.
3. Changed traffic: the 5% certificate delivered 30.4% wrong on science questions.
4. Passage removed: the model is wrong on 87% of those questions and nothing
   useful could be promised.

The first two are short of data, not of method. The third is a limit of the
mathematics, and the question is whether the system around the mathematics can
notice. The fourth is a fact about the model, and this round does nothing about
it except say so.

## What is the same

The model, the prompts, the grader, the ten samples, the members of the fused
score, the threshold search (`fallback`), delta 0.05, 60% calibration and 40%
test over 50 random partitions. Nothing here is tuned on a question from a set
whose name contains `fresh`.

## Part A: more science questions with a passage

**Data.** `sciq_open_fresh2`: 4,000 questions from SciQ's training shuffle at
positions 4,505 and later, each with its supporting passage. Positions before
that were used by the scorers' training questions (0 to 1,500) and by the first
fresh test's no-passage science questions (1,500 to 4,504). No question text in
it repeats one from the validation split, the test split or those positions
(checked before generation: 0 repeats, 0 duplicates).

**Score.** Fused, fitted on every science-with-passage question already retired:
`sciq_open_train` (1,000), `sciq_open` (887) and `sciq_open_fresh` (883).

**Steps, each once.** Promises of 5%, 3% and 2%. And, planned this time rather
than added afterwards, the control that separates data from luck: the same score
with 529 calibration questions, which is what the 883 gave.

**Reported.** For each promise: share of partitions with a certificate, share
answered, held-out error, partitions contradicted, wrong answers blocked, right
answers kept, the hindsight ceiling.

**Expected.** A 3% certificate in every partition, answering 60 to 75%. A 2%
certificate in most partitions, answering 40 to 60%. With 529 calibration
questions, about what the 883 gave: a 3% certificate in a minority of partitions.

## Part B: a certificate of their own for explanation questions

**Group.** "Explanation" is why + how + other, the grouping fixed in the fresh
test before its group results were seen. It is not changed here, although the
training split's "other" questions look noisy.

**Data.** `squad_explain_fresh`: the first 3,000 explanation questions in SQuAD's
training shuffle at positions 2,000 and later, with their passages (1,436 how,
898 other, 666 why). Positions before 2,000 were the scorers' training questions.

**A handicap, stated in advance.** SQuAD's training split has one reference
answer per question where the validation split has several, so the grader marks
more right answers wrong there (on the retired sets, explanation questions are
graded wrong 29% of the time in the training split against 14% and 20% in the two
validation sets). That makes a certificate harder to get here, not easier, and it
means the error rates reported for this set are overstated by an amount I cannot
measure.

**Score.** The fresh test's fused score, unchanged: fitted on `squad_open_train`
and `squad_open` (5,000 questions).

**Steps, each once.**
1. The explanation set at promises of 5%, 7.5% and 10%.
2. A certificate at 5% (or, if 5% cannot be certified on the whole set, at the
   strictest of 7.5% and 10% that can), calibrated on all 3,000.
3. That certificate, unchanged, applied to the 407 explanation questions of the
   fresh test, which come from the other split and have several reference
   answers. They were analysed in the fresh test but have never been used to fit
   or calibrate anything.

**Reported.** As in part A, plus the check in step 3: answered, wrong, and
whether the promise held.

**Expected.** I do not know. A 5% certificate in most partitions answering 25 to
45% of explanation questions is my guess; "cannot be certified at 5%" would not
surprise me, because of the handicap.

## Part C: a tripwire for changed traffic

**What it is.** The certificate never promised anything about traffic unlike its
calibration questions. The tripwire checks one kind of unlikeness without needing
to know which answers are right: it collects the uncertainty scores of incoming
questions (answered or not) in blocks, compares each full block with the
calibration scores by a two-sample Kolmogorov-Smirnov test, and if the p-value is
below a set level it trips. Once tripped, every question is refused until someone
recalibrates. It cannot see a change that leaves the scores looking the same.

**Settings, chosen on old data only.** Candidates: block of 50, 100 or 200
questions; alarm level 0.001 or 0.0001. On version 2's retired data (its passage
questions followed by its science questions; its own score; 50 random partitions,
order shuffled within each phase):

- a candidate is admissible if it raises no false alarm on the unshifted stream
  (the 1,200 held-out passage questions alone) in at least 49 of the 50
  partitions;
- among admissible candidates, take the one that lets the fewest wrong answers
  through after the shift, on average; ties go to the larger block.

The choice is written to `artifacts/round4/tripwire_choice.json` before the
tripwire touches a fresh question.

**Then, once, on the fresh sets** (the fresh test's score; 50 random partitions
of the 7,029 passage questions; threshold and reference scores from the 4,217
calibration questions; the stream is the 2,812 held-out passage questions and
then the other set):

1. passage, then science without a passage (4,000): the case that delivered 30.4%;
2. passage only: every trip is a false alarm;
3. passage, then passage removed (2,000);
4. passage, then science with a passage (883), where it is not obvious that the
   certificate breaks at all.

**Reported.** How often it trips and how many questions after the change; wrong
answers let through after the change; the error rate among all answers given
over the whole stream, against the 5% promised; false alarms; and for stream 4,
the frozen certificate's own error rate, so that a trip there can be called a
true or a false alarm.

**Expected.** On stream 1, a trip within two blocks of the change in nearly every
partition, and an error rate over the whole stream at or under 5%, because a few
dozen wrong answers are diluted by two thousand right ones. That last figure will
look better than it is: it depends on how long the system ran before the change.
The number that does not depend on that is the count of wrong answers let
through, and it will be reported beside it.

## What this round does not attempt

Passage removed. The model is right on 252 of those 2,000 questions. There is no
set of answers there to certify, and no amount of calibration data or scoring
changes that. The wrapper's job in that setting is to refuse, and the fresh test
already shows it does: at a 30% promise it refuses everything, and at 50% it
blocks 99% of the wrong answers.

## Deviations and additions

**2026-10-11, 02:15. Part C ran as written; what came of it, against what was
expected.** Files: `tripwire_choice.json`, `tripwire_fresh.json`, `tripwire.log`.

The rule chose a block of 50 questions and an alarm level of 0.001. On the old
data that let 8.7 wrong answers through after the change, on average, against
150.5 without a tripwire, with a false alarm in 1 quiet stream of 50.

On the fresh streams, once:

| the stream | trips | wrong answers after the change, frozen certificate | with the tripwire | questions after the change until it tripped |
|---|---|---|---|---|
| passage only | 5 of 50, all false alarms | - | - | - |
| then science, no passage | 50 of 50 | 813.4 (31.8% of 2,561 answers) | 15.9 (worst partition 35) | median 88, most 188 |
| then passage removed | 50 of 50 | 188.0 (62.0% of 303 answers) | 3.0 (worst 7) | 38 in every partition |
| then science with a passage | 50 of 50 | 36.5 (4.4% of 827 answers) | 2.8 (worst 9) | median 88, most 188 |

Expected: a trip within two blocks of the change in nearly every partition. It
tripped in all 45 partitions that were still running when the change came, at
the second block in the median partition and at the fourth in the slowest.
Expected: an error rate over the whole stream at or under 5%. On the science
stream it was 4.8% on average (18.5% without the tripwire) and 6.6% in the worst
partition, so not in every one.

Three things I did not foresee when writing the rule, none of which changed
what was run:

1. *False alarms scale with the length of the stream.* The rule tested
   admissibility on a quiet stream of 1,200 questions. The fresh quiet stream is
   2,812 questions, 56 blocks each with its own chance of an alarm, and it gave 5
   false alarms in 50 runs, not 1. A false alarm stops a working system: averaged over the 50
   partitions the guarded system answers 2,283 of the passage questions where
   the frozen one answers 2,380.
2. *The averages above include those 5 partitions.* A system that has already
   stopped lets nothing through, so the 5 false-alarm partitions contribute zero
   wrong answers after the change. Over the 45 partitions that were running when
   the change came the mean is 15.9 x 50 / 45 = 17.6 on the science stream.
3. *On the choice data the change fell exactly on a block boundary* (1,200 is 24
   blocks of 50), which flatters every candidate and which no real change would
   do. On the fresh streams it falls 12 questions into a block, which is why the
   first trip comes 38 questions after the change.

And one thing the table shows that should not be read as a success: on science
questions with a passage the frozen certificate was holding (4.4% against a 5%
promise) and the tripwire stopped it anyway. It reacts to scores that look
different, not to answers that are wrong.

What the tripwire does not do: the answers given between the change and the
trip are as bad as they ever were (31.9% wrong on the science stream). It limits
how many there are.

**2026-10-11, 02:40. Two additions, written before either was run: parts D and E.**

Why. The owner, reading the status page, asked why the project concentrates on
science questions. It does not: the main test is 7,029 general questions about 48
encyclopedia articles. But the question found two real gaps. Every result is for
one kind of question at a time, with a score fitted for that kind, so nothing
says what one system does when the kinds are mixed. And answering *from memory*
has only been tested on a school science quiz; the from-memory prompt's three
worked examples are themselves science questions. Neither addition changes
parts A, B or C. When this was written none of part A's or B's answers had been
scored, no TriviaQA question had been through the model, and the pooled score of
part D had never been fitted.

### Part D: one score and one certificate for mixed questions

**Score.** Fused, same members, fitted once on every retired question of every
kind: `squad_open_train` (2,000), `squad_open` (3,000), `sciq_train` (1,500),
`sciq` (1,000), `sciq_open_train` (1,000), `sciq_open` (887),
`squad_closed_train` (1,500) and `squad_closed` (400). 11,287 questions, none
from a set whose name contains `fresh`.

**Questions.** The fresh test's questions, pooled, each kind once and no
question twice: the 7,029 general questions with a passage, the 883 science
questions with a passage, and the science questions from memory that are not the
same questions as those 883 (the ones drawn from SciQ's training split; about
3,000). The passage-removed set is left out of the pool, because it is 2,000 of
the general questions again with their passage withheld. These questions have
each been analysed before, one kind at a time, in the fresh test. They have never
been scored by a pooled score or calibrated together. So this part is new as an
experiment, not as a sample, and it is labelled that way wherever it is quoted.

**Steps, each once.** (1) The pool at promises of 5% and 10%, 50 partitions.
(2) The same, broken down by kind under the one threshold: share answered and
error among answers, for each kind. (3) A threshold for each of two groups that
can be told apart when a question arrives, "has a passage" and "has none". (4)
The 5% certificate from the whole pool, applied unchanged to the 2,000
passage-removed questions, as a check on questions the model mostly cannot
answer.

**Expected.** The overall promise holds. Under the one threshold nearly all the
answers are to passage questions, and the from-memory answers are wrong more
often than the promise, hidden by the average: I expect 10% to 25% wrong among
them at the 5% promise. Per-group thresholds fix that by refusing nearly every
from-memory question at 5%. On passage questions the pooled score answers a few
points less than the specialist's 84.6%. On the passage-removed questions the
certificate answers under 3% of them.

**What it cannot show.** The mixture is whatever the fresh sets contain (about
64% general with a passage, 8% science with a passage, 28% science from memory).
A different mixture gives different overall numbers; the per-kind rows are the
ones that carry over.

### Part E: general knowledge from memory

**Data.** TriviaQA (`mandarjoshi/trivia_qa`, configuration `rc.nocontext`),
which is quiz questions on every subject, each with a list of accepted answers.
`trivia_train`: the first 1,000 questions of the shuffled training split, to fit
the score. `trivia_fresh`: the first 2,500 of the shuffled validation split.
Same shuffle seed and the same de-duplication as every other set. No TriviaQA
question has been seen by the model or by me beyond the one example the download
check printed (question `tc_1` of the training split, which is excluded).

**Prompt.** The from-memory prompt, with its three worked examples replaced by
three general ones, fixed here and not compared with anything: "Who wrote the
play Romeo and Juliet?" / "William Shakespeare"; "What is the capital of
Australia?" / "Canberra"; "In which year did the Second World War end?" /
"1945". The system line is unchanged. This is the one place in the round where a
prompt differs from the earlier rounds, and the reason is the one above: three
science examples are a science-quiz prompt. The science sets keep their prompt.

**Grading.** The grader, unchanged, against the question's accepted answers
(TriviaQA's answer and its aliases).

**Score.** Fused, fitted on `trivia_train` only.

**Steps, each once.** Promises of 10%, 20%, 30% and 40%, the same four the
science-from-memory setting was reported at. Then the science-from-memory score
and its 20% certificate (fresh test), applied unchanged to these questions: does
a from-memory certificate carry from one subject to another?

**Reported.** As in part A, and the share the model gets wrong unguarded.

**Expected.** I do not know how much general knowledge a model this small has;
my guess is that it is wrong on 55% to 70% of these questions, which would make
this setting harder than the science quiz (49% wrong). If so: nothing at 10%,
and at 20% between 5% and 25% of questions answered. The carried-over science
certificate I expect to break its 20% promise.

**2026-10-11, 03:20. Part D ran as written (02:44 to 03:15, one CPU thread, on
cached judgements); outcomes against expectations.** Files: `mixed_fresh*`,
`check_mixed_fresh_on_squad_closed_fresh.json`.

The pool came to 10,914 questions (7,029 general with a passage, 883 science
with a passage, 3,002 science from memory), 20.4% wrong unguarded.

- *Expected: the overall promise holds.* It did: at 5% a certificate in 50 of 50
  partitions, 65.6% answered, 4.2% wrong, none contradicted; at 10%, 80.7%
  answered, 8.6% wrong.
- *Expected: from-memory answers 10% to 25% wrong under the one threshold at 5%.*
  11.0%, on 21.5% of those questions answered. At the 10% promise, 20.2%.
- *Expected: per-group thresholds refuse nearly every from-memory question at
  5%.* All of them: no 5% certificate in any partition (at 10%, in 3 of 50).
- *Expected: on passage questions a few points less than the specialist's
  84.6%.* 81.0% under the single threshold; 84.2% once passage questions have a
  threshold of their own.
- *Expected: under 3% of passage-removed questions answered.* 19 of 2,000. Not
  expected, because I did not think about it: 6 of those 19 were wrong, so the 5%
  promise is broken on them (p = 0.0002).
- *Not expected.* Science questions with a passage do better under the pooled
  score and pooled passage threshold (93.5% answered, 4.1% wrong) than under
  their own score and their own 529 calibration questions (87.9%, 2.7% wrong).
  That is the larger calibration set again, and the promise it comes with is
  about passage questions as a group, not about the science ones.

One thing about how it was run. It overlapped the generation run, on one thread
at low priority, and still roughly halved the generator's pace for half an hour
and raised the card's peak from 78 to 81 C. No step of part D was run twice.

**2026-10-11, 04:05. A label corrected in two of part D's reports; no number
changed.** The two reports for the pooled questions
(`mixed_fresh_alpha0.05_fallback_report.json`, `mixed_fresh_alpha0.1_fallback_report.json`)
named themselves `squad_open_fresh`: a report took its name from the dataset of
its first question, and the pool's first question is a general one. The summary
therefore printed "squad_open_fresh: 10914 questions" above the pooled numbers.
I replaced that one field with `mixed_fresh` in both files, by a text
substitution that asserts it touches exactly one place, and changed
`abstain analyze` to name a report after its store (with a test). The reports
were not regenerated. Parts A, B and E are unaffected either way: their stores
hold one dataset each.

**2026-10-11, 06:30. Parts A and B ran as written (06:03 to 06:26, each step
once); what came of them, against what was expected.**

*Part A.* The 4,000 new science questions with a passage are 7.3% wrong unguarded
(the fresh test's 883: 7.0%). The score separates right from wrong with AUROC
0.904 (0.871 on the 883).

| promise | certificate in | answered | wrong, held-out | contradicted | wrong blocked | right kept | hindsight ceiling |
|---|---|---|---|---|---|---|---|
| 5% | 50 of 50 | 93.2% | 3.8% | 0 | 51.7% | 96.7% | 96.2% |
| 3% | 50 of 50 | 83.8% | 2.2% | 0 | 75.4% | 88.5% | 89.5% |
| 2% | 50 of 50 | 70.8% | 1.4% | 0 | 86.4% | 75.4% | 82.1% |

The control, the same score with 529 calibration questions and the other 3,471
held out:

| promise | certificate in | answered, over all 50 | answered when certified | wrong, held-out | contradicted |
|---|---|---|---|---|---|
| 5% | 50 of 50 | 88.1% | 88.1% | 2.9% | 0 |
| 3% | 35 of 50 | 51.1% | 73.0% | 1.6% | 1 |
| 2% | 30 of 50 | 33.9% | 56.5% | 0.9% | 0 |

- *Expected: a 3% certificate in every partition, answering 60 to 75%.* Every
  partition, answering 83.8%.
- *Expected: a 2% certificate in most partitions, answering 40 to 60%.* Every
  partition, answering 70.8%.
- *Expected: with 529 calibration questions, about what the 883 gave, a 3%
  certificate in a minority of partitions.* **Wrong.** 35 of 50, where the 883
  gave 8 of 50. So the number of calibration questions is not the whole reason
  the 3% promise went from 8 partitions to 50. Two other things differ from the
  fresh test and the control as planned cannot tell them apart: the score is
  fitted on 883 more questions (2,770 against 1,887), and these are different
  questions. See the addition below.

*Part B.* The 3,000 explanation questions are 34.1% wrong unguarded (exact match
alone would say 68.0%). The handicap stated in advance is visible: the 407
explanation questions of the fresh test, which have several reference answers,
are 20.4% wrong. AUROC 0.841.

| promise | certificate in | answered, over all 50 | wrong, held-out | contradicted | wrong blocked | right kept | hindsight ceiling |
|---|---|---|---|---|---|---|---|
| 5% | 0 of 50 | 0 | - | 0 | 100% | 0 | 18.8% |
| 7.5% | 23 of 50 | 6.7% (14.5% when certified) | 5.0% | 0 | 99.0% | 9.7% | 30.7% |
| 10% | 50 of 50 | 25.1% | 6.4% | 0 | 95.1% | 35.6% | 41.2% |

The certificate. 5% cannot be certified on the whole set; 7.5% can. Threshold
0.2473: 484 of the 3,000 answered, 22 of them wrong (4.5%), upper bound 7.0%.
Applied unchanged to the 407 explanation questions of the fresh test: 68 answered
(16.7%), 1 wrong (1.5%, 95% upper bound 6.8%). The promise held. It blocked 82 of
the 83 wrong answers and kept 67 of the 324 right ones.

- *Expected: "I do not know"; a guess of a 5% certificate in most partitions
  answering 25 to 45%; "cannot be certified at 5%" would not surprise me.* It
  cannot, in any partition.
- *Not expected, and it corrects this document.* "Why there is a round 4" says
  the explanation questions were "short of data, not of method". For part B that
  was wrong. With 1,800 calibration questions instead of about 244, a 5%
  certificate is still out of reach, and the hindsight ceiling says why: the best
  threshold anyone could pick, knowing the answers, would answer 18.8% of these
  questions at 5%. The score does not rank this model's explanation answers well
  enough, and on this split the grader's single reference answer makes it look
  worse than it is by an amount I cannot measure. What the data bought is a
  certificate that exists (7.5%) and that held on questions from the other
  split. What it did not buy is coverage: five explanation questions in six are
  refused.

**2026-10-11, 06:32. One more control for part A, written before it is run.**
The planned control left two explanations for the 35 of 50. This pair separates
them. Both use the fresh test's own science score, fitted on `sciq_open_train`
and `sciq_open` (1,887 questions) and on nothing from the 883, on the 4,000 new
questions, at a 3% promise (each report's table also gives 2% and 5%):

1. with 529 calibration questions: the fresh test's system, exactly, on new
   questions;
2. with the usual 2,400.

How it will be read. If (1) gives a 3% certificate in about 8 partitions of 50,
the new questions are no kinder than the 883, and what moved the planned control
was the 883 extra training questions. If (1) is near 35 of 50, the new draw is
kinder, or the 883 were an unkind one, and that share of this round's
improvement is nothing I did. (2) against part A's own 3% row says what the extra
training questions are worth with full calibration.

*Expected.* Between 8 and 35 for (1); I do not know where. It will run after
part E's generation, because the graphics card is busy and nothing heavy runs
beside it.

**2026-10-11, 07:45. Part E and the added control ran as written (07:29 to
07:44, each step once); what came of them, against what was expected.**

*The added control for part A.* The fresh test's own science score (fitted on
1,887 questions, none of the 883) on the 4,000 new questions:

| science questions with a passage, 3% promise | certificate in | answered, over all 50 | wrong, held-out | contradicted |
|---|---|---|---|---|
| the fresh test: 883 questions, 529 for calibration | 8 of 50 | 4.0% | 2.1% | 0 |
| (1) the same score, 529 calibration questions, the new questions | 35 of 50 | 50.2% | 1.6% | 1 |
| (2) the same score, 2,400 calibration questions | 50 of 50 | 83.2% | 2.2% | 0 |
| part A: the score refitted on 2,770 | 50 of 50 | 83.8% | 2.2% | 0 |

At 2%: (1) 35 of 50, 37.7% answered; (2) 50 of 50, 71.3%. At 5%: (1) 88.0%;
(2) 92.7%. The earlier score ranks the new questions as well as the refitted one
does (AUROC 0.904 and 0.901 against 0.904).

- *Expected: between 8 and 35 of 50 for (1).* 35 of 50, the same as the planned
  control. So the 883 extra training questions are worth nothing measurable
  (83.2% against 83.8% with full calibration), and the whole step from 8
  partitions to 35 is a different draw of questions. The fresh test's system,
  unchanged, does that much better on these 4,000 than on those 883. Either the
  883 were an unkind draw or these are a kind one; with 529 calibration
  questions a 3% certificate hangs on a handful of confident wrong answers, and
  fifty partitions of the same 883 questions share the same handful. What this
  round's data bought is the step from 35 partitions to 50 and from 50.2%
  answered to 83.2%.

*Part E.* The model alone gets 63.1% of the 2,500 general-knowledge questions
wrong (exact match alone would say 67.5%). The score, fitted on 1,000 other
TriviaQA questions, has AUROC 0.899.

| promise | certificate in | answered, over all 50 | wrong, held-out | contradicted | wrong blocked | right kept | hindsight ceiling |
|---|---|---|---|---|---|---|---|
| 10% | 38 of 50 | 7.3% (9.6% when certified) | 5.2% | 0 | 99.2% | 18.6% | 19.5% |
| 20% | 50 of 50 | 26.1% | 15.6% | 0 | 93.5% | 59.7% | 32.8% |
| 30% | 50 of 50 | 39.6% | 25.6% | 0 | 83.9% | 79.9% | not computed |
| 40% | 50 of 50 | 51.9% | 35.8% | 0 | 70.5% | 90.4% | not computed |

The science-from-memory certificate (20%; threshold 0.3770; 1,678 of its 4,000
calibration questions answered, 307 wrong), applied unchanged to the 2,500:
523 answered (20.9%), 72 wrong (13.8%, 95% upper bound 16.5%). The promise held.
It blocked 95.4% of the wrong answers and kept 48.9% of the right ones.

- *Expected: wrong on 55% to 70%.* 63.1%.
- *Expected: nothing at 10%.* Wrong: a certificate in 38 partitions of 50,
  answering about one question in ten when it has one.
- *Expected: at 20%, between 5% and 25% answered.* 26.1%.
- *Expected: the carried-over science certificate breaks its 20% promise.*
  **Wrong.** It held, with room (13.8%). That is one certificate and one new
  subject area, and nothing in the mathematics promised it. What it suggests is
  that this score's reading of "the model is answering from memory and is
  unsure" is not specific to science; what it does not show is that a
  from-memory certificate can be moved anywhere. The same kind of move, from
  general passage questions to science from memory, is the one that delivered
  31.8% against a 5% promise.

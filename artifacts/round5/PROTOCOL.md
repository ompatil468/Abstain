# Round 5: look it up, and grade it properly

Written 2026-10-11, at 08:15. Generation of the new explanation questions
(`squad_explain_fresh2`) had started a minute earlier and 28 of them had been
generated; none of its answers had been graded or read. No answer to a looked-up
question had been generated, and
how often the lookup finds the right paragraph for the questions it will be
tested on had not been computed.

## Why there is a round 5

Round 4 ended with two numbers still small.

1. **The passage taken away.** The model is wrong on 87.4% of those 2,000
   questions and nothing useful can be promised. Rounds 3 and 4 called that a
   fact about the model and left it. It is a fact about a model answering from
   memory. A system does not have to answer from memory: it can look the passage
   up.
2. **"How", "why" and "other" questions.** No 5% certificate, with 3,000 of them
   to calibrate on.

## What was found before writing this, on retired questions only

Three things, each on questions that have already been analysed and reported
(`squad_explain_fresh`, round 4) or were always training questions
(`squad_open_train`). No question this round is measured on was involved.

- **A score of their own does not help explanation questions.**
  `bench/explore_round5.py` split round 4's 3,000 in two, fitted the fused score
  on the first half, alone and together with the usual 5,000, and analysed the
  second half. Ranking quality moved from 0.839 to 0.841 and 0.848, and the share
  that hindsight could answer at a 5% error rate from 18.2% to 20.1% and 21.3%
  (`artifacts/round5/dev/explanation_scores.json`). Not pursued.
- **Most of the confident "wrong" answers are right.** Round 4's explanation
  certificate answered 484 of its 3,000 calibration questions and 22 of those
  answers were graded wrong. I read all 22. Fifteen are plainly right, three are
  arguable and four are wrong. The fifteen fail the grader in two ways. The
  training split's single reference answer is often a whole clause, and the
  grader looks for the reference inside the answer, not the answer inside the
  reference (`$71 million` against `Up to 2013, the Bill & Melinda Gates
  Foundation provided $71 million to Planned Parenthood`). And a reference
  shorter than four characters is never searched for inside an answer, so `11
  years old` is wrong against `11`. On those 484 answers the certificate's real
  error rate is nearer 1% than the 4.5% it was charged with. This is the same
  finding as the audit that began version 2, on a different split.
- **Plain keyword lookup finds the right paragraph seven times in ten.** BM25
  over every paragraph of SQuAD, asked the first 1,000 training-split questions,
  returns the question's own paragraph first for 70.3% of them (second for
  another 8%), and a paragraph of the right article for 84%. Four settings of its
  two constants and three ways of using the article title were tried; they
  differ by under two points.

## Part F: look the passage up

**The corpus.** Every distinct paragraph of SQuAD v1.1, both splits: 20,958
paragraphs from 490 Wikipedia articles. A paragraph is indexed with its
article's title in front of it.

**The lookup.** BM25 with its textbook constants (k1 = 1.2, b = 0.75), lowercase
alphanumeric tokens, a short list of stopwords, the single best paragraph. No
neural retriever and no reranking: nothing to download, and nothing that needs
the graphics card.

**Data.**
- `squad_lookup_train`: the first 1,000 questions of the training shuffle, which
  are scorer-training questions already, each asked with the paragraph the lookup
  returns for it.
- `squad_lookup_fresh`: the 2,000 questions of the passage-removed setting
  (`squad_closed_fresh`), each asked with the paragraph the lookup returns.

These 2,000 are not new questions, and that is the point of using them: the
comparison is with the same questions answered from memory (87.4% wrong), and
with the same questions when the right passage is handed over (the first 2,000
of `squad_open_fresh`). What is new, and has never been run or scored, is the
lookup and everything downstream of it. Nothing about the lookup was chosen on
them.

**Prompt, grader, samples.** The passage prompt, the grader and the ten samples,
all unchanged. The model is not told that the passage was looked up.

**Score.** Fused, with its usual members and two more that read the lookup and
nothing else: how close the runner-up paragraph's score is to the best one
(`lookup_ambiguity`), and how weak the best match is for the number of words in
the question (`lookup_weakness`). Fitted on `squad_lookup_train` only.

**Steps, each once.** Promises of 5%, 10% and 20%. Then a certificate at the
strictest of those three that can be issued on all 2,000.

**Reported.** How often the lookup returned the right paragraph. The share the
model gets wrong unguarded, beside the same questions from memory and with the
right passage. For each promise, the usual: partitions with a certificate, share
answered, held-out error, partitions contradicted, wrong answers blocked, right
answers kept, the hindsight ceiling. And the answers given under the 10%
promise split by whether the lookup had found the right paragraph.

**Expected.** The right paragraph first for 65% to 72% of the 2,000. The model
wrong unguarded on 35% to 45% of them. A 10% promise in every partition,
answering 40% to 55% of questions. A 5% promise in most partitions, answering
25% to 45%. The two lookup signals among the heavier weights in the score.

## Part G: a grading rule for references that are whole clauses

Changing what counts as right is the most dangerous thing in this project, and
the grader has been frozen since version 2 for that reason. It was frozen by an
audit like the one above, and this is the same step taken the same way: the rule
is fixed and checked on retired questions, and then used on questions it has
never seen, beside the old grader's verdict on the same answers. No number
reported in rounds 1 to 4 is regraded.

**Two additions to the grader, written here before either is coded.**

- *The answer is inside the reference.* Accept when the answer's content words
  (stems, function words dropped; at least one) appear in a reference as an
  unbroken run in the same order, and that reference has at least three more
  content words than the answer. The second condition is what makes the
  reference a clause rather than an answer: `Hubble` is still wrong for `Edwin
  Hubble`.
- *A bare number.* Accept when a reference is one number and nothing else, the
  answer begins with that number, and the answer is at most three words long
  (`11 years old` for `11`).

**Checked by reading, before it is used.** On the 5,000 retired training-split
questions (`squad_open_train` and `squad_explain_fresh`), list every answer the
old grader marks wrong and the new one marks right. Read every flip the number
rule makes, and 100 of the clause rule's drawn at random (seed 0), and call each
plainly right, arguable or plainly wrong. Each rule is adopted only if no more
than 3 in 100 of the flips read are plainly wrong; otherwise that rule is
dropped and the round says so. The list, with my verdict on every item, is
written to `artifacts/round5/grader_audit.json` so that anyone can disagree
with it line by line. This is done while the new questions are being generated
and before their file is opened.

**Data.** `squad_explain_fresh2`: the explanation questions that follow round
4's in the training shuffle. There turn out to be 2,240 left (1,071 how, 645
other, 524 why), not 3,000; all of them are used.

**Steps, each once.**
1. The old grader, the fresh test's score: promises of 5%, 7.5% and 10%. This is
   round 4's part B over again on new questions.
2. The new grader, the same recipe: the score fitted on the same 5,000 questions,
   whose own answers are graded by the new rule too. Promises of 5%, 7.5%, 10%.
3. A certificate under the new grader at the strictest of those three that can
   be issued on all 2,240, applied unchanged to the 407 explanation questions of
   the fresh test (several references each; the new rule should change little
   there).
4. What the new rule changes elsewhere: the share graded wrong, old rule and
   new, for every fresh set already reported. Grading only; nothing is
   re-analysed.

**Expected.** Under the old grader, about what round 4 found: wrong unguarded on
32% to 36%, no 5% certificate. Under the new rule, wrong unguarded on 20% to
27%, a 5% certificate in most partitions answering 15% to 35% of the questions,
and a 7.5% certificate in every partition. On the validation-split sets the new
rule moves the error rate by under one point.

## What this round does not attempt

- Answering from memory is not improved. A question whose answer is not in the
  corpus is exactly where it was.
- A lookup for the general-knowledge questions. There is no corpus for them on
  this machine.
- A better retriever. Keyword matching is the floor, chosen because it is free
  and runs anywhere; the write-up will say how much of the remaining error is
  the lookup's.

## Deviations and additions

**2026-10-11, 08:17. Two tightenings of part G's rules, made while writing the
code and before any flip was listed or read.** The clause rule does not accept an
answer that follows a negation in the reference (`support the war` inside `did
not support the war`). The number rule does not accept an answer that goes on to
change the number (`11 million`, `3 to 5`, `11 12` for `11`). Both make the
rules accept less than the wording above. The test for adopting each rule is
unchanged.

**2026-10-11, 08:21. Part G's reading, and a second rule.** I read the 103 flips
(`artifacts/round5/grader_audit.json` lists each with my verdict). The number
rule makes 3 flips in 5,000 questions and all 3 are plainly right: adopted, and
nearly irrelevant. The clause rule makes 218. Of the 100 read, 83 are plainly
right, 13 arguable and 4 plainly wrong. Four is over the three allowed, so the
rule as written above is dropped.

The four: two are yes-or-no questions answered with a fragment of the reference
that does not say yes or no, and in one case reads as the wrong one
(`monotheistic` for "Does hinduism only believe in a single god?", reference
`ranging from monotheistic to polytheistic to atheistic`); one repeats a word of
the question as its answer (`experience` for "How did whitehead define
'experience'?"); one is a fragment of a long reference that is not the reason
the question asks for.

A narrower rule, written now and before any further flip is read. The clause
rule as above, and in addition:

- never for a question that begins with an auxiliary verb (is, are, was, were,
  do, does, did, can, could, has, have, had, will, would, should, may, might,
  must). Such a question wants yes or no, and a piece of a clause does not
  establish which;
- never when every content word of the answer already appears in the question.

It is tested on flips that have not been read: every flip the narrower rule
still makes among the 118 clause flips left unread by the first draw. The same
criterion, at most 3 in 100 plainly wrong. If it fails, part G is reported under
the old grader plus the number rule, and there is no third attempt. Whatever
happens, the write-up says that the first rule failed its test.

**2026-10-11, 08:25. The narrower rule passed its test.** It still makes 90 of
the 118 unread flips, and I read all 90 (`artifacts/round5/grader_audit_second.json`):
80 plainly right, 8 arguable, 2 plainly wrong (2.2%). The two: `France` for a
reference saying Spain received the island from the French, and `gold
sputtering` handed back to a question about gold sputtering, which the
repeats-the-question condition missed because the question misspells the word.
Adopted. Of the 100 read in the first draw the narrower rule still makes 72,
one of them plainly wrong; those do not count toward the test, and put the two
readings together at 3 plainly wrong in 162.

From here on "the new grader" is the frozen grader, plus the number rule, plus
the narrower clause rule (`GRADERS["clause"]` in
`src/abstain/eval/correctness.py`). By my reading it marks right about 2 answers
in 100 of the ones it adds that are in fact wrong, and it adds about 4 answers in
100 on training-split questions. That error is in the direction that flatters a
result, which is why part G reports the old grader beside it on the same
answers, and why no earlier round is regraded.

**2026-10-11, 08:39. Additions to the analysis, written with 556 of the 2,240
explanation questions generated, none graded, and no looked-up question
generated.** `bench/analyze_round5.py` runs the steps above and these, each once:

- *Part G, an old-grader certificate as well.* Step 3 asks for a certificate
  under the new grader. The runner also issues one under the old grader, at the
  strictest of 5%, 7.5% and 10% that can be issued on all 2,240, and applies it
  to the same 407 explanation questions of the fresh test. That is round 4's
  part B over again, and without it the new certificate would have nothing of
  its own kind beside it.
- *Part G, the new certificate's answers under the old rule.* The new-grader
  certificate applied to the 407 is also reported with those same answers graded
  by the old rule: the same threshold, the same questions answered, the other
  verdict on them.
- *Part G, step 4 includes the new set.* The table of old and new error rates
  has a row for `squad_explain_fresh2` too, and marks `squad_explain_fresh` as
  the set the rule was read on.
- *Part F, what "the answers given under the 10% promise" means.* The same 50
  partitions as the analysis (seeds 0 to 49, 60% for calibration, the same
  search and the same fused score). For each, the threshold certified on the
  calibration part is applied to the held-out part, and the held-out answers
  are counted by whether the lookup had returned the question's own paragraph.
  The counts are pooled over the 50. Reported for 5% and 20% as well.
- *Part F, three things reported that the list above did not name.* The share
  wrong unguarded when the lookup was right and when it was not; how many of
  the wrong answers were right when the passage was handed over; and how well
  each lookup signal, and the fused score, tells a wrong lookup from a right one.
  All are descriptions of the result, and none feeds a decision.

**2026-10-11, 08:28. Not about the analysis: generation was restarted.** The
graphics card was peaking at 81 C between temperature checks (78 C earlier in
the night; the independent watchdog cuts at 84). The generator was stopped at
392 questions and started again with a check every 2 questions instead of every
4. It resumes from its store, so no question is generated twice. Peaks since:
77 to 78 C.

**2026-10-11, 08:36. Built before generation: the live path.** `Abstainer` and
`abstain ask --lookup squad` can now look a passage up for a live question, and
a certificate records whether its calibration questions had their passages
looked up; each kind of certificate refuses the other kind of question. This
changes nothing that is measured.

**Correction.** "Plain keyword lookup finds the right paragraph seven times in
ten" gave 70.3% for the first 1,000 training-split questions. The question set
as built (`squad_lookup_train`) gives 70.4%: 704 of 1,000. That is one question
in 1,000 and I have not traced which; the loader's figure is the one that
stands, because it is the one the analysis reads.

## Parts H and I, added 2026-10-11 at 08:43

Written with 608 of the 2,240 explanation questions generated and none graded,
no looked-up question of any kind generated, and no step of this round's
analysis run. Round 4 left two more things small, and each has a test that can
be fixed in advance.

- Questions of every kind mixed together: 65.6% answered at a 5% promise, and
  under that one threshold the science questions answered from memory came out
  11.0% wrong, with no certificate of their own at any share.
- Science questions with a passage: a 3% promise in 50 partitions of 50 on the
  new 4,000, but in 8 of 50 on the first 883, and round 4 found that most of
  that gap was the draw of questions.

### What was looked at first, on training questions only

`sciq_train` has always been a scorer-training set. For its 1,000 questions, the
same keyword lookup over SciQ's own supporting paragraphs (12,241 distinct ones,
all three splits) returns the question's own paragraph first for 65.0%, and a
paragraph containing the reference answer for 76.4%; 906 of the 1,000 have a
paragraph of their own at all (`artifacts/round5/dev/sciq_lookup_on_training_questions.json`).
From memory the model is wrong on about half of such questions and with the
right passage on 7%. No fresh question was involved.

### Part H: look the passage up for science questions too, then mix the kinds again

**The corpus.** Every distinct non-empty supporting paragraph of SciQ, all three
splits: 12,241. They have no titles. The lookup is part F's, unchanged.

**Data.**
- `sciq_lookup_train`: the first 800 questions of `sciq_train`, each asked with
  the paragraph the lookup returns.
- `sciq_lookup_fresh`: the 3,002 science questions that round 4's mixed set
  answered from memory (the training-split questions of `sciq_fresh`), each
  asked with the paragraph the lookup returns. Not new questions: the
  comparison is with the same 3,002 answered from memory. They have never been
  asked with their own paragraph, so there is no "right passage handed over"
  figure for them. About one in ten has no paragraph of its own in the corpus;
  it gets the best paragraph like any other, and the lookup is counted as wrong
  for it.

**If generation has to stop early** (heat, or the day running out), the
questions generated so far are the first ones in the set's order, which is a
shuffle. Then the first N are used, every comparison is recomputed on the same
N, and the write-up says N.

**Score.** As part F: fused with the two lookup signals, fitted on
`sciq_lookup_train` only.

**Steps, each once.**
1. Promises of 5%, 10% and 20% on `sciq_lookup_fresh`; a certificate at the
   strictest that can be issued on all of them; and part F's description of the
   lookup (how often it was right, the share wrong unguarded beside the same
   questions from memory, answers under each promise split by whether the
   lookup was right).
2. *The mixed set again, with the passage looked up where there was none.*
   Round 4's pool with one kind changed: the 7,029 general questions with a
   passage, the 883 science questions with a passage, and the same 3,002
   science questions, now looked up instead of answered from memory. One score,
   fitted on every retired question that has a passage, given or looked up
   (`squad_open_train`, `squad_open`, `sciq_open_train`, `sciq_open`,
   `squad_lookup_train`, `sciq_lookup_train`), under the rules the fused score
   has always had: a signal that is missing for more than half of those
   questions is left out, which will be the two lookup signals. Promises of 5%
   and 10% with one threshold; the same kind by kind; and with one threshold for
   passages that were given and one for passages that were looked up.
3. *Every kind, with or without a passage.* The same pool plus part F's 2,000
   general questions with a looked-up passage: 12,914 questions, four kinds, the
   same score, promises of 5% and 10%, kind by kind. Round 4 had no such pool,
   because nothing could be promised about a general question without its
   passage; there is no earlier number to compare this one with.

**Expected.** The lookup right for 60% to 68% of the 3,002. The model wrong
unguarded on 20% to 30% of them (from memory: about half). On its own, a 10%
promise in every partition answering 50% to 70%, and a 5% promise in most
partitions answering 30% to 55%. The mixed set at 5%: 72% to 80% answered
(65.6% in round 4), and the looked-up science questions under that one
threshold between 5% and 9% wrong, which is better than 11.0% and still over
the promise for that kind alone: one threshold for a mix is a promise about the
mix. With a threshold of their own, a 5% certificate for the looked-up kind in
most partitions.

### Part I: both draws of science questions with a passage, together

**Data.** `sciq_open_fresh` (883, the fresh test) and `sciq_open_fresh2` (4,000,
round 4) as one set of 4,883. Both have been analysed before, separately and
with different scores; no question is new.

**Score.** The fresh test's: fused, fitted on `sciq_open_train` and `sciq_open`.
It is the only score neither draw helped to fit.

**Steps, each once.** Promises of 5%, 3% and 2%. The same with a threshold per
draw (`groups`), to see whether one draw is carried by the other.

**Expected.** About what round 4's control with this score found on the 4,000
alone: a 3% promise in every partition answering 80% to 85%, a 2% promise in
most partitions answering 65% to 75%. Under the one threshold the first draw's
held-out error at 3% between 2% and 4%: if it is the harder draw, this is where
it shows.

### Not attempted, still

General knowledge (TriviaQA) has no corpus on this machine, so those questions
are still answered from memory and nothing better than round 4's 20% promise is
offered for them. A system that looks things up is only as good as what it has
to look in.

**2026-10-11, 08:48. Correction to part H, step 3, before any looked-up question
is generated.** Part F's 2,000 general questions are the first 2,000 of the
7,029 general questions with a passage, so a pool with both would hold those
2,000 twice, once with the passage handed over and once looked up. The
four-kind pool therefore takes each question once: the 2,000 with their passage
looked up, the other 5,029 general questions with their passage handed over,
the 883 science questions with a passage, and the 3,002 science questions
looked up. That is 10,914 distinct questions, 5,912 of which arrive with a
passage and 5,002 without. Step 2's pool is as written (it has no general
looked-up kind, so nothing repeats).

**The same time. One more thing kept with each looked-up question.** Beside
whether the lookup returned the question's own paragraph, whether the paragraph
it returned contains a reference answer word for word. Like the first it is
read only after the decision, to describe the result. For science questions it
matters: on the training questions about half of the "wrong" paragraphs still
contain the answer. The sets as built: `sciq_lookup_train` 800 questions (own
paragraph first for 65.1%, a paragraph with the answer for 76.5%),
`sciq_lookup_fresh` 3,002, checked by counts only to be the mixed set's
from-memory science questions in the same order.

**2026-10-11, 10:32. Parts G and I: what happened beside what was expected.**
Every figure is in `artifacts/round5/summary.txt`. The owner woke at 10:24 and
asked for more speed; from 10:26 generation runs with a check every 4 questions,
pausing at 78 C instead of 75 (peaks 78 to 79 C, the watchdog still at 84), and
the part-I steps, which need no graphics card because every judgement was
already cached, were finished on the processor while it ran. Nothing about what
is measured changed.

*Part G, the old grader (2,240 new questions).* Expected: wrong unguarded on
32% to 36%, and no 5% certificate. Got: 34.6% wrong, and a 5% certificate in 22
partitions of 50, answering 3.3% of the questions (7.6% where one could be
issued) at 2.6% wrong. So one can be issued, about half the time, and it answers
one question in thirty. At 7.5%: 49 of 50, 12.7% answered at 3.6% wrong. At 10%:
50 of 50, 27.0% at 6.8%. Round 4 on its 3,000: none of 50, 23 of 50, 50 of 50.

*Part G, the new grader.* Expected: wrong unguarded on 20% to 27%. **Wrong.**
30.6%. The rule changed the verdict on 90 of the 2,240 answers, four points,
all from wrong to right. My estimate came from reading the 22 confident answers
a certificate had let through, of which 15 were right; that is where grading
errors gather, and it does not describe the answers as a whole. Expected: a 5%
certificate in most partitions, answering 15% to 35%. **Half wrong.** One can be
issued in 49 partitions of 50, and it answers 8.2% at 1.1% wrong. Expected: a
7.5% certificate in every partition. Right: 50 of 50, answering 29.2% at 4.6%
wrong. At 10%: 41.2% at 7.0%. Hindsight could have answered 31.8% at 5% under
the new grader and 20.0% under the old.

*The certificates.* On all 2,240 at 5%: the old grader's answers 6.5% of them,
the new grader's 12.9%. Applied unchanged to the 407 explanation questions of
the fresh test: the old grader's answers 27 (6.6%), none wrong (95% upper bound
10.5%); the new grader's answers 58 (14.3%), none wrong (upper bound 5.0%), and
none wrong when those same 58 answers are graded by the old rule. Both held.

*What the new rule changes elsewhere.* Expected under one point on the
validation-split sets. Right: 9.7% to 9.2% on the 7,029 passage questions (35
answers), 87.4% to 87.2% with the passage removed, nothing on the two science
sets of the fresh test, one answer in 4,000 on round 4's science set, two in
2,500 on TriviaQA. On the two explanation sets, 34.1% to 30.0% (the one the
rule was read on) and 34.6% to 30.6% (the new one). It never turns a right
answer wrong, by construction.

*Part I, both science draws together (4,883).* Expected: a 3% promise in every
partition answering 80% to 85%. Right: 50 of 50, 83.7% at 2.2% wrong. Expected:
a 2% promise in most partitions answering 65% to 75%. Right, and in all 50:
70.4% at 1.3%. At 5%: 93.1% at 3.9%. Expected: under the one threshold the first
draw's held-out error at 3% between 2% and 4%, showing there if it is the harder
draw. It is 2.2%, the same as the second draw's, and the first draw is answered
slightly more often (84.3% against 83.5%). It is not the harder draw. Given a
threshold of its own at 3% it gets none in any of the 50 partitions, because 530
calibration questions cannot certify 3% with this score; the 4,000 get one every
time. That is the same fact round 4 reported from the other side: what the first
883 lacked was questions to calibrate on.

**2026-10-11, 11:53. The fallback for heat is used, and N is fixed now: 1,500.**
No science question with a looked-up passage has been generated yet (the
general ones are at 1,428 of 2,000). By midday the graphics card was reaching 84
and 85 C between checks at the daytime settings, one degree under the point at
which the guard ends the run, and the pace had fallen to 0.4 questions a second;
at settings that keep it near 80 C the full science set would take about three
and a half more hours of a hot card. So, as the paragraph "If generation has to
stop early" allows, and decided before any of these answers exists instead of
when stopping happens to be convenient: `sciq_lookup_fresh` is the **first
1,500** of the 3,002, in the set's order, which is a shuffle. `sciq_lookup_train`
stays at 800.

What follows from it, each fixed here:

- Part H, step 1 is on those 1,500, beside the same 1,500 answered from memory.
- Step 2's pool has 9,412 questions: the 7,029 and the 883 as before, and the
  1,500. Round 4's 65.6% was measured on a pool with all 3,002 from-memory
  science questions, and a pool with fewer hard questions in it answers more for
  that reason alone. So round 4's analysis is run again, with round 4's score
  and nothing else changed, on the pool that has the same 1,500 questions
  answered from memory (`mixed_memory`: promises of 5% and 10%, and the same
  kind by kind). The comparison this round reports is between those two pools of
  9,412, which differ only in whether the 1,500 were answered from memory or
  with a looked-up passage. The 65.6% stays where it is, as round 4's number on
  round 4's pool.
- Step 3's pool of every kind has 9,412 as well: 5,029 general questions with
  their passage, 2,000 general looked up, 883 science with their passage, 1,500
  science looked up.
- The expectations written at 08:43 stand, except that the mixed set's "72% to
  80% answered at 5%" was written for the full pool; for the smaller pool, whose
  from-memory version should itself answer more than 65.6%, the expectation is a
  gain of 6 to 14 points over that version.

The same entry, about pace. Since 10:26 the generator has been restarted four
times looking for a faster setting the cooling could hold: a check every 4
questions pausing at 78 C; the same with the cooling pause re-read every 2
seconds instead of 5 (`--poll`, new); every 6 questions pausing at 79, which
reached 84 C without staying faster; back to every 4 at 77; and now every 3 at
75. None of this touches what is generated: each restart resumes from the store.

**2026-10-11, 12:06. The fallback in code, and what was seen of the 1,500 before any was answered.**

- `bench/generate_all.py` asks for 1,500 `sciq_lookup_fresh` questions;
  `bench/analyze_round5.py` expects 1,500 and has five more steps, 48 in all:
  `mixed_memory` as a store, at 5% and at 10%, and kind by kind at each. Its
  score is trained on the eight retired stores round 4 trained its mix on, in
  the same order. One difference from round 4's command: `--no-plots`, which
  leaves out the figures and changes no number.
- Before generating, I checked with the loader alone (no model) that the 1,500
  are questions round 4 answered from memory: all 1,500 are in
  `artifacts/sciq_fresh.jsonl` under the same key, with the same question text.
  That check also printed what the keyword search returns for them: the
  question's own paragraph for 64.3%, a paragraph containing the answer for
  77.0% (the training set: 65.1% and 76.5%). I have therefore seen two figures
  about this set before it was answered. They describe the search, which was
  fixed at 08:43 and is not changed; nothing else about the set has been seen.
- The 1,500 answered from memory were measured at promises of 5% and 10% only
  (inside the mix). So the status page shows no "was" beside the science lookup
  at 20%, and the write-up will not put one there.
- The status page's "every kind mixed" row now reads its "was" from
  `mixed_memory` and says in a note that the pool is 9,412 and not 10,914, with
  round 4's own 65.6% beside it.

**2026-10-11, 12:23. Part F: what happened beside what was expected.**

All five steps ran once (`analysis.out`; the first on the graphics card for the
entailment judgements, the other four on the processor beside the science
generation), and `summary.txt` was written again from the files. Nothing was
rerun.

*The lookup.* Expected: the right paragraph first for 65% to 72% of the 2,000.
Just outside, on the good side: 72.9% (1,458). A paragraph that contains the
answer, the question's own or another: 76.1%.

*Unguarded.* Expected: wrong on 35% to 45%. **Wrong, too gloomy:** 30.2% (604 of
2,000), beside 87.4% for the same questions from memory and 9.6% with the right
passage handed over. With the right paragraph looked up 9.1% are wrong, with a
wrong one 86.9%, which is what answering from memory gives. Of the 604 wrong
answers, 418 were right when the passage was given: those are the lookup's, and
186 are the model's own.

*The promises.* Expected: 10% in every partition answering 40% to 55%. Better:
50 of 50, answering 63.2% at 7.2% wrong. Expected: 5% in most partitions
answering 25% to 45%. In all 50, answering 43.1% at 3.0% wrong, inside the
range. At 20%: 50 of 50, 81.3% at 16.6%. The sweep's stricter rows, which were
not steps of their own: 3% in 50 of 50 answering 16.2% at 0.5%; 2% in 4 of 50.
From memory nothing could be promised about these questions at 20%.

*Contradicted partitions, which is new this round.* At 5% the held-out error is
at or under the promise in 47 partitions of 50, above it within noise in 2, and
statistically above it in 1 (the worst partition: 7.0%). At 10%: 49 held, 1
contradicted (worst 12.4%). At 20%: 47 held, 3 within noise, none contradicted.
The promise is one that may fail for 1 calibration draw in 20, and the
partitions share questions, so 1 in 50 is inside what it says. It is also the
first contradicted partition in round 5 and it is reported wherever these
numbers are.

*The certificate.* At 5% on all 2,000: threshold 0.2654, 903 answered (45.2%),
29 wrong (3.2%), upper bound 4.49%. It records that its passages were looked up.

*The answers by what the lookup found, over the 50 partitions' held-out
questions.* At 5%: 98.2% of the answers given came with the right paragraph
(2.3% of them wrong); of the 1.8% that came with a wrong one, half are wrong.
58.2% of the questions with the right paragraph are answered and 2.8% of the
ones with a wrong paragraph. At 10%: 94.9% with the right paragraph; 82.3% and
11.9% answered. At 20%: 87.2%; 97.3% and 38.2%.

*The score.* Expected: the two lookup signals among the heavier weights. Half
right. `lookup_ambiguity` is the second heaviest (+0.65, after the activation
probe at +0.75) and alone tells a wrong lookup from a right one at 0.881.
`lookup_weakness` is among the lightest (-0.12) and tells them apart at 0.675.
The fused score ranks wrong answers at 0.920 on the whole set, and wrong
lookups, which it was never shown, at 0.934.

*A figure to keep apart.* The first line an analysis prints, "base error 30.8%",
is the held-out 800 of its first partition. The set's own figure is 30.2%.

**2026-10-11, 12:36. The fallback is withdrawn: all 3,002, as first written.**

The cut to 1,500 at 11:53 rested on a figure I had not measured. I took the
pace of the general questions with a looked-up passage, 0.4 questions a second,
and reckoned 3,002 science questions at two hours. Science questions come with
shorter paragraphs. The 800 training ones went through at 0.95 a second with the
card peaking at 78 C on the same settings, so the 1,502 I cut cost about
twenty-five more minutes, not an hour. Heat does not force the fallback, and the
fallback was written for when it did.

So `sciq_lookup_fresh` is the 3,002 of the entry of 08:43 again. As this is
written the generator is 84 questions into the set; no answer of it has
been graded, scored or looked at, and the only figures seen about it are the
two about the search recorded at 12:06, which were for its first 1,500. Its
first 1,500 questions are the same either way: the set is "the first N" of one
shuffle, and the store is added to, not rebuilt.

What follows, fixed here:

- Step 1 is on the 3,002, beside the same 3,002 answered from memory.
- Step 2's pool is round 4's 10,914 with those 3,002 looked up, and step 3's
  pool of every kind is 5,029 + 2,000 + 883 + 3,002 = 10,914.
- `mixed_memory` stays in the plan. With all 3,002 it is round 4's own pool and
  round 4's own score, so it should give round 4's numbers again (65.6% answered
  at 5%, the from-memory science answers 11.0% wrong under it). If it does not,
  that is a finding about my rerun and is reported before anything is compared
  with it. The comparison is with round 4's files either way.
- The expectations of 08:43 stand as written there, for the full pool.

Changing a sample size twice in a morning is how results get chosen, so the
safeguard is said plainly: both changes were made on how fast the generator
ran, before any answer in the set existed to look at, and the size returned to
is the one written down first.

**2026-10-11, 14:42. Part H: what happened beside what was expected.**

*How it was run.* The second 1,502 science questions took 35 minutes, not the
25 reckoned at 12:36 (0.71 a second, not 0.95). All 3,002 exist, none failed.
The first science step ran on the graphics card and the next four on the
processor, into `analysis.out`. The pooled steps were then started as one
process, which finished `mixed_memory at 0.05` in six minutes and was stopped a
few seconds into the next step, before that step had written anything, so that
the rest could run side by side: five processes, each given its own steps by
name and its own log (`analysis_mixed_memory.out`, `analysis_mixed_lookup_5.out`
and `_10`, `analysis_every_kind_5.out` and `_10`). No step ran twice and no
file was written twice. `summary.txt` was written again from the files.

*Step 1, the 3,002 science questions with a looked-up paragraph.* Expected: the
lookup right for 60% to 68%. Right: 64.6%; a paragraph with the answer in it for
77.5%. Expected: wrong unguarded on 20% to 30%. Right, at the edge: 20.9%, beside
49.5% for the same questions from memory. Expected: a 10% promise in every
partition answering 50% to 70%. **Wrong, too gloomy:** 50 of 50, answering 80.8%
at 7.7% wrong. Expected: a 5% promise in most partitions answering 30% to 55%.
**Wrong the same way:** all 50, answering 67.0% at 3.4% wrong. At 20%: 94.6% at
16.5%. The sweep's other rows: 3% in 50 of 50 answering 49.5% at 1.7%; 2% in 7
of 50. Contradicted partitions: none at 5% (worst 4.99%) or 20%, one at 10%
(11.7%). The certificate at 5% on all 3,002: threshold 0.4161, 2,033 answered
(67.7%), 70 wrong, upper bound 4.27%.

With the question's own paragraph the model is wrong on 5.4%; with another, on
49.3%, and 47.1% of those other paragraphs contain the answer anyway. Under the
5% promise, 81.5% of the answers given came with the question's own paragraph
(2.0% of them wrong) and the rest with another (10.0% wrong); 84.4% of
own-paragraph questions are answered and 35.1% of the others. The runner-up
signal is again the second heaviest member of the score (+0.44) and tells a
wrong lookup at 0.844; the other lookup signal carries +0.13.

*The rerun of round 4's mix (`mixed_memory`).* It gives round 4's files again
exactly: the sweep at 5% and at 10%, and the kind-by-kind figures, are equal
row for row.

*Step 2, the mixed set with those 3,002 looked up.* Expected: 72% to 80%
answered at 5% (65.6% in round 4). Right: 78.0% at 4.2% wrong, in 50 of 50
partitions, none contradicted (45 at or under the promise, 5 above it within
noise; worst 5.2%). Unguarded 12.6% wrong (20.4%). At 10%: 93.6% at 8.5%
(80.7%). At 3%: 64.0% (53.2%). At 2% it is worse than round 4: 41.0% in 45
partitions of 50, against 44.0% in all 50. Expected: the looked-up science
questions under the one 5% threshold between 5% and 9% wrong. Right: 6.8%
(11.0% from memory), with 78.5% of them answered (21.5%). At 10% they are 13.2%
wrong (20.2%). Expected: with a threshold of their own, a 5% certificate in
most partitions. Right: 47 of 50, answering 56.8% at 3.3% wrong.

Not expected, and a cost: the 7,029 general questions with a passage are
answered less under the one threshold than in round 4, 76.3% against 81.0%
(3.2% and 3.5% wrong). The science questions with a passage: 90.5% against
92.2%. As the protocol said they would be, the two lookup signals are left out
of this score.

*Step 3, every kind, 10,914 questions each asked once.* No expectation was
written and there is no earlier figure. Unguarded 16.3% wrong. One 5% promise:
50 of 50, answering 72.5% at 4.2% wrong, none contradicted (worst 5.3%). Kind by
kind under it: general with a passage 72.9% answered, 2.6% wrong; general looked
up 58.5%, 6.8%; science with a passage 88.8%, 3.1%; science looked up 76.5%,
6.0%. With a threshold of its own the general looked-up kind gets a certificate
in 4 partitions of 50 under this score, which cannot read the lookup signals;
under part F's score it got one in all 50. At 10%: 87.4% at 8.5%.
*One threshold for passages that were given, one for passages looked up.* The
mixed set at 5%: both certified in all 50 partitions, 77.2% answered at 3.9%
wrong (one threshold: 78.0% at 4.2%); the looked-up kind 60.8% answered at 3.3%
wrong, the given kinds 83.4% at 4.1%. Every kind at 5%: 70.6% at 3.9% (72.5% at
4.2%); given 84.3% at 4.0%, looked up 54.3% at 3.7%. At 10%: the mix 92.6% at
7.8%, every kind 86.8% at 7.9%.

*Outside the protocol's steps.* `abstain ask --lookup squad` was run once, live,
on six questions written beforehand in my own words
(`bench/demo_lookup_questions.txt`, `ask_lookup_transcript.txt`). It refused all
six; for three of them the search had the right article and the samples the
right answer. A check that the live path scores as the stored records were
scored (`bench/live_check.py`, `live_check.txt`: the same decision for 11 of
the first 12 calibration questions, 5 of them answered) and a description of
why (`bench/lookup_gap.py`, `lookup_gap.txt`) were written after seeing that.
Neither is a result of this round, and nothing was changed because of them.

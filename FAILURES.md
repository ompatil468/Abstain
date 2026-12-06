# What was silently wrong

Every item here produced plausible output while being wrong. None raised an
error. They are listed because a project about not trusting confident answers
should show its own, and because most of them will happen to anyone who builds
this on similar hardware.

Each entry: what was wrong, how it was caught, what it cost, what changed.

---

## 1. The model was being penalised for quoting the answer

**Wrong.** Qwen ships a `generation_config.json` with `repetition_penalty: 1.1`,
and `generate()` applies checkpoint defaults unless told otherwise. A repetition
penalty down-weights every token already present in the prompt. On a
passage-based question the answer *is* in the prompt — so the decoder was being
nudged away from it, and every sample was drawn from a distribution that was not
the model's.

**Caught.** By accident, reading the config file while profiling something
unrelated. The backend's own docstring claimed samples came from "the model's
distribution"; nothing checked it.

**Cost.** On the same 87 questions, accuracy went from 80.5% to 83.9% when the
penalty was removed, and 12 of the 87 greedy answers changed. Every record
generated before the fix was discarded.

**Changed.** The backend forces `repetition_penalty=1.0`, and an integration test
asserts that the first greedy token on a passage prompt equals the argmax of the
raw logits.

## 2. A third of the "errors" were the grader's

**Wrong.** Correctness was exact match plus containment. Reading every answer
graded wrong in a sample of 286:

| of 35 answers graded wrong | count | example |
|---|---|---|
| real model errors | ~21 | gold `one`, model `18` |
| grader misses | ~8 | gold `five`, model `5` · gold `City of Malindi`, model `Malindi` |
| sentence-style answers cut off by the token cap | ~5 | `The fourth soundtrack featured music from the 2008–201` |
| the dataset is wrong | 1 | *When was Otto von Bismarck born?* gold `1862`, model `1815` (he was born in 1815) |

Three separate defects were hiding in that second row: Unicode dashes that ASCII
punctuation-stripping left in place (`AD 0–1250` ≠ `AD 0-1250`), possessives that
broke token overlap, and an answer-trimmer that split sentences at any period, so
`G. H. Hardy` was stored as `G` and `John D. Rockefeller` as `John D`.

**Why it matters more than it looks.** A correct answer marked wrong is an error no
uncertainty score can remove: the model was right and sure of it. Those cases sit
at the *low*-uncertainty end of the ranking, which is exactly the region a strict
certificate needs to be clean. Label noise does not just blur the result, it puts a
floor under the achievable risk.

**Changed.** The grader accepts content-token F1 ≥ 0.6 (not the customary 0.5,
which accepts `external fertilization` for `internal fertilization`), normalises
Unicode punctuation, possessives and number words, and the trimmer no longer
treats initials as sentence ends. Measured error fell from 12.2% to 10.3% on the
same answers. Raw completions are now stored, so answers and grades are re-derived
on load and a rule can be fixed without regenerating anything.

**Not fixed.** `100%` for gold `twice`, the Bismarck question, and answers that are
right but phrased as a full sentence are still counted as errors. By my reading the
residual label noise is 2–3 points of the reported error rate.

## 3. Two processes were writing the same store

**Wrong.** Stopping a generation run killed its shell but not its Python child,
which kept generating. The replacement run started alongside it: both passed the
"what is already done" check, both generated the same questions, and two 3.1 GB
models contended for a 4 GB card. Throughput fell to 0.02 questions/second with
nothing in the logs.

**Caught.** By the activation probe's leakage guard, which refuses to score records
it was trained on. It fired on real data — *"7 records being scored were in the
probe's training set"* — because 38 question ids appeared twice, and a duplicate
can land on both sides of a split.

**Changed.** The record store takes an OS-level lock on first write (released by
the kernel if the process dies, so no stale locks) and refuses a second writer. It
also yields each question id once on read. Generation is one process with its PID
written to disk, instead of a shell loop that launches the next step when a child
is killed.

## 4. Running out of GPU memory did not fail, it crawled

**Wrong.** On Windows the driver does not raise out-of-memory when VRAM is
exhausted. It spills into system RAM and keeps going at a fraction of the speed.
After loading a 1.5B model in fp16, this card has 110–160 MB free; asking for ten
samples at once on a long passage went past that and generation slowed
progressively with zero failures reported.

**Changed.** The backend measures free memory once the weights are loaded, caps its
own allocations there so that overrunning raises an exception, and sizes each
sampling call from the model's shape and the prompt length. When a plan is still
too optimistic the out-of-memory error is caught, the budget is shrunk, and the
call is retried smaller — the run adapts in its first few dozen questions and then
stops retrying.

Two memory costs were removed outright. Token log-probabilities used to come from
`compute_transition_scores`, which materialises a (samples × steps × vocabulary)
tensor — about 190 MB for a 152k vocabulary. They are now recorded one step at a
time by a logits processor that keeps only the previous step's distribution, and
an integration test checks it against the library function at temperature 1.3 to
prove it reads the logits before warping. The hidden-state pass used to run the
output head over every prompt position to read one vector; it now hooks the layer
it wants and stops the forward pass there.

## 5. Three wrong theories about why it was slow

Even alone and within memory, generation ran at ~0.3 questions/second with the GPU
at 30% utilisation. I blamed, in order: memory fragmentation, the per-question
cache release, and the allocation cap. Each was plausible and each was wrong —
the allocator turned out to be 1.5% of the time.

**Caught.** By attaching a sampling profiler (`py-spy --native`) to the live
process instead of reasoning about it. 27% of the main thread was inside
`NtGdiDdDDISubmitCommandToHwQueue`, the Windows call that submits GPU work. A
28-layer forward pass is ~450 small GPU operations, each one pays that toll, and
the cost does not depend on batch size. The run is CPU-bound on dispatch.

**Not fixed.** This is the platform. The remaining levers are fewer forward passes
per question (a single decode loop shared by the greedy answer and the samples)
and more questions per pass (cross-question batching, which the memory budget of
this model on this card does not allow). Neither is done.

## 6. A calibration search that certified nothing, and a test that passed anyway

**Wrong.** The threshold search walks candidates from strict to permissive and
stops at the first that fails to certify. It began at candidates with too few
answered points for *any* certificate to exist, failed on the first one, and
returned "infeasible" every time.

**Caught.** The Monte Carlo validity test reported zero violations — because zero
thresholds had been certified. A method that refuses everything never breaks its
promise.

**Changed.** The search starts at `certificate_floor(alpha, delta)`, the smallest
answered count at which a flawless run could certify, and the validity tests now
assert that at least half the runs certify something. Vacuous success fails the
suite.

## 7. A search procedure that punished better scores

**Wrong.** The learned combination of all the scores ranked errors better than
string matching did (AUROC 0.765 against 0.762) and produced a certificate half as
often (46% of partitions against 96%, at a 7.5% target). Better ranking, worse
outcome.

**Why.** The threshold search tests candidates from strict to permissive and stops
at the first failure. For a fine-grained score the first candidate is the ~40
most confident answers, which certifies only if none of them is wrong -- and with
label noise among confident answers (item 2), one usually is. Coarse scores never
face that test, because their first candidate is a tied block of several hundred.
The procedure was rewarding scores for being crude.

**Changed, partly.** A multi-start search (several sequences from different
starting sizes, sharing the error budget) is available as `--method multi_start`.
It lifts the fine-grained scores (64% -> 92% for `semantic+logprob`) and costs the
coarse ones (94% -> 72% for `semantic_entropy`), because sharing the budget widens
every bound. Neither search is best for every score, so the default was left as
the one chosen before seeing data, and both are reported.

## 8. A "VIOLATED" flag that cried wolf, and a rate with the wrong denominator

**Wrong.** The first results table marked a certificate `VIOLATED` whenever
held-out error exceeded the target: 10 errors in 153 answers against a 5% target.
But 6.5% from 153 answers is not evidence that the true rate is above 5% -- the
chance of seeing at least that many errors when the true rate is exactly 5% is
about one in five. The table was reporting noise as failure.

A second version over-corrected in the other direction: it counted statistically
refuted certificates as a share of *certified* partitions, so one bad partition out
of seven read as "14%".

**Changed.** Held-out results get a three-way reading -- held, above target but
within noise, or refuted by a one-sided binomial test -- and the refuted rate is
taken over all partitions, which is the event the guarantee actually bounds. On
the passage dataset it is 0-2% against a 5% budget.

## 9. Smaller ones

- **A cooldown that could spin forever.** The thermal guard's give-up deadline was
  measured in wall-clock time, but its loop only advanced by sleeping. A test with
  an instant fake sleep never terminated. It now bounds the wait by poll count.
- **Self-rated confidence, round one.** Asked for "ANSWER: … / CONFIDENCE: …", the
  model returned `0`, or `Magnitude: 6.7`, or the answer again. Scoring that as
  low confidence would have handed the comparison an unearned win, so the baseline
  was rewritten to ask for a single number about an answer already given. It then
  parsed 100% of the time.
- **Two questions skipped.** Two of the 1,000 passages are long enough to run out of
  memory even one sequence at a time. They fail the same way on every attempt, are
  counted in the run log, and are a (tiny) selection effect toward shorter passages.
- **A chart that hid its own finding.** The first risk-coverage figure drew ten
  series in six repeating colours with the legend over the data. Redrawn with five
  series and each discrete score shown as the points it can reach, it shows the
  thing that matters: self-rated confidence has no operating point below 84%
  coverage.

---

# Version 2: what was wrong this time

The second version set out to improve the numbers. Most of the improvement came
from finding things that were wrong, and several new mistakes were made on the way.

## 10. A dozen more "errors" were right — and they were the confident ones

**Wrong.** Item 2 estimated the grader was still missing "2–3 points" of correct
answers. Instead of estimating, I read every answer graded wrong on the 998 passage
questions: all 110 of them.

| of 110 answers graded wrong | count | example |
|---|---|---|
| really wrong | 98 | gold `starting salary`, model gave the salary after six years |
| right, missed by the grader | 12 | gold `Economist`, model `Economists` · gold `Britain`, model `British` |

Twelve in 110 is not the story. The story is where they sat: **of the 19 "errors"
the model was most confident about, 9 were grader misses.** A certificate at a
strict target is built on the most confident answers, and a fixed-sequence search
stops at the first candidate that fails. Half of what was stopping it was not the
model.

**Changed.** Answers are compared after stemming (a Porter stemmer written into the
repository, so `Economists` matches `Economist`), dashes separate words wherever
they came from, spacing is ignored for exact match (`high school` / `highschool`),
an initialism matches the name it abbreviates in either direction (`NASA`), and the
adjective for a country matches the country. Every rule was checked against the
whole dataset for answers it would newly accept wrongly: none. Measured error on
the same answers fell from 11.0% to 10.0%, with no answer changing from right to
wrong.

**Not fixed.** The training split of SQuAD has one reference answer per question
where the evaluation split has several, so its labels are noisier (15.2% graded
wrong against 9.4%). The learned scorers are trained on those noisier labels.

## 11. Correct answers were being cut off at twelve words

**Wrong.** Completions were trimmed to twelve words and sixteen tokens. That was
chosen for the *samples*, which are only compared with each other. It was applied
to the *answer* too, so a correct sentence-length answer was stored without its
ending and graded wrong.

**Changed.** The answer is kept to 30 words and 32 tokens; samples stay at twelve,
and the score that compares the answer with its samples trims the answer to the
samples' length first, so the two are compared like for like.

## 12. An out-of-memory retry that could not succeed

**Wrong.** When a batch did not fit, the generator caught the error and retried
with a smaller batch — from inside the `except` block. While a handler runs, the
exception still holds the failed call's stack frames, and with them every tensor
that call had allocated. The retry started with the memory still full and failed on
its first request, and so did the retry after that: the log showed a
two-megabyte allocation failing on a card with hundreds of megabytes nominally
free.

**Changed.** The failed call is abandoned, the handler exits, and only then is
memory released and the work retried (`_run_or_none`). The memory estimate now
also counts what grouped-query attention does at decode time — it repeats the
shared keys and values out to every head — and batches are packed by prompt
length. Three tests force each fallback path on a toy model: fewer questions per
pass, fewer samples per pass, and the case where nothing fits.

## 13. Two hundred megabytes that were free and unusable

**Wrong.** After loading the model the card reported 114 MB free. `model.to("cuda")`
allocates each weight tensor separately, and the allocator rounds every large
request up to a 2 MB boundary; across about 200 tensors the rounding left roughly
200 MB reserved in slivers too small to hold an activation.

**Caught.** By a memory probe that compared bytes requested with bytes reserved,
after a run that should have fitted did not.

**Changed.** All weights are copied into a single allocation and the parameters
become views of it. Free memory after loading went from 114 MB to 348 MB, which is
what made decoding several questions together possible at all.

## 14. A prompt comparison run on the wrong questions

**Wrong.** I compared four prompts on SQuAD's training split and one looked clearly
best. The training split has a single reference answer per question, so its grades
are noisier and the differences between prompts were partly differences in how
often a correct phrasing happened to match the one reference.

**Changed.** The comparison was rerun on 500 evaluation-split questions that are
not among the 3,000 reported on. The few-shot prompt answered 90.8% correctly
against 89.2% for the original. That gap is not statistically significant at 500
questions and is reported as such; the prompt was adopted mainly because it cut
long restated-question answers from 11.6% to 7.4%. A prompt telling the model to
quote "the shortest phrase" scored 85.8% and was rejected.

## 15. Running the tests warmed up the experiment

**Wrong.** With generation running on the GPU I ran the test suite on the CPU
beside it. The laptop has one cooling system. The GPU's peak temperature rose from
about 81 °C to 86–87 °C and generation slowed by a quarter, with nothing in either
log connecting the two.

**Changed.** Side work beside a GPU run is capped at two threads or waits. The run
checks the temperature every eight questions and pauses at 79 °C; observed peaks
were 80–85 °C against a throttle point of 97 °C.

## 16. A killed writer could have welded two records together

**Wrong.** The record store is append-only and its reader skips a line cut short by
a crash. But a *writer* resuming after such a crash appended straight after the
fragment, so the first new record would have been joined to it and both lost.

**Caught.** By reasoning, after closing a terminal tab killed a run outright
instead of interrupting it. The file happened to end cleanly; nothing was lost.

**Changed.** On its first write the store checks whether the file ends in a
newline and closes the fragment off if it does not. There is a test for it.

## 17. A status page that was up, correct, and blank

**Wrong.** The project has a small local dashboard. After an edit I checked that
its status endpoint returned 200 with the right JSON and reported it working. The
page itself was a black rectangle: an edit had joined a `//` comment onto one line
with the code that followed it, the comment swallowed the closing brace, and the
whole script failed to parse.

**Caught.** By looking at the page, which is what should have been done the first
time. An endpoint answering is not a page rendering.

**Changed.** A test extracts the page's script and runs it through a JavaScript
parser, and changes to the page are checked in a browser at two widths.

## 18. Version 1's headline finding did not replicate

**Wrong.** The first write-up's central observation was that answers reworded from
sample to sample were wrong 6.3% of the time against 2.5% for answers repeated
verbatim: "meaning the same thing is weaker evidence than saying the same thing".
It built its best score on that and reported it as best at every target.

**Caught.** By measuring it again on 3,000 questions with the audited grader.

| ten samples | version 1, passage | version 2, passage | science with passage | science, no passage |
|---|---|---|---|---|
| all identical | 2.5% wrong (9 of 363) | 3.0% (28 of 940) | 1.6% | 18.6% |
| reworded, one meaning | 6.3% (10 of 159) | 3.3% (16 of 489) | 5.5% | 28.9% |

On the questions where I first saw it, the gap is gone. On science questions it is
still there. The claim rested on ten wrong answers.

**Changed.** The README reports the table for all three settings and no longer
makes the claim for passage questions. The score built on it is kept and labelled
as version 1's best; at the 5% promise it now answers 41.8% of questions against
51.0% for plain semantic entropy.

**Not fixed.** I cannot say how much of the original gap was the grader, the
prompt, or 159 questions being too few.

## 19. A better way to compare the samples was never going to be enough

**Wrong.** Version 1 assumed the route to strict certificates was a sharper
measure of whether the samples agree. Every such measure gives its best score to a
question whose ten samples are identical, and a model that is consistently wrong
produces exactly that. Those questions are the top of every agreement ranking —
940 of 3,000 here — and 3.0% of them are wrong. A score that cannot tell them
apart cannot certify 3% however much calibration data it is given, and at 5% it
depends on which of them land in the calibration half.

**Caught.** By reading the confident errors rather than counting them: the model
had said the same wrong thing ten times.

**Changed.** Signals that look somewhere other than the samples. Inside those 940
questions, ranking quality (AUROC; 0.5 is chance) is 0.500 for string disagreement
and for semantic entropy by construction, 0.726 for the model's own Yes/No
verdict, 0.775 for a second model reading the passage, 0.795 for a probe on the
hidden state, and 0.824 for all of them fused. With 28 errors those figures are
noisy to about ±0.05.

## 20. The search was nearly chosen by a pilot that lacked half the signals

**Wrong.** To choose the threshold search without touching the evaluation
questions, I compared the four searches on training questions — first as a pilot,
while the GPU was busy, with the entailment signals left out.

| mean coverage on training questions | single sequence | multi-start | fallback | Bonferroni |
|---|---|---|---|---|
| pilot, no entailment signals | 13.2% | **36.1%** | 34.0% | 29.9% |
| full run, every signal | 39.3% | 37.7% | **40.4%** | 33.5% |

A different winner, and the single sequence went from worst by a distance to
second. The pilot's ranking was a fact about a weaker score: once the most
confident answers are cleaner, the single sequence's failure mode mostly goes
away.

**Changed.** The choice is the full run's (`artifacts/method_choice.json`); the
pilot is kept beside it. Three points separate the top three on 2,000 questions,
and the README says the margin is thin rather than presenting a winner.

**Not fixed.** One preview analysis of the evaluation questions was run under the
pilot's choice before the final one. Nothing was changed because of it, but it was
a look.

## 21. A results table that picked its own scorer

**Wrong.** The "price of a guarantee" table swept the risk target for "whichever
scorer answers most at this target" — chosen on the evaluation data the table
then reported. Version 1 did this too. In the preview it picked `check_probe`
(64.2%) over the score that was meant to ship (63.7%).

**Changed.** The scorer for that table is named in advance (`--sweep-scorer`), and
the analysis script names `fused`.

## 22. Smaller ones

- **A number typed from memory.** The status page's board said 407 tests. The
  suite had 397. Numbers on the board and in the README are now copied from
  `bench/summarize.py` and from the test run's own last line.
- **Five folds, five times the entailment work.** The method-choice script copied
  the scorer for each fold, and each copy took an empty cache with it, so every
  answer was judged again in every fold. A second run did not reproduce the first
  to the last digit — AUROC 0.81043 against 0.81044, coverage figures up to a
  tenth of a point apart — because a half-precision model's output depends
  slightly on what else is in its batch. The choice was the same. It is refitted
  in place now, and judgements are cached on disk so reported numbers do not move.
- **The grader is still wrong in both directions, and I left it.** On the new
  evaluation questions I read a random 70 of the 419 answers accepted without an
  exact match (66 plainly right, 3 or 4 arguable) and the 45 answers graded wrong
  that the certificate was most confident about (6 plainly right — `9` for `9th`,
  `A&E` for `Arts & Entertainment Television (A&E)` — and about 7 arguable).
  Fixing the second kind would raise the headline number, and I would be doing it
  after seeing the result, on the questions the result is reported on. The rules
  were frozen before the evaluation run and stay frozen.
- **The certificate recorded the model and never checked it.** The README said a
  certificate refuses to load against a different model. It compared the scorer
  and the sample count and nothing else. Found by checking each sentence of the
  README against the code; it now refuses a different model or sampling
  temperature, with tests.
- **An activation read one token early.** For an answer that runs into the
  32-token limit, the stored activation is the state before its final token rather
  than after it, because no forward pass is run for a token nothing will follow.
  Such answers are rare and already truncated; the behaviour is pinned by a test
  rather than changed mid-run, so every stored record means the same thing.
- **The first version skipped two questions for lack of memory.** With the weights
  packed and the prompt stored once per question instead of once per sample, all
  3,000 evaluation questions were generated with none skipped.

## 23. The evaluation questions got used up

**Wrong.** Version 2 was measured on 3,000 passage questions, and the write-up was
honest about it. Then I was asked to improve the numbers that were still weak, and
the natural next move was to study those 3,000 questions: which answers were
refused, which "why" questions went wrong, what more calibration data or cleaner
training labels would have done. Every one of those looks is a look at the test.
Whatever I changed afterwards would have been chosen partly because it did well on
exactly the questions it was then reported on.

**Caught.** Before changing anything. The 3,000 questions were declared practice
data, and the improvement was measured once on questions that had never been
through the model: 7,029 passage questions from the part of the shuffle nothing had
touched, 4,000 science questions, 883 science questions with a passage, 2,000 with
the passage withheld.

**Changed.** The rules of that test were written down first, while the fresh
questions were still generating and before any of them had been scored
(`artifacts/fresh/PROTOCOL.md`): the data, what the scorer is fitted on, the
search, the promises, what gets reported, and what I expected to see. The script
that runs it (`bench/analyze_fresh.py`) skips any step whose result file already
exists, so a disappointing number cannot be quietly redone.

**Not fixed.** The fresh questions come from the same two datasets and the same
shuffle as the old ones. They are new to the model and to me; they are not a
different kind of question.

## 24. Most of the levers I tried on the practice data did nothing

Before fixing the protocol I ran each idea on the old questions, to find out which
were worth carrying to the fresh test. Every figure here is on practice data and
is a reason for a decision, not a result.

| lever | what it did on the 3,000 old passage questions |
|---|---|
| more training questions for the fused score (500 → 1,000 → 2,000) | ranking quality 0.822 → 0.840 → 0.838: flat after 1,000 |
| training on cleaner labels (questions with several reference answers) | 0.838 → 0.860; answered at a 3% promise 39.2% → 57.5% |
| more calibration questions (600 → 1,200 → 1,800 → 2,400) | answered at a 3% promise 6.0% → 21.1% → 39.2% → 46.5% |
| telling the score what type of question it is | no gain (ranking quality 0.838 → 0.834); every type's weight came out near zero |

The training split has one reference answer per question, so a right answer worded
differently is taught to the score as an error. Adding more of that did nothing;
adding fewer, cleaner labels did a lot. And a strict promise is a statement about a
small error count, so it is starved by calibration data long before a loose one
is. Those two went into the protocol. Question type did not.

For the passage-removed setting, where the model is wrong 87% of the time, a fused
score trained on closed-book science questions ranked better than one trained on
passage questions (0.837 against 0.753), and it still could not certify anything:
of the ten answers it was most confident about, four were wrong.

(`bench/levers.py` and `bench/levers_hard.py`; their output is kept in
`artifacts/ablation/levers.log` and `levers_hard.log`.)

## 25. Most of the improvement I measured was a different sample of questions

**Wrong.** Before the fresh test ran I wrote down what I expected: 55-65% of
questions answered under a 3% promise, where version 2 had 39.2%. It came out at
72.8%, and 60.7% under a 2% promise where version 2 had 8.8%. The obvious reading
was that the two changes I had made, more calibration data and a score fitted on
cleaner labels, had worked better than the practice runs suggested.

**Caught.** By not believing a result that beat its own forecast. I reran
version 2's score, unchanged, with version 2's 1,800 calibration questions, on the
fresh questions. Nothing of mine was in that run, and it answered 65.6% at a 3%
promise and 43.9% at 2%.

| share answered | promise 2% | promise 3% | promise 5% |
|---|---|---|---|
| version 2 on its own 3,000 questions | 8.8% | 39.2% | 78.5% |
| the same score and calibration size on the fresh questions | 43.9% | 65.6% | 81.6% |
| the fresh test's result | 60.7% | 72.8% | 84.6% |

So of the 33.6 points at a 3% promise, 26.4 came from asking different questions
and 7.2 from anything I did. The cause is small and specific: among the 30% of
answers the score was most confident about, 12 of 900 were wrong in version 2's
set and 10 of 2,108 in the fresh one (p = 0.017). Sixty random draws of 3,000
fresh questions gave between 54.9% and 71.6% at a 3% promise; none came near
39.2%.

**Changed.** The README's comparison of version 2 with the fresh test is followed
directly by that table and says in bold that most of the distance is not an
improvement. The gain claimed for this round is the last step only.

**Not fixed.** I do not know which of the two samples is the unusual one. They are
the same shuffle of the same dataset, so it should be chance, and a
one-in-sixty chance is not nothing. If the fresh set is the kind one, the
headline numbers are too good by an amount I cannot measure without a third
sample. And version 2's write-up reported 39.2% with a spread over fifty
partitions of one dataset, which made it look far more settled than it was. That
spread says how much the split matters. It says nothing about how much the
sample does.

## 26. The new score was trained on questions about the same articles it was tested on

**Wrong.** The protocol fits the new score on version 2's retired evaluation
questions and tests it on fresh ones. Both come from SQuAD's validation split,
which is 48 Wikipedia articles. Every fresh question is about an article the
score had already seen other questions about. Version 2 had been careful about
exactly this (its training questions come from different articles) and the
protocol gave it away without noticing.

**Caught.** After the run, while checking what else could explain a result that
was better than expected.

**Changed.** Measured it. The articles were split in half; a score was fitted
with the old questions from one half only, and every fresh question was scored
both by a score that had seen its article and by one that had not. Ranking
quality 0.879 against 0.877, and the share answered at a 3% promise 66.9% against
68.3%. No sign that knowing the article helps. A certificate would have been
valid either way, since its calibration and test questions are affected alike;
what was at risk was how well the result carries to a new article.

**Not fixed.** That is a check on 48 articles from one encyclopedia. It does not
say the score would be as sharp on a contract or a medical note.

## 27. Smaller ones, third round

- **A guard that read a field the records do not have.** The check that refuses to
  evaluate on questions the score was fitted on compared passages, and a stored
  record has no passage field. It would have failed on the first real run. The
  test suite hit it first, and also showed that question text is not an identity:
  different questions can share it. The guard compares question ids now.
- **A dataset that repeats itself across its splits.** Five of the science
  questions drawn as "fresh" had the same text as questions already used, from
  another split of SciQ. A test that compares every fresh set with everything
  generated before found them. The loader now skips any question whose text has
  been used, and the fresh sets were drawn after that fix.
- **The fresh test did not run in the order written down.** The passage steps ran
  as soon as the passage questions existed, while the other sets were still
  generating, so that the one graphics card was never idle. That is recorded in
  the protocol's dated list of deviations. No step was run twice.
- **Version 2's write-up was nearly overwritten.** I started editing the README
  for this round before saving the old one. It was recovered from the backup zip
  made at the end of version 2 and is kept at `artifacts/v2/README_v2.md`.
- **A status page for a phone that would have called itself live.** The copy of
  the office page made for reading away from the laptop still carried the
  sentence "read live every 3 seconds", a green "live" badge and the phone's own
  clock, beside numbers that could be hours old, and its log lines included the
  Windows account name in file paths. All four were removed before it was
  published, with tests. It now redraws itself when the laptop sends a new
  reading and says how old the reading on screen is.
- **A progress file ended a four-hour run one dataset early.** The generator
  rewrites a small status file for the status page to read. On Windows a file
  cannot be replaced while another process has it open; the page was reading it
  at that instant, and the refusal went up through the generator and stopped it
  with 2,000 questions to go. The answers already generated were safe, because
  the store is only ever appended to. The status write now retries and gives up
  quietly, with tests. It had run about three thousand times without
  colliding, which is why it looked fine.

## 28. A rule for choosing the tripwire that forgot how long a system runs

**Wrong.** The fourth round added a tripwire: it watches the uncertainty scores
of incoming questions in blocks and stops the system when a block stops looking
like the calibration questions. Before running it I wrote the rule for choosing
its two settings on old data: a candidate is allowed if it raises a false alarm
on unchanged questions in at most 1 run of 50, and among those the one that lets
the fewest wrong answers through after a change wins. The rule picked blocks of
50 questions and an alarm level of 0.001, the most trigger-happy candidate that
passed.

The rule tested for false alarms on a stream of 1,200 questions. Every block is
another chance of an alarm, so a rate measured over 1,200 questions says little
about a system that runs for 2,812, and nothing about one that runs for a month.
On the fresh questions the same settings stopped a working system in 5 runs of
50.

**Caught.** By the experiment's own quiet stream, which the protocol included for
exactly this and whose result I had not thought through when writing the rule.

**Two smaller things in the same experiment.** On the old data the change of
traffic fell exactly on a block boundary (1,200 questions is 24 blocks of 50),
which is the best case for every candidate and which no real change would
arrange. And the headline average, 16 wrong answers let through, includes the 5
runs that had already stopped on a false alarm and so let nothing through; over
the 45 that were still running it is 17.6.

**Not fixed.** The settings were not re-chosen after seeing the fresh result,
because that would be tuning on the test. The rule should have been stated per
question, not per run: "at most one false alarm per so many thousand unchanged
questions". `Abstainer.arm_tripwire` takes the alarm level as an argument and its
documentation gives the measured false-alarm rate, so that whoever deploys it
chooses with the number in front of them. And no setting fixes the two things a
tripwire of this kind cannot do: it stops for harmless changes (it tripped on
science questions with a passage, where the certificate was holding at 4.4%), and
it cannot see a change that leaves the scores looking the same.

## 29. A heat guard that gave up and carried on

**Wrong.** The guard that pauses a run when the graphics card gets warm had a
limit on how long one pause could last, so that a blocked vent could not stall an
overnight run for ever. When the limit was reached it printed a line and
*continued*. For a run someone is watching that is a fair trade. For a laptop
left on charge overnight it is backwards: the one situation in which a pause
fails to cool the card is the one in which the cooling has failed, and that is
when it went back to work. It also treated a temperature it could not read as
"no graphics card, nothing to guard" and ran on blind. Neither had ever
happened. Both had been in the code since the first version.

**Caught.** Not by a test or a reading. The owner said they were going to sleep
and asked for extra care, and reading the guard with that in mind was enough. The
same look at the log showed the card touching 82-83 °C between checks, above the
77 °C pause point, because a check every eight questions leaves time to climb.

**Fixed.** A strict mode, which is now the only one the generator uses: a pause
that has not cooled the card in ten minutes, a reading at or above 86 °C, or
three unreadable readings in a row end the run with a reason, and it resumes
later from where it was. Checks every four questions and a pause point of 75 °C
keep the peak at 76-78 °C. A separate watchdog (`bench/gpu_watchdog.py`), which
imports nothing from the project, ends the job if the card stays at 84 °C. The
analysis has the same strict guard. Tests are in `tests/test_thermal.py` and
`tests/test_round4_tools.py`.

**Not fixed.** The run is slower for it, about 0.6 questions a second where it
was 0.85. And all three layers read the same sensor through the same driver
tool; if that reading is wrong, they are all wrong together.

## 30. Smaller ones, fourth round

- **A report that named itself after its first question.** The pooled set of
  10,914 mixed questions was analysed under the heading `squad_open_fresh`,
  because a report took its name from the dataset of the first record in its
  store, and the pool's first record is a general question. Every number under
  the heading was the pool's. I noticed it on reading the printed summary, an
  hour after writing those numbers into the README from the right file. A report
  is now named after its store, with a test; the label in the two existing
  reports was corrected in place and that is logged in the round's protocol. The
  reports were not regenerated.
- **A side job that was supposed to cost the graphics card nothing.** While the
  card generated answers I ran the mixed-question analysis beside it on one
  processor thread at low priority, with the card hidden from it. The generator
  still fell to about half its pace for half an hour and the card's peak rose
  from 78 to 81 °C: feeding a graphics card is itself processor work, and the
  laptop has one cooling system for both. Nothing was wrong in the results. No
  heavy work runs beside the generator now, whatever it is meant to use.

## 31. A limit of the model that I let stand as a limit of the system

**Wrong.** For four rounds the smallest number in this project was the passage
taken away: 2,000 questions answered from memory, 87.4% of them wrong, and
nothing that could be promised at 20% or 30%. Round 4's table said "the same.
Not attempted", and under it: "The fourth row is a fact about the model and not
about the wrapper." The limits section said a model that does not know cannot be
made to. Both sentences are true, and I used them to stop looking. The questions
were written about paragraphs that sit in the dataset on the same disk. Finding
the paragraph for a question by its words needs no model, no download and no
graphics card. It was available from the first version.

**Caught.** Not by a test. By being told, at the start of this round, that small
numbers remained, and having to write beside each one why it was small. For this
one there was no reason, only the sentence.

**Fixed.** Round 5, part F: each of the 2,000 questions asked with the paragraph
a keyword search returns for it. Wrong unguarded on 30.2% instead of 87.4%; a 5%
promise in all 50 partitions, answering 43.1% with 3.0% wrong.
Part H did the same for the 3,002 science questions answered from memory, whose
dataset ships a paragraph with most of them: wrong on 20.9% instead of 49.5%,
and a 5% promise answering 67.0% where there had been no certificate. With
those looked up, one 5% promise over round 4's mixed set answers 78.0% instead
of 65.6%.

**Not fixed.** The same sentence is still in the table for general-knowledge
questions: "not attempted: there is nothing on this machine to look those
answers up in." That one is true today, because an encyclopedia is not on this
disk and the others' paragraphs were. It is also exactly the kind of sentence
this entry is about, and it should be read as "not done", not as "cannot be
done". And what was measured flatters the fix: these questions were written from
the paragraphs being searched, so a keyword search finds the right one 72.9% of
the time, which it would not for a stranger's wording. The one time it was
tried on six questions in my own words, live, it refused all six, three of
which it had right.

## 32. A grading rule that failed its own test, and a forecast made from the wrong answers

**Wrong, twice.** Round 5 changed what counts as a right answer, for references
that are whole clauses. The first version of the rule was written into the
protocol with a test attached: read 100 of the answers it would newly accept, on
retired questions, and adopt it only if at most 3 are plainly wrong. Four were.
Two were yes-or-no questions answered with a piece of the reference that did not
say yes or no, and one of those read as the wrong one. The rule as I first wrote
it would have marked them right on every question it was ever used on.

The second mistake was the forecast. I had read the 22 answers that round 4's
explanation certificate let through and the grader called wrong, found 15 of
them plainly right, and written down that the new rule would take the unguarded
error on explanation questions from about 34% to between 20% and 27%, and let a
5% promise answer 15% to 35% of them. It took the error to 30.6%, and the
promise answers 8.2%.

**Caught.** The first by the test, which is what the test was for. The second by
the result. The 22 answers were the ones a certificate was most confident
about, and a confident answer is usually right whatever the grader says, so
that is where grading mistakes pile up. Among all the answers the rule changed
90 verdicts in 2,240.

**Fixed.** A narrower rule, written before any further answer was read and
tested on the 90 answers it still accepts among those I had not seen: 2 plainly
wrong, adopted. The protocol allowed no third attempt whichever way that went.
Every answer read, with my verdict, is in `artifacts/round5/grader_audit.json`
and `grader_audit_second.json`.

**Not fixed.** The verdicts are mine, and one reader is one opinion: 21 of the
190 answers read are marked arguable, and someone stricter would fail the rule.
By my own count it accepts about 2 wrong answers in every 100 it adds, in the
direction that flatters. So the old grader is still the default, no earlier
number was regraded, and every explanation result is printed under both.

## 33. A sample size changed twice in a morning

**Wrong.** The science questions to be looked up were written into the protocol
as 3,002, the ones round 4 had answered from memory, with a fallback for heat:
the first N, N fixed before any analysis. By midday the generator was doing 0.4
general questions a second with the card touching 85 C, I reckoned the science
set at two hours, and at 11:53 I used the fallback and fixed N at 1,500. I wrote
the code for a second analysis to make a pool of 9,412 comparable with round
4's 10,914. Then the science questions started, and went through at 0.95 a
second with the card at 78 C: their paragraphs are shorter. I had cut half the
set to save twenty-five minutes, on a pace I had measured for something else.

**Caught.** By the generator's own log, forty minutes after the cut, while it
was 84 questions into the set.

**Fixed.** At 12:36 the protocol went back to 3,002. No answer of the set had
been graded or scored at either change, and both entries say what had been
seen: two figures about the keyword search on the first 1,500. The 1,502 I had
cut then took 35 minutes, not the 25 I wrote down while restoring them: the
second estimate was off as well.

**Not fixed.** A sample size that moves twice in a morning is what choosing a
result looks like from outside, and the only evidence that it was not is the
order of the timestamps in a file I wrote myself. The extra analysis stayed in
the plan as a rerun of round 4's mix, and it gave round 4's figures again
exactly, which is the one useful thing the detour produced.

## 34. Smaller ones, fifth round

- **Times written from memory of the clock.** More than once a protocol entry
  carried a time I had not read off the machine, and it was wrong; one said
  11:56 when the clock said 11:53. The entries are the record of what was known
  when, so a wrong time is a wrong fact. Corrected in place where found; every
  time is now read from the clock by the command that writes it.
- **A pool that would have counted 2,000 questions twice.** The pool of "every
  kind of question" was first written into the protocol as round 4's pool plus
  the 2,000 general questions with a looked-up passage. Those 2,000 are the
  first 2,000 of the 7,029 already in it. Caught on writing the code, before any
  looked-up question existed; the protocol entry of 08:48 takes each question
  once.
- **The laptop is warmer by day, and I spent an hour finding out.** The settings
  that held the graphics card to 78 C through the night let it reach 81 C by
  eight in the morning. When the owner woke and asked for speed I restarted the
  generator four times looking for a faster setting. The generator's own guard
  read 84 C and then 85 C; the watchdog, which cuts only when the card stays at
  its limit, did not cut. None of the settings stayed faster, because the
  cooling and not the setting is the limit. It ended on a more cautious setting than
  the hunt began on.
- **A status card that showed a pooling as a gain.** For about a quarter of an
  hour the status page's round-5 card listed "science with a passage, 3%
  promise" as 4% then, 84% now. Both figures are true and the pair is
  misleading: round 4 had already measured 84% on its own 4,000 questions, and
  this round only showed that the two draws agree. The card says so now.
- **Two figures for one thing.** An analysis prints "base error" for the
  held-out part of its first partition, and I nearly reported 30.8% wrong for a
  set whose own figure is 30.2%. The summary uses the set's.
- **Five analyses at once.** To save time the last pooled analyses ran as five
  processes side by side. Each ran at half the speed it has alone, and for a
  minute the laptop had 0.3 GB of its 15 GB of memory free. Nothing failed, and
  it did finish sooner, but I had started them without checking what one of
  them needs.
- **One question in a thousand, untraced.** Exploring the lookup on training
  questions gave 70.3% for the right paragraph; the question set as built gives
  70.4%. I have not found which question differs. The built set's figure is the
  one used.

## 35. "Nothing on this machine to look in" described my downloads, not the machine

**Wrong.** Round 5 gave every other kind of question a passage to look up and
left the quiz questions where round 4 had put them, with one line in its table:
"Not attempted: there is nothing on this machine to look those answers up in."
The README repeated it as a standing limit: for general knowledge "this
machine has nothing to look in". It read like a fact about a 4 GB laptop. It
was a fact about which files I had fetched. TriviaQA is published with the
Wikipedia pages its questions can be answered from, and I had only ever loaded
its questions.

**Caught.** Not by me. Round 5's report listed 26.1% under "still small" and
called it the same as before, and the check the owner had set on this work
would not take that list as an end. Looking for what had not been tried, the
dataset's own description was the first place I looked and the answer was in
it. Item 31 is the same mistake one round earlier, about the same model: a
limit of what I had tried, written down as a limit of the system.

**Cost.** One round in which the weakest number in the project was reported as
out of reach. With the pages cut into 438,718 passages and round 5's
keyword search unchanged, the model is wrong on 32.3% of 2,500 new quiz
questions where it is wrong on 59.4% of the same questions from memory, and
a 20% promise answers 76.4% of them. From memory the same promise answers
35.1% of these questions; round 4's figure, on its own draw, was 26.1%.

**Fixed.** Round 6, part J, with the count of passages chosen by a rule
written beforehand and every expectation in the protocol. All of the
expectations were too low, which is the same underestimate from the other side.

**Not fixed.** The pages are the ones gathered for these questions, so this is
a lookup in a library that is known to hold the answer. "Nothing to look in"
is now false; "it can look anything up" has not been shown.


## 36. Two rounds charged the model for what belonged to the labels

**Wrong.** Round 4 could not make a 5% promise about "why" and "how" questions
with 3,000 of them to calibrate on. Round 5 read the 22 confident answers the
certificate had been charged with, found 15 of them plainly right, and wrote
that its "real error rate is nearer 1% than the 4.5% it was charged with". Then it mended
the grading rule, got a 5% promise that answers one question in twelve, and
reported that as the result: "Eleven questions in twelve are still refused."
I had the diagnosis in my hand and filed it as a remark about the grader. A
rule has to be narrow enough to pass a reading test, and the first one failed
its test for being too wide; whatever right answers the narrow rule still
fails are left in the data as errors, among the most confident answers, which
is the one place a certificate counts them.

**Caught.** In round 6, and not at once. The remedy I expected to work was more
calibration questions: both draws as one set, 3,144 to calibrate on where there
had been 1,344. It moved the 5% promise from 8.2% answered to 13.4%, issued it
in fewer partitions (39 of 50, from 49), and left the gap to hindsight as wide
as before. Only then were the labels read.

**Fixed.** 234 of the most confident answers read in a shuffled list that did
not show the rule's verdict: all 134 the rule had failed and 100 of those it had
passed. 54 of the 134 are plainly right by a standard written first, and none
of the 100 is wrong. With those 54 labels corrected, one in a hundred of the
set, a 5% promise is issued in all 50 partitions and answers 37.7%. The
certificate that produces, tried unchanged on 407 outside questions whose
labels nobody touched, answers 162 of them with 4 wrong (6 by the frozen rule).
A record can carry a reader's verdict now, and a report says when it rests on
any.

Two things followed, both the same afternoon. The 234 answers were read a
second time by a separate agent shown neither the rule's verdicts nor mine, and
a label kept only where both readings overturn the rule: 49 of my 54, and a 5%
promise that answers 36.3% in all 50 partitions. That is the number the README
uses. And the mixed set, whose confident failures nobody had read either, was
read the same way by two readers from the start: 49 of 176 plainly right by
both, 14 of them on questions with several references each, where I had
expected the rule to be nearly safe. With those labels a 2% promise over the
mix answers 60.4% where it answered 41.0%.

**Not fixed.** Each reading was added after an earlier result was seen, so none
is a planned test. The two readers are the same language model applying one
standard, and one of them built the system; their agreement (217 of 234, 268 of
276) says the standard gives the same verdict twice, not that a person would
give it. For the explanation questions the outside check is 162 answers, and
its 95% upper bound is 5.6%, over the line. For the mixed set there is no
outside check at all: every question of that kind with trustworthy references
was already in use. Fifty-seven explanation answers and 82 of the mixed set's
were held back as arguable by a standard I wrote in a few minutes, some of them
against a reference the passage contradicts. The second reader's brief leaked
my wording for two answers. And only the confident end of two sets has been
read: every other number in this project is still a rule's count.

## 37. Two expectations wrong in the same direction, for the same reason

**Wrong.** Part K: I expected pooling both draws of explanation questions to
give a 5% certificate in every partition answering 15-22%. It answers 13.4% in
39 partitions of 50. Part L: I expected two thresholds to lift the mixed set at
a 2% promise to 43-50%. It is 40.3%, under the one threshold's 41.0% and under
round 4's 44.0%, because the looked-up questions cannot be certified at 2% at
all and are refused whole. At 3% two thresholds answer 58.4% where one answers
64.0%.

Both were remedies that had worked one round earlier, and I carried them over
without asking what had made them work. Pooling science questions helped
because 883 questions were too few; 1,344 explanation questions were not too
few, their labels were wrong. Two thresholds helped at 5% because each kind
could be certified at 5% on its own; at 2% one of them cannot.

**Caught.** By the runs, each of which ran once against an expectation written
down first. That is the protocol doing its job, and it is the only reason these
are on record as wrong and not quietly dropped.

**Fixed.** Part K led to the reading in item 36. Part L is reported as what it
is: no gain in how much is answered, and a finding about what a 2% promise can
cover.

**Not fixed.** By the rule's labels the mix at a 2% promise still answers less
than it did in round 4, whatever the number of thresholds. With the labels of
item 36 it answers more (60.4% under one threshold, 47.1% if each kind is to
keep the promise), and the looked-up questions still get no 2% certificate of
their own: with this model a looked-up passage does not support a promise that
strict.

## 38. The small ones, round 6

Each of these was caught the same day. None changed a reported number. They are
here because the list is of everything, and because three of them are the same
mistake as earlier items.

- **A count I did not take.** The protocol said "about one in seven" of the new
  quiz questions had been asked in round 4. It is 690 of 2,500, more than one in
  four. Corrected in a dated entry the same hour.
- **A time I did not read.** One protocol entry is stamped 15:40 and was written
  at 15:39, two rounds after item 34 said the clock is read before a time is
  written. Every entry since then is stamped from the clock by the script that
  appends it.
- **A number copied instead of printed.** The protocol gives 58.5% for part L at
  a 3% promise; the file holds 0.5845 and everything printed from it says 58.4%.
- **An example list written from memory.** Drafting the protocol entry for part
  O's reading, I listed `fats` for `fat` and `10` for `Ten` among the labels the
  two readers had corrected. Both had been passed by the rule all along. I
  checked every example against the files before the entry was appended, which
  is the only reason it does not say so. The four examples in the README's
  table were checked the same way, against both readings.
- **A brief that showed my hand.** The second reader's instructions for part P
  carried two filled-in format lines whose wording came from the first two
  answers in the list. The second reader noticed and said so. Neither answer is
  among the labels that changed; the later briefs carry no filled-in line taken
  from a list.
- **A report that did not say what it stood on.** A report by kind did not
  record that some of its labels had been read, though the README said every
  report does. It does now; the two files of part O were written before the fix
  and say it only in their name.
- **Twenty-three minutes of the wrong machine.** I started the from-memory quiz
  analysis on the CPU beside the generation without working out how long its
  entailment model would take on one quiet thread: two hours, it turned out,
  with the heat halving the generator's speed meanwhile. Stopped before it wrote
  anything, and run on the GPU after the generation instead.
- **Code that no test had run.** `by_lookup` read a field a record does not
  have. The toy end-to-end test stopped it before any real question reached it,
  which is what that test is for.
- **Tests that need the card, started while the card was busy.** At the end I
  ran the whole test folder without the flag that leaves out the 20 tests that
  load the real model, while the from-memory analysis held the GPU. The first of
  them ran out of memory and the run stopped there, 23 tests in. The analysis
  went on undisturbed. The model-free suite was then run on its own, and the
  real-model tests after the card was free.
- **A script that looked for its stored judgements in the wrong folder.** The
  last script of the round did not say where the round keeps its entailment
  judgements, so its first run found none and began judging 7,000 answers again
  on the processor: the wrong machine again, a few hours after the bullet
  above. Seventeen minutes, stopped before it wrote a result. Pointed at the
  right folder, the same run took about a minute.
- **A question put to the user that ten minutes of measuring could answer.**
  With the round reported, I listed three things that might move the numbers
  still small, all of them work for the graphics card, and asked which to do.
  One of them was "more quiz questions to calibrate on". Whether that would
  help was already answerable from stored answers: run the same analysis with
  80% and 90% of the questions calibrating in place of 60%. It took ten minutes
  on the processor. A 3% promise on quiz questions goes from 9.5% to 28.6%
  and 30.3%, under a ceiling of 42.5%, so more questions could add about 12
  points at 3% and little anywhere else. The column that pointed there, what
  hindsight would have answered, had been in the round's own tables all along.
  And the measurement was itself made after the results were seen, so it was
  then put to a test written down first, on 1,000 quiz questions no
  certificate had seen: a 3% certificate answered 321 of them, as the
  narrowed splits said it would, and 13 of those answers were wrong, 4.0%,
  which is a point over the promise. Within noise, and not what the narrowed
  splits had shown (1.8%). The number to trust is the one from the test.

## 39. "Most questions are not close calls," twice

**Wrong.** Round 7 tried two rules for deciding a question on the cheap signals
alone and drawing the ten samples only when they left it open. For each I
wrote down first that it would pass its gate on at least four kinds of question
of five. Each passed on one, and not the same one: the band of part B on quiz
questions, the per-promise cuts of part C on science questions with a passage
looked up. Two of my three expectations about where the time goes were wrong as
well: the self-checks are cheap, and the samples cost more than I guessed on long
prompts.

The first two came from a true statement used for the wrong question. Most
questions are not close calls, so most questions could be decided early. But a
strict promise is not decided by most questions. Its threshold sits among the few
answers the score is surest of, which is exactly where an early decision's
mistakes are placed, and where no threshold can remove them. I had measured how
often early decisions disagree (about a quarter of a percent) without asking how
much error a 2% promise has room for (a little over one percent of all
questions, at the coverage it reaches).

**Caught.** By the gate, both times, on runs that went once against numbers
written down first. Part C's estimate of how many questions it would send on to
the full score held to within a few points on every kind. The failure was in
what those decisions cost, not in how they were measured.

**Fixed.** Nothing to fix in the code: the full score stays for every
certificate, and the early-decision rule is kept only as an option. No third
variant was tried on the same questions.

**Not fixed.** Each question still pays for its samples: 1.5 seconds with a
passage and 3.1 with three looked-up ones, as measured in part A, most of it the
meaning comparison on the processor. Part D takes 15 to 19% off that comparison
without changing one judgement. Nothing so far takes off the samples.

## 40. The small ones, round 7

- **A model name where a folder was meant.** The timing script loaded the model
  by its hub name, which on this machine has no weights behind it, and stopped at
  once. Pointed at the local folder.
- **A long job started the wrong way.** I started the timing script detached from
  the shell instead of as a tracked background job, so nothing would have told me
  when it finished. Stopped and started again as a tracked job.
- **A work queue that did not know "waiting".** The step for the domain waits on
  the owner, and the queue only knew "to do", "doing" and "done", so marking it
  raised an error. It now has "blocked", which the next-step rule skips, with a
  test.
- **A separator I nearly removed.** Moving the code that names a live question
  into a helper, I wrote the name as question followed by passage. The original
  puts an invisible separator character between them, and that name seeds the ten
  samples, so every live question would have drawn different samples from before.
  The edit refused to apply, because the text it was given did not match the
  file. That is how I saw the character. The helper keeps it.
- **A test that checked my made-up threshold.** The first version of the lazy-path
  test also checked which of three fake questions a certificate answers. That
  depends on where calibration puts a threshold among invented scores, not on
  anything the test is about. Removed. The test checks only which questions draw
  samples.

## 41. The small ones, round 8

- **Embeddings kept under the wrong name.** The meaning reader kept each passage's
  embedding under the passage's number in its library, and one reader served three
  libraries in turn. So the science questions were scored against SQuAD paragraphs
  that happened to share their numbers. The run finished and printed a verdict:
  meaning search 44 points worse on science texts. Two things gave it away: a
  number too bad for any meaning search (the right text first for 8% of questions)
  and a time too short (32 ms a question, where SQuAD's took 428, because almost
  nothing was being encoded). The run was set aside as void before anything was
  read from it, the reader now keeps embeddings by their text, with a test, and
  the measurement ran again unchanged. In the valid run meaning search still loses
  on science texts, by 14 points, not 44.
- **A count I wrote without looking.** Round 8's first registration said "the first
  2,000 questions" of a training store that holds 1,000. All 1,000 were used, and the
  outcome says so.
- **The same wrong start, a second time.** I started the Wikipedia index build with a
  plain `&`, detached from the shell, as round 7 had started its timing script, and
  item 40 says that is the wrong way. Caught the next minute: stopped, its five
  half-written shards set aside (not deleted), started again as a tracked job. A
  build that refuses to start beside a half-written file is what made it safe.
- **A size guessed from the biggest corner.** I estimated the first Wikipedia file
  at six million passages from its first 1,000 articles, which are the oldest and
  longest in the encyclopedia, and nearly cut the registered build check down to
  match. The build itself said 21 shards, at most 1.38 million. The check stayed as
  registered.
- **A refusal where a rule was needed.** The index writer refused any word counted
  more than 255 times in one passage, a limit I had tested for but never met. Wikipedia
  met it in its second file, in a table of numbers, and the build stopped there. It
  now counts such a word 255 times and records how often it did. The script that runs
  the build had also hidden its own failure behind the exit code of the `tail` that
  followed it, so the stop showed as a success. It now reports its own exit code.
- **A dropped line the downloader did not expect.** The Wikipedia download stopped on
  its sixth file: the connection closed 7 MB into a 16 MB piece, and Python reports
  that as `http.client.IncompleteRead`, which is not one of the network errors the
  retry loop caught. Five files were complete and checked; the sixth was resumed from
  its list of written pieces once the loop caught that error too. The launch line
  had the same `; tail` the build's had, so this stop also showed as a success; I
  found it by reading the log, not from the exit code. The restart has no `tail`.
- **Tests run beside a timing.** While the full-Wikipedia measurement's keyword step was
  running (03:30 to about 03:45), I ran 140 unit tests on the same processor for six
  minutes. That step's seconds a question are therefore slower than the step alone, and
  are reported only as the cost of the batch. The measurement's own one-question timings,
  taken at its end with nothing else running, are the numbers to quote.
- **A library I did not look inside.** I chose the `wikimedia/wikipedia` 20231101.en dump
  because it was the standard English Wikipedia on the hub. I checked every file's checksum
  but not whether the encyclopedia was all there. It is not: "New York City", "Detroit" and
  "Energy" are among the missing articles, a fault reported on the dataset's own page. I
  found it only because SQuAD's result was far below my guess and I went looking for a bug.
  Part D's numbers stand as a measurement of this copy, and they say so. Before a library is
  trusted, a few dozen well-known titles should be looked up in it.
- **Science, guessed from the wrong side.** Part E's registration expected science
  questions answered from Wikipedia to be wrong 35 to 50% of the time, "because many
  science answers are known from memory". They were wrong 67%: a passage that does not
  hold the answer does not leave the model to its memory, it pulls it away. The same
  800 questions with no passage at all were wrong 49%. The expectation for quiz
  questions at a 5% promise was also written against hindsight coverage, a far more
  generous measure than the one part E reports; the outcome compares like with like.

## 42. The small ones, rounds 9 and 10

- **A heat limit the baseline would have failed.** Round 9's rule let the 3B model through
  only if it stayed at or below 78 C, because the 1.5B model "peaks at 76 to 78". Under
  the same guard in the same pilot, the 1.5B model peaked at 80 C: the guard reads the
  card every four questions, and four questions of sampling carry it 5 to 7 degrees past
  the point where it pauses. The 3B model peaked at 82 C and failed that condition, but
  it also failed the one about being right, which decides on its own. A limit should be
  checked against the thing it is compared with before it is written down.
- **A broad `except` that took a full memory for a missing signal.** The fused score
  leaves out a signal that a set of questions cannot supply, by catching any error a
  member raises while it is fitted. The first test run of round 10's analysis went
  alongside four Wikipedia lookups and a generation run, with under 1 GB of memory
  free, and the two activation probes dropped out of the score without a word. The
  script's own check (the full score must use both probes) stopped it before anything
  was reported. Running out of memory now stops the fit instead
  (`tests/test_fused.py::test_running_out_of_memory_is_not_a_missing_signal`), so a
  score can no longer change shape because of what else the machine was doing.

## 43. A shift I named and did not look into

Round 10's protocol says, before any answer existed, that the new SQuAD questions come
from the training split, "on which the model is wrong more often: 15.2% on
`squad_open_train` against 9.4% on `squad_open`", and calls the certificate test "a test
under a shift nobody planned for". I wrote down the size of the shift and not its
cause. The cause was in the data files the whole time: a validation question in SQuAD
lists several accepted answers, a training question lists one. Graded the same way,
one answer each, the validation questions come out 14.7% wrong, close to the training
split's 14.2 to 15.2%: most of the difference was the key, not the model. The shipped
certificate was then refuted on those questions (7.6% wrong against a promise
of 5%), and the same certificate on its own calibration questions, graded against one
answer each, gives 7.85% (`bench/round10_references.py`).

Two things followed from not asking. My expectation for the certificate (that it
would hold) was wrong for a reason I could have found in one line of code. And my
expectations for how much SQuAD would answer (70 to 85% at 5%) were taken from the
validation split, beside an expected error rate (12 to 16%) taken from the training
split, without noticing that the two came from different answer keys. The registered
result stands as it is: the certificate was refuted, and that counts against abstain.
The fix is in what a certificate says about itself. Since week 5 it records the answer
key it was calibrated under (`eval.correctness.answer_key`: answers accepted per question,
share accepting more than one), and `abstain check` says when the questions it is given
were graded against a different one (`tests/test_cli.py::TestAnswerKey`).

## 44. A signal that was never there, and a shortage that looked like one

**Wrong.** `Fused` leaves out a signal that a set of questions cannot supply, such as a
passage check on questions with no passage. That rule hid two different faults in round 11.
First, a model reached over HTTP stores its prompt as the conversation in JSON, with escaped
line breaks. `passage_of` looked for a literal line break before "Question:", found none, and
decided that every 3B passage question had no passage. The three passage signals
(`grounding`, `grounding_contradicted`, `not_in_passage`) came out empty on every connector
certificate. Second, with a model loaded on the 4 GB card, the entailment judge ran out of card
memory. `Fused` only treated Python's own `MemoryError` as a shortage, not torch's
`OutOfMemoryError`, so that loss looked like a signal the data could not supply.

**Caught.** By comparing the weights of the 3B and 1.5B scores when I wrote round 11 up: 12
signals against 15, on the same questions. The setup run that printed "ensemble: could not be
fitted (OutOfMemoryError ...)" was what sent me looking. Neither fault raised an error, and
every promise held through both.

**Cost.** No promise was broken. The 3B's passage certificates answered less than they could:
75.6% at 5% instead of 82.3%, on the same stored answers. The registered comparison with the
1.5B was not like for like, and that could not be seen from the protocol. The rescored numbers
are a second look at questions already looked at, and are labelled as one.

**Changed.** `passage_of` reads a connector's conversation
(`tests/test_signals.py::TestPassageRecovery`). `Fused` raises on torch's out-of-memory error
as it does on Python's (`tests/test_fused.py`). `abstain setup` unloads a model loaded here
before it fits the score. The rule worth keeping: when a signal is left out, it is now visible
in the weights, and two certificates of the same kind should be compared signal by signal.

## 45. The small ones, round 11

- **A script that carried on after it was stopped.** Claude Code stopped a background shell
  for low memory. I stopped the programs it had started and told the owner nothing else was
  running. The shell script itself was still alive, and it ran two more steps on the GPU for 14
  minutes, without the watchdog I had stopped. The card reached 86 C, the heat guard's stop
  limit. Now, after any stop, the script is ended first, and its log is read a minute later
  before anything is said about what is running.
- **A reload check that ended with exit code 127 and wrote nothing**, at the moment I was
  stopping its server. The cause is not established. It was run again later and passed.
- **My check script loaded a second copy of a model** beside the first, ran out of card memory
  and printed a traceback. It now frees each model before the next. It was not abstain's
  fault, but `abstain.load` on a small card has the same limit: one local model at a time.

## 46. A run I said was going had been stopped for forty minutes

**Wrong.** At about 22:00 on 2026-11-08 I told the owner that round 12 was running. It had been
stopped at 21:56:43, by this project's own memory guard, with 77 answers stored. I found out at
22:37, when the owner asked whether anything was going. My background check counted any Python
process as the run, and the guards and the recorder that run beside it are Python too.

**Cause of the stop.** Ollama runs a model in `llama-server`, which keeps past prompts in the
laptop's memory to save recomputing them, up to 8,192 MiB by default. On this laptop that is more
than is free. Free memory fell from about 1,100 MB to under 300 MB in four minutes, and the guard
did what it is for.

**Cost.** Forty minutes, and a false report to the owner. No answer was lost and nothing measured
changed: the run resumes from what is stored, and the answers before and after come from the same
model and prompts.

**Changed.** The check names the run itself, by its command line, not by its language. The
hourly task that resumes work after a stop does the same, and leaves the helpers out. Ollama's
prompt store was limited to 1 GB, and later turned off (entry 47). The rule: "is it running" is
answered by the thing's own name and its own output, read after the question is asked, never by
something that looks like it.

## 47. The small ones, round 12

- **A memory margin measured in one phase and assumed for all.** After the first stop I limited
  Ollama's prompt store to 1 GB and measured about 1.4 GB staying free, during the passage answers.
  After the passage certificates the run kept the entailment judge loaded, and the margin fell
  to under 1 GB. At 01:14 on 2026-11-09 something took 800 MB in 15 seconds and the guard stopped
  the run a second time. No answer was lost. The store is now off (`LLAMA_ARG_CACHE_RAM=0`), which
  frees about 1 GB at the same speed. A margin is measured in every phase of a run, not the first.
- **A restart rewrote certificates that should have been frozen.** `bench/round12_ollama.py generate`
  ran `abstain setup` again on every restart. At 01:17 that rewrote the three passage certificates
  from the stored answers. They came out byte for byte the same, and no unseen answer existed
  yet, so nothing was affected. But a second restart, after unseen answers existed, would have
  rewritten all five. Before that restart the script was changed: it checks every certificate
  against fingerprints taken when they were issued, stops if one differs, and never runs setup
  again.
- **Finishing times that did not say what they depended on.** Each time I gave the owner one, it
  assumed the laptop stayed on and awake. It was shut down for a night with 960 unseen answers
  stored, and the next afternoon it slept three times mid-run. The sleep blocker stops idle sleep
  only. Nothing was lost either time, but the times were wrong by a day. An estimate now says what
  it depends on.
- **Every certificate loaded its own entailment judge.** The reload check loads five certificates
  in one process. `abstain.load` built a judge, about 1 GB, for each, and free memory fell in steps
  to 389 MB, 89 MB above the guard's floor. Nothing was stopped and the ten answers were as
  expected. `abstain.load` now keeps one judge for each judge model and device; the check run
  again never had less than 2.18 GB free. Round 11's reload check loaded its four certificates
  the same way, and I did not look at its memory.
- **Two predictions about Ollama were too close to round 11.** I expected each view within 10 points
  of round 11's and accuracy within a point or two. Passages at the 5% promise came 10.4 and 14.1
  points lower than round 11's second look, and from memory the model was wrong 4.2 points more
  often. The same weights in another quantisation and engine are another model; I wrote that in
  the protocol and then predicted as if they were not.
- **A bare test run loaded the real model on the processor.** After the write-up I started the
  whole suite with the card hidden and without leaving out `tests/test_backend_integration.py`.
  Those tests are for the card; on the processor the model took 6.4 GB and free memory read
  25 MB at 18:45 on 2026-11-10. The memory guard saw it and had nothing to end, since it ends
  only the round's own jobs. I stopped the run two minutes after starting it; nothing else was
  running and nothing was lost. Those tests now skip when no graphics card is visible, so the
  bare command is safe, and the suite is run the way the plan writes it.

# Round 8: better reading

Written 2026-10-27, at 00:59. Nothing of this round has been run. The plan it belongs to is
`ROADMAP.md` (week 2).

## Why there is a round 8

Round 7 found that the samples cannot be skipped at the strict promises, so the way to answer
more is not a cheaper score but a better passage. Every looked-up kind so far searched a library
built for its questions: SQuAD's own paragraphs, SciQ's own supporting texts, and the Wikipedia
pages TriviaQA gathered for each question. A real system has a library nobody prepared. Round 8
builds a search that can look in one (English Wikipedia, if the owner agrees to the download) and
measures, on training questions only, how often what it returns holds the answer.

## Part A: an index that fits (registered now, before it runs)

`src/abstain/library.py`: BM25 on disk in shards of at most 65,536 passages, three bytes a
posting, with the same words, constants and statistics over the whole library as the in-memory
index (`retrieval.Paragraphs`). It has no new dependency.

**The check, `bench/round8_library_check.py`, once.** The 10,033 TriviaQA pages already on this
machine, cut into passages exactly as for round 6, indexed both ways; the first 2,000 questions
of `trivia_lookup_train` looked up both ways, joining three passages as round 6 does.

**The gate.** The same best passage and the same three joined passages for every question, except
where the two best scores differ by less than 1e-4 (a tie that float rounding may break either
way), and every such exception is listed. Reported beside it: the index's size on disk per
passage and per posting, the time to build, and the time per question. Those decide whether
English Wikipedia fits in the disk this laptop has left (30 GB at the start of the round).

**What I expect.** No exception at all; about 3 bytes a posting and 60 to 80 postings a passage;
under 50 ms a question for this library.

## Part A: outcome (2026-10-27, 01:02)

`artifacts/round8/library_check.json`. **No difference**: the same best passage and the same three
joined passages for every question, with no tie to excuse. The protocol said the first 2,000
questions of `trivia_lookup_train`; that store holds 1,000, and all 1,000 were used. 438,718
passages in 7 shards, 22.7 million postings (51.8 a passage), 89.6 MB on disk: 3.94 bytes a
posting, not 3, because each shard also stores its own word list and where each word's
postings begin. Built in 28 s (the in-memory index: 37 s); 13.8 ms a question (in memory: 17.3).

Two of my three expectations held (no exception; under 50 ms); postings a passage were fewer
than I guessed, bytes a posting more.

**What it says about English Wikipedia.** At about 4 billion words and the same 52 postings per
90-word passage, an index of all of it would hold some 45 million passages and 2.3 billion
postings: about 9 GB in this format, beside the 11.6 GB download. That does not leave room on this
disk for the week-3 models, so the library's size is the owner's decision, not mine.

## Part B: keyword and meaning (registered 2026-10-27, 01:03, before any line of it is written)

**The libraries.** The three searched in rounds 5 and 6, on disk as in part A: SQuAD's 20,958
paragraphs, SciQ's 12,241 supporting texts, and the 438,718 passages of the TriviaQA pages.

**The questions.** Training questions only: the 1,000 of `squad_lookup_train`, the 800 of
`sciq_lookup_train` and the 1,000 of `trivia_lookup_train`, rebuilt from their datasets with the
paragraph each was written from (SQuAD, SciQ) or the pages it came with (TriviaQA), so that a
lookup can be said to have found it.

**Three ways to rank**, each over the 50 best passages by keyword:

1. *keyword*: BM25, as today;
2. *meaning*: the cosine between the question and the title and passage, embedded by
   `all-MiniLM-L6-v2` (already on this machine, nothing downloaded);
3. *both*: reciprocal-rank fusion, 1/(60 + keyword rank) + 1/(60 + meaning rank), with the
   constant everyone starts from.

**Measured.** For each library, the share of questions whose handed-over text contains an
accepted answer word for word: one passage for SQuAD and SciQ, three for TriviaQA, as the rounds
that searched them chose. Beside it: the own paragraph ranked first (SQuAD, SciQ), the best
passage from an own page (TriviaQA), and milliseconds a question.

**The rule, fixed now.** The first number is the one that decides. A way replaces keyword only if
its mean over the three libraries beats keyword's by at least 2 points on both halves of the
questions (the first and second half of each store, in stored order), and it loses no more than
1 point on any one library. If both qualify, the one with the higher mean over all the questions.

**What I expect.** Meaning alone helps the quiz questions, which were not written from the text,
by 3 to 8 points, and hurts SQuAD, whose questions share many words with their paragraph. Both
together gain 2 to 5 points on the mean and pass the rule.

## Part B: the first run is void (2026-10-27, 01:26)

The first run finished at 01:25 and is set aside as `hybrid_void_cache_bug.json` / `.out`. It
kept each passage's embedding by the passage's number in its library, and one reader served all
three libraries in turn, so a science question's candidates were scored with the embeddings of
SQuAD paragraphs that happened to have the same numbers (the science run took 32 ms a question
where SQuAD's took 428, because it encoded almost nothing). The meaning way's numbers for SciQ
(32.5% against keyword's 76.5%), and in part for TriviaQA, are therefore not measurements. SQuAD
ran first and was not affected. The reader now keeps embeddings by their text, with a test.
Nothing else changes: same questions, same rule, same expectations. Run again once.

## Part B: outcome (2026-10-27, 01:52)

`artifacts/round8/hybrid.json`, `hybrid.out`. The rebuild check held: on every library the keyword
way handed over exactly the text the stored records were generated with. Share of training
questions whose handed-over text contains an accepted answer (keyword / meaning / both):

| library | keyword | meaning | both |
|---|---|---|---|
| SQuAD paragraphs (1,000) | 72.9% | 65.9% | 74.4% |
| SciQ texts (800) | 76.5% | 62.1% | 71.8% |
| TriviaQA pages, three joined (1,000) | 74.3% | 75.9% | 77.4% |

**By the rule, keyword stays.** Both together gain nothing on the mean (+0.1 and -0.2 points on the
two halves) because they lose 4.7 points on SciQ; meaning alone loses 7.4 and 5.8. Meaning
costs about 0.3 to 0.7 s a question on the processor.

My expectations: meaning alone helps the quiz questions by 3 to 8 points (it helped by 1.6: below
the range); it hurts SQuAD (it did, by 7.0); both together pass the rule (they did not). Science
texts are where the general-purpose encoder does worst: a science question and its textbook
paragraph share the subject's terms, which keyword search rewards.

**Seen after the fact, not a result:** on the quiz questions, the kind not written from the text
and the kind an unprepared library will mostly serve, both together put the answer in the text for
3.1 points more questions and an own page first for 6.5 points more, on both halves. If the
Wikipedia library goes ahead, "both" is registered as a candidate there before anything is
measured on it, judged on its own questions; it is not adopted here.

## Part C: does the lookup know when it missed? (registered 2026-10-27, 02:03, before any line of it is written)

Part B kept keyword search. A meaning reader can still be useful as a witness: if the passage the
keyword lookup handed over does not mean what the question asks, the answer read from it is more
likely wrong, and that is known before the model answers.

**Two signals**, read from the best passage the keyword lookup returned (the one the stored records
were generated from, as part B checked) and the other 49 of its 50 best:

- `lookup_meaning`: 1 minus the cosine of the question and that passage (with its title), by
  `all-MiniLM-L6-v2`;
- `lookup_meaning_rival`: the highest cosine among the other 49 minus that passage's cosine (above
  zero when the meaning reader would have preferred another passage).

**The test, `bench/round8_witness.py`, once.** On the three looked-up training stores
(`squad_lookup_train`, `sciq_lookup_train`, `trivia_lookup_train`), each kind on its own: the
registered fused score, and the same with the two signals added, scored five-fold out of fold with
the folds of round 7 (stratified, shuffled, seed 0). The fused score without them must reproduce
round 7's out-of-fold scores (`artifacts/round7/oof_<set>.npz`), as a check. Cached judgements
only; no evaluation question.

**The rule, fixed now.** The decider is the area under the ROC curve of the out-of-fold score for
telling wrong answers from right ones. The signals join the fused score if the area rises by at
least 0.005 on at least two of the three kinds and falls by more than 0.002 on none. Reported
beside it: what hindsight would answer at promises of 5% and 10%.

**What I expect.** Small: the area rises by 0.002 to 0.01, most on the quiz questions, and the rule
is met on at most one kind, because the keyword lookup's own two signals and the passage check
already say much of this.

## Part D: English Wikipedia as the library (registered 2026-10-27, 02:29, while it downloads, before any of it is read)

The owner agreed to the download at 02:2x. `wikimedia/wikipedia`, snapshot `20231101.en`: 41 files,
10.83 GiB, each checked against the SHA-256 the hub publishes (`bench/fetch_parallel.py`, log in
`artifacts/round8/fetch_wikipedia.log`), kept in `data/wikipedia/`.

**The index.** Every article cut into passages exactly as the TriviaQA pages were
(`retrieval.passages_of`, about 100 words), each indexed with its title in front by
`library.LibraryWriter` (format 2: one memory-mapped file per array), one writer per file,
several files at once. Text is not copied: a passage is read back from its file when handed over.

**First, a check of the build** (`bench/round8_wikipedia_check.py`): the first file indexed both
ways, by the on-disk writer and by the in-memory `Paragraphs`, and the 1,000 `trivia_lookup_train`
questions looked up in both; the same rule as part A (no difference except a tie under 1e-4).

**The measurement** (`bench/round8_wikipedia.py`, once, on the whole library). The same training
questions as part B, the same measure (the handed-over text contains an accepted answer), the same
number of passages joined (SQuAD and SciQ one, TriviaQA three), compared with part B's keyword numbers
on the prepared libraries (72.9%, 76.5%, 74.3%). Two ways: keyword, and both (keyword and meaning
fused over the 50 best, as part B). Both replaces keyword for this library under part B's rule: a
mean over the three kinds at least 2 points higher on both halves, and no kind more than 1 point
lower. Reported beside it: seconds a question, the index's size, the build time; and, for SQuAD
and TriviaQA, how often the best passage is from the question's own article or pages.

**What I expect.** A library nobody prepared is harder: SQuAD 55 to 65% (the paragraphs were
written in 2016 and have been edited since, among 45 million passages), SciQ 40 to 55% (its
supporting texts are from science textbooks, not Wikipedia), TriviaQA 65 to 75% (quiz answers are
mostly encyclopedia facts). Both helps here more than on the prepared libraries, and passes the rule.
An index of about 9 GB, a build of one to three hours, and under 2 s a question.

## Part C: outcome (2026-10-27, 02:30)

`artifacts/round8/witness.json`, `witness.out`. The check held: without the two signals the fused
score reproduced round 7's out-of-fold scores on all three stores, and every fold used both signals.
Area under the ROC curve, fused / with the meaning signals: SQuAD looked up 0.8973 / 0.8990 (+0.0017),
SciQ looked up 0.9084 / 0.9070 (-0.0014), TriviaQA 0.9071 / 0.9066 (-0.0005). **They do not join the
fused score**: no kind gains 0.005. Hindsight at 5% moves by -2.5, +0.6 and +0.7 points, at 10% by
+1.9, -0.4 and -0.7: noise around nothing. My expectation (gains of 0.002 to 0.01, the rule met on at
most one kind) was right about the rule and too hopeful about the gains. What the meaning reader knows
about a missed lookup, the keyword lookup's own two signals and the passage check already say.

## Part D: a rule added to the index while it is being built (2026-10-27, 02:35, before anything is measured)

The first build stopped on file 1: a passage where "125" occurs 360 times (a table of numbers
written with commas and no spaces is one word to the passage cutter and hundreds of words to the
index). A count is one byte, so the writer now counts a word at most 255 times in one passage and
records how many postings that touched (`capped`, per shard and in the manifest). BM25 has long
saturated at that count. File 0 had no such passage and is kept as built; the libraries of parts A
to C had none either (the writer would have stopped on them), so nothing measured so far changes.
The build check on file 0 stays as registered: the whole first file (1.38 million passages at most,
not the six million I had estimated from its first row group, which holds Wikipedia's longest articles).

## Part D: the build check's outcome (2026-10-27, 02:42)

`artifacts/round8/wikipedia_check.json`, `wikipedia_check.out`. **It holds.** The first file,
1,323,839 passages in 21 shards (67.2 million postings, 261 MB on disk, 3.9 bytes a posting),
indexed both ways: the 1,000 `trivia_lookup_train` questions found the same passage, title and
number in both, with no difference at all, not even an excused tie. Building took 116 s on disk and
137 s in memory; a question took 56 ms on disk and 61 ms in memory. The on-disk index is the one the
whole library is built with, so the measurement runs on it.

## Part D: the library is built; the measurement starts (2026-10-27, 03:30)

All 41 files fetched, each matching the SHA-256 the hub publishes (`fetch_wikipedia.log`), 10.83 GiB.
Indexed (`wikipedia_build.log`, `data/wikipedia/index/library.json`): **37,601,066 passages,
1.86 billion postings, 592 shards, 6.81 GB on disk**, 54 minutes from the first file to the manifest
(two files at a time, paced by the download). 18 postings were capped at 255 (part D's added rule).
My expectation said about 45 million passages and 9 GB: the encyclopedia's later files hold
shorter articles than its first.

`bench/round8_wikipedia.py` is the registered measurement, written while the files downloaded.
Before this run it was tried once end to end in the scratch folder, on the build check's
one-file index and the first 30 questions of each kind, to find mistakes in the plumbing: it ran
cleanly. That trial printed numbers, which I saw (on 1/41 of the library and 90 questions they say
nothing about this measurement). Nothing in the rule, the questions or the measure changed after it;
the only change to the script was one more output, the order "both" gives each question's
candidates (`wikipedia_orders.npz`), kept so that stores can be built from these lookups later
without searching again. Run once now, four processes for the keyword step.

## Part D: outcome (2026-10-27, 04:30)

`artifacts/round8/wikipedia.out` (and `wikipedia.json` when the run's last step, the quiz kind's
one-question timing, has written it). Share of training questions whose handed-over text holds an
accepted answer, over all of English Wikipedia (keyword / both), beside part B's keyword number on
the library prepared for them:

| kind | prepared, keyword | Wikipedia, keyword | Wikipedia, both |
|---|---|---|---|
| SQuAD (1,000) | 72.9% | 23.1% | 26.2% |
| SciQ (800) | 76.5% | 27.6% | 31.8% |
| TriviaQA, three joined (1,000) | 74.3% | 72.5% | 76.5% |

**By the rule, both replaces keyword for this library**: mean gain +3.3 and +4.2 points on the two
halves, and every kind gains (the smallest gain is 3.1 points). The best passage is from the
question's own article for 12.2% / 14.2% of SQuAD questions and from its own pages for 21.9% / 32.9%
of quiz questions.

My expectations were wrong for two kinds out of three: SQuAD 55 to 65% (it is 23 to 26%) and SciQ 40
to 55% (28 to 32%). Questions written while reading one paragraph ("what did the band do next?") are
hard to find among 37.6 million passages, and science textbook paragraphs are not in an encyclopedia;
quiz questions, not written from any text, lose almost nothing. Right: the quiz range, and both
passing the rule. A sanity check for bugs (is the own article among the 50 candidates?) is still to
do. One question at a time (median): keyword 5.1 s (SQuAD) and 3.0 s (SciQ) when its postings are read
from disk first, both 2.3 s and 2.0 s; these are not comparable between ways, because both ran second
on each question and found the postings already in memory.

## Part E: what a library nobody prepared costs the certificate (registered 2026-10-27, 06:25, before any `*_enwiki_train` store exists)

Part D measured how often the text handed over holds the answer. That is not what a reader of
abstain cares about: they care how much gets answered under a promise. Part E measures that on
training questions only; no fresh set is touched.

**The stores.** `squad_enwiki_train` (1,000), `sciq_enwiki_train` (800), `trivia_enwiki_train`
(1,000): the same questions as `squad_lookup_train`, `sciq_lookup_train` and `trivia_lookup_train`
in the same order, the text handed over the one part D's chosen way (keyword and meaning together)
returns from all of English Wikipedia (one passage; three joined for quiz questions), read back
from part D's kept candidates. Generated once with `bench/generate_all.py --only ... --window 4
--pause-at 75 --resume-at 68 --stop-at 86`, the watchdog at 84 C, ten samples as always.

**The measurement.** `bench/round8_enwiki.py` as written before this entry, once. For each kind,
on the prepared store and on the Wikipedia store alike: the registered fused score five-fold out
of fold (round 7's folds), and from it the error if everything were answered, the area under the
ROC curve, and over 50 partitions (60% calibrating) the share answered, the error of what is
answered, and how often the promise is certified and refuted, at 2, 3, 5, 10 and 20%. On the
prepared stores the scores must reproduce round 7's out-of-fold scores or the run stops.

Out-of-fold scores make these numbers an estimate of cost, not certificates. **Nothing in part E
is a gate**: it decides nothing about what ships. It says how much of rounds 5 and 6's lookup
results came from libraries built for the questions, which every write-up must then say.

**What I expect.** Wrong if everything were answered: SQuAD from 36.8% to 65 to 75% (the answer
is in the text for 26% instead of 73%, and the model is wrong about 80% of the time when it is
not); SciQ from 21.6% to 35 to 50% (many science answers are known from memory); quiz from 32.6%
to 28 to 36% (part D's share is about the same as the prepared library's). The ROC area falls
on SQuAD (to 0.83 to 0.88) and stays within 0.02 on quiz. At a 5% promise (hindsight on the
prepared stores: 26.7 / 67.5 / 47.0%): SQuAD answers under 10%, SciQ 25 to 45%, quiz 40 to 50%.

## Part D: the sanity check of SQuAD's low share (added 2026-10-27, 06:26; a bug check, not a result)

`bench/round8_own_article.py`, `artifacts/round8/own_article.json`. Reads the 50 keyword
candidates part D kept and asks where the question's own article (pages) is. The share with the
own article first is exactly part D's keyword `own_first` (SQuAD 12.2%, quiz 21.9%), so the
read-back of passage numbers and titles agrees with the search. Own article among the 50: SQuAD
34.5%, quiz 68.8%; among the best 10: 26.3% and 55.6%; when found, its median rank is 3 for both.
Its exact title exists in the library for 53.9% of SQuAD questions and 81.6% of quiz questions
(an exact, case-blind title match, so renamed articles count as missing: a lower bound). Reading
it: no sign of a broken index. SQuAD's low share is partly titles that changed or vanished since
2016 and mostly questions written from one paragraph, whose words point to many articles. For
65.5% of SQuAD questions no candidate among the 50 the meaning reader sees bears the own article's
title; for about 46 of those 65.5 points no article of that exact title exists, for the rest the
keyword step did not reach it. Of the questions whose title exists, 64% find it among the 50.

## Part D, after the fact: the dump is missing articles (2026-10-27, 07:33)

`bench/round8_squad_sanity.py`, `artifacts/round8/squad_sanity.json`. A check, not a measurement:
it reads part D's own lookups again. Looking for why SQuAD did so badly, I found that the
`wikimedia/wikipedia` 20231101.en dump lacks many major articles: "New York City", "Detroit",
"Montana", "Energy", "Genocide" are not in it under any title. Every file matched the hub's checksum,
so this is the dataset as published, a fault others have reported (the dataset's discussion #59
counts more than 10,000 of Wikipedia's "vital" articles missing). 6,407,814 articles; of the 1,993
article and page titles these training questions name, 1,320 are in it.

| kind | questions whose own article/pages are in the dump | of those, answer handed over (keyword / both) | own article among the 50 candidates | answer anywhere in the own article | the others (keyword / both) |
|---|---|---|---|---|---|
| SQuAD | 55.1% | 29.6% / 32.7% | 64.1% | 80.6% | 15.1% / 18.3% |
| TriviaQA | 81.6% | 74.8% / 78.2% | 83.8% | 96.3% | 62.5% / 69.0% |

What it says. The missing articles cost SQuAD about 6 points of part D's 26% and the quiz kind about
2 of its 77%. Most of SQuAD's loss is the search: even when its article is there, one passage in 37.6
million is a needle, the right article is among the 50 candidates for two questions in three, and the
best passage holds the answer for one in three. Part D's outcome stands as a measurement of this
dump; "English Wikipedia" in it means this copy of it. Part E is run on the same copy (a library
with holes is still a library nobody prepared), and a complete dump is a decision for week 4.

## Part E: outcome (2026-10-27, 08:04)

Run once (`artifacts/round8/enwiki.json`, `enwiki.out`), after generating the three stores
(`generation_enwiki.out`: 2,800 answers, none failed, card peak 76 C). On all three prepared stores
the fused score reproduced round 7's out-of-fold scores, as the check required.

Training questions, out-of-fold fused score, 50 partitions (60% calibrating). Prepared library /
English Wikipedia. "Answered" is the mean share answered; certified is in how many partitions of 50.

| kind | text holds an answer | wrong if all answered | ROC area | 10% promise: answered (certified) | 20% promise: answered (certified) |
|---|---|---|---|---|---|
| SQuAD (1,000) | 72.9% / 26.2% | 36.8% / 75.7% | 0.897 / 0.870 | 20.6% (26) / 0.0% (0) | 69.6% (50) / 0.1% (1) |
| SciQ (800) | 76.5% / 31.8% | 21.6% / 67.2% | 0.908 / 0.850 | 74.6% (50) / 0.0% (0) | 91.9% (50) / 1.3% (11) |
| quiz (1,000) | 74.3% / 76.5% | 32.6% / 34.6% | 0.907 / 0.888 | 54.2% (50) / 46.8% (50) | 75.3% (50) / 69.4% (50) |

At 5% the prepared stores themselves answer only 0.9 / 5.1 / 3.4% here (Wikipedia: 0.0 / 0.0 /
2.9%): 600 calibrating questions are too few for strict promises, so 10% and 20% are where the two
libraries can be told apart. No partition refuted its promise, on either library.

**What it says.** For quiz questions the unprepared library costs little: 2.0 points more wrong,
7.4 points less answered at a 10% promise, 5.9 at 20%. For questions written from one paragraph
(SQuAD) and for science questions it costs nearly everything: nothing is answered at 10%, and the
looked-up science answers are more often wrong (67.2%) than science answered from memory was in
round 4 (49.2% wrong on its fresh set; a different draw, so only a rough comparison): a passage
that does not hold the answer leads the model astray. So rounds 5 and 6's lookup results for those
two kinds depend on a library built for the questions, and every write-up must say so; the quiz
result carries over to an encyclopedia nobody prepared.

**My expectations.** Right: SQuAD's ROC area (0.870, in 0.83 to 0.88); quiz wrong-if-all (34.6%,
in 28 to 36%) and its ROC area within 0.02 (0.019 lower, just inside). Wrong: SQuAD wrong-if-all
75.7% (I said 65 to 75); SciQ 67.2% (I said 35 to 50: I assumed a useless passage would leave the
model answering from memory, and it does not). The 5% expectations (SQuAD under 10%, SciQ 25 to
45%, quiz 40 to 50%) were badly set: I wrote them against the hindsight shares of part C, which
are not what 50 partitions of 600 calibrating questions give; even the prepared stores answer 0.9
to 5.1% here. Only SQuAD's (under 10%) holds, and trivially.

**What follows (a plan, not a result).** For SQuAD-like and science questions over an unprepared
library, the lookup must find the answer before anything else can help; the meaning reranker only
reorders 50 keyword candidates, and for SQuAD those hold the own article for only 34.5% of
questions (64% of those whose article title still exists; part D's check). That is a retrieval problem for a
later round, not a scoring one; it is not tried on these questions again.

**Correction (2026-10-27, 08:04).** The 49.2% wrong for science answered from memory is the fresh test of round 3 (`artifacts/fresh/summary.txt`), not round 4 as written above.

## Part E: outcome (2026-10-27, 08:05)

`artifacts/round8/enwiki.json`, `enwiki.out`; the stores `artifacts/*_enwiki_train.jsonl` (generated 06:45 to
07:22 under the guard: peak 76 C, the watchdog never acted). The checks held: on the prepared stores
the fused score reproduced round 7's out-of-fold scores, and each Wikipedia store's share of
questions whose text holds an answer is exactly part D's "both" number (26.2%, 31.75%, 76.5%).

| kind | library | wrong if all answered | ROC area | answered at 5% | at 10% | at 20% |
|---|---|---|---|---|---|---|
| SQuAD | its own | 36.8% | 0.897 | 0.9% | 20.6% | 69.6% |
| SQuAD | Wikipedia | 75.7% | 0.870 | 0.0% | 0.0% | 0.1% |
| SciQ | its own | 21.6% | 0.908 | 5.1% | 74.6% | 91.9% |
| SciQ | Wikipedia | 67.2% | 0.850 | 0.0% | 0.0% | 1.3% |
| Quiz | its own | 32.6% | 0.907 | 3.4% | 54.2% | 75.3% |
| Quiz | Wikipedia | 34.6% | 0.888 | 2.9% | 46.8% | 69.4% |

Mean over 50 partitions of out-of-fold scores (60% calibrating); no promise was refuted in any
partition, on either library. These are estimates of cost on training questions, not certificates.

**Reading it.** On quiz questions a library nobody prepared costs little: 2 points of error, 0.019
of ROC area, about 6 to 7 points of what is answered at 10% and 20%. On SQuAD and SciQ it costs
nearly everything: with two answers in three wrong, the score still ranks them (ROC area 0.85 to
0.87), but no threshold finds a large enough set with at most a fifth wrong. The promise does what it
should: it does not stretch to cover a worse library, it refuses. Every looked-up result reported in
rounds 5 and 6 for SQuAD and SciQ came from a library built for those questions, and must say so.

**My expectations (registered 06:25).** Held: SQuAD's ROC area (0.83 to 0.88: 0.870), quiz's
within 0.02 (-0.019), quiz's error (28 to 36%: 34.6%), SQuAD under 10% at 5% (0.0%). Missed: SQuAD's
error just above its range (65 to 75%: 75.7%); SciQ's error far above (35 to 50%: 67.2%): a wrong
passage pulls the model off science answers it knows from memory; SciQ at 5% (25 to 45%: 0.0%).
The quiz expectation at 5% (40 to 50%) was written against hindsight coverage, a different and far
more generous measure than coverage certified on partitions (the prepared store itself answers 3.4%
there); comparing like with like, the quiz kind keeps 85% of its prepared library's coverage at 5%.

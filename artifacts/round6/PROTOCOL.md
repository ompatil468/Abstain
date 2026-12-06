# Round 6: the three numbers round 5 left small

Written 2026-10-11, at 15:04. Nothing of this round has been generated or
analysed. One file was downloaded at 15:02 (the Wikipedia pages TriviaQA supplies
with its validation questions, 235 MB) and I have read its column names and four
counts from it: 7,993 questions, 10,033 distinct pages, 37.7 million words,
between 1 and 14 pages per question. No question, answer or page of it has been
printed or read, and no lookup has been run over it.

## Why there is a round 6

Round 5 ended at 14:57 and its own report listed what was still small:

1. **General-knowledge quiz questions.** From memory the model is wrong on 63.1%
   of them and a 20% promise answers 26.1%. Round 5 left this alone because
   there was "nothing on the machine to look answers up in". That is a statement
   about what had been downloaded, not about what can be done.
2. **Questions in someone else's words.** Round 5's lookup was measured on
   questions written by people looking at the paragraphs being searched. Six
   questions in my own words were all refused.
3. **"Why" and "how" questions.** A 5% promise answers 8.2% of them, while the
   best threshold chosen with hindsight would answer 31.8%. Most of that gap is
   the size of the calibration set: 1,344 questions.
4. **The mix at a strict promise.** At 2% the mixed set with a lookup answers
   41.0% (a certificate in 45 partitions of 50) where round 4's answered 44.0%.

## Part J: quiz questions, with a lookup

**The corpus.** The 10,033 Wikipedia pages TriviaQA supplies with its 7,993
Wikipedia-evidenced validation questions. Each page is cut into passages of
whole sentences, up to about 100 words; a passage is indexed with its page's
title in front of it, as in round 5.

**The lookup.** Round 5's: BM25, k1 = 1.2, b = 0.75, the same tokens and
stopwords. No neural retriever, no reranking. One thing is chosen, by a rule
fixed here, and on training questions only: how many of the best passages the
model is handed, joined in rank order. For 1, 2 and 3 passages I compute the
share of the 1,000 training questions whose text contains an accepted answer
word for word (no model involved). One passage is used unless two raise that
share by 5 points or more; three only if they add a further 5 points over two.

**These questions were not written from the passages.** TriviaQA's questions
were written by quiz setters, and the pages were gathered afterwards. That is
what round 5's lookup was not tested on.

**Data.** The 7,993 questions in one fixed shuffle (seed 0), duplicates and the
one question printed in round 4 removed.
- `trivia_wiki_fresh`: the first 2,500, from memory. This is the "before": the
  same questions, the same prompt and worked examples as round 4's `trivia_fresh`.
- `trivia_lookup_fresh`: the same 2,500, each with what the lookup returns.
- `trivia_lookup_train`: the next 1,000, looked up, for the score to learn from.

About one in seven of the 2,500 were also in round 4's `trivia_fresh` and have
been answered from memory before. None has ever been asked with a passage.

**Scores.** From memory: the fused score fitted on `trivia_train`, as in round 4.
Looked up: the fused score with the two lookup signals, fitted on
`trivia_lookup_train`.

**Analysis.** 50 partitions, 60/40, the `fallback` search, delta 0.05, the frozen
grader with every accepted way of writing the answer. Each step once.
- From memory at 10%, 20% and 30%.
- Looked up at 5%, 10% and 20%, and the breakdown by whether the passage
  contained an accepted answer. A certificate is saved at 10%.
- Every kind of question pooled again with this kind added (13,414 questions),
  one score, at 5% and 10%, with the error rate of each kind under the one
  threshold, and with one threshold for passages given and one for passages
  looked up.

**What I expect.** The lookup's text contains an accepted answer for 55-70% of
questions. From memory about 60% wrong; looked up 35-45% wrong. A 20% promise
answers 55-70% (from memory 25-35%); a 10% promise 30-45%; a 5% promise gets a
certificate in most partitions and answers 10-25%.

## Part M: twelve questions in my own words

Written here, before the corpus has been indexed, so none of them was chosen
knowing what the lookup returns:

1. Which planet in our solar system has the shortest year?
2. Who painted the ceiling of the Sistine Chapel?
3. What is the capital city of Australia?
4. Which chemical element has the symbol Au?
5. In which year did the Berlin Wall come down?
6. Who wrote the novel Pride and Prejudice?
7. What is the longest river in South America?
8. Which composer wrote The Four Seasons?
9. What is the hardest natural substance?
10. Which country hosted the 1966 football World Cup?
11. Who was the first woman to win a Nobel Prize?
12. What is the smallest bone in the human body?

Asked once, live, with part J's 10% certificate and its lookup. Reported as it
comes out: how many answered, how many of those right. Twelve questions are an
illustration and not a measurement; I expect at least four to be answered.

## Part K: "why" and "how" questions, both draws to calibrate on

Round 4's 3,000 explanation questions and round 5's 2,240 as one set of 5,240,
graded by round 5's `clause` rule, with the score both rounds used (fitted on
`squad_open_train` and `squad_open`, so on neither draw). At 3%, 5%, 7.5% and
10%; and at 5% under the frozen grader, for the record.

Nothing here is a new question. Both draws have been analysed, and the `clause`
rule was shaped by reading answers from the first one. What is new is the size
of the calibration set, 3,144 against 1,344. It is the same step as part I of
round 5, where it gained nothing because the smaller set was already enough.

**What I expect.** A 5% certificate in every partition, answering 15-22% (8.2%
now). No 3% certificate.

## Part L: the mix at a strict promise, two thresholds

Round 5's mixed set (`mixed_lookup`, 10,914 questions) at 2% and 3%, with one
threshold for questions that brought a passage and one for looked-up ones: the
arrangement that round 5 ran at 5% and 10% only.

**What I expect.** At 2%, 43-50% answered (one threshold: 41.0% in 45 of 50
partitions; round 4: 44.0%).

## What this round does not attempt

- **A larger model.** The errors that remain on "why" and "how" questions are
  the model's, and a model twice the size does not fit this card without
  quantising it and regenerating every set.
- **Quiz questions whose evidence is not in Wikipedia** (9,951 of TriviaQA's
  17,944 validation questions). Their documents are web pages, four times the
  download.
- **A new grading rule.**

## Deviations and additions

(Dated entries are added below. Nothing above is edited.)

### 2026-10-11, 15:12. Two counts, and the lookup chosen

**A count I had wrong.** Part J says about one in seven of the 2,500 evaluation
questions were also in round 4's `trivia_fresh`. The loader counts 690 of 2,500,
more than one in four. Nothing depends on the figure; no question has been asked
with a passage, as written. The shuffle holds 7,993 usable questions: none was
dropped as a duplicate.

**The corpus.** The 10,033 pages cut into 438,718 passages, median 89 words,
longest 117; the index builds in 40 seconds. To build it without gigabytes of
memory the index code of round 5 was rewritten to gather its postings in flat
arrays. Before it was used, the new index was compared with the old one on both
of round 5's corpora: every posting, every weight, and every score of 300
questions each are identical bit for bit.

**The choice, by the rule above, on the 1,000 training questions** (model-free,
`bench/choose_lookup.py`, `artifacts/round6/lookup_choice.json`). The text handed
over contains an accepted answer for 55.6% of them with the best passage alone,
67.7% with the best two and 74.3% with the best three. Two add 12.1 points and
three a further 6.6, so three passages are handed over, 258 words on average.
The best passage comes from one of the question's own pages for 73.0%.

The first figure is at the bottom of what I expected (55-70%) and the chosen one
is above it. The cost is time: a prompt about twice as long as a SQuAD one, on a
card that is already pausing to cool.

At this moment 351 of the 2,500 from-memory answers have been generated; none
has been graded. No evaluation question has been looked up.

### 2026-10-11, 15:28. Parts K and L, as they came out

Both ran once, on the CPU, while the from-memory quiz answers were being
generated (837 of 2,500 at this moment, none graded).

**Part K.** The 5,240 explanation questions as one set, `clause` grading, 3,144
to calibrate on in each partition
(`explain_both_draws_clause_alpha0.05_fallback_report.json`).

| promise | round 5 (1,344 to calibrate on) | now (3,144) | wrong | hindsight |
|---|---|---|---|---|
| 3% | no certificate | 1.6% answered, a certificate in 12 partitions of 50 | 2.5% | 17.1% |
| 5% | 8.2%, 49 of 50 | 13.4%, 39 of 50 | 3.5% | 32.0% |
| 7.5% | 29.2% | 37.7% | 6.0% | 43.2% |
| 10% | 41.2% | 45.7% | 8.2% | 52.9% |

I expected a 5% certificate in every partition answering 15-22%. It answers
13.4% and is issued in fewer partitions than before, 39 against 49. The first
draw is the harder one under one threshold (4.1% of its answers wrong against
3.3%). Under the frozen grader a 5% certificate exists in 5 partitions of 50.

A certificate on all 5,240 (5% promise, threshold 0.290) answers 1,184 of them,
44 graded wrong. Unchanged on the fresh test's 407 explanation questions, which
have several references each: 101 answered, 2 wrong (3 by the frozen rule).
Round 5's certificate answered 58 of those 407.

So more calibration questions help, by about half of what I expected, and the
gap to hindsight is as wide as it was: 13.4% against 32.0%.

**Part L.** Round 5's mixed set with a threshold for passages given and one for
passages looked up (`mixed_lookup_groups_merged_alpha0.02.json`, `...0.03.json`).

| promise | round 4 | one threshold (round 5) | two thresholds |
|---|---|---|---|
| 2% | 44.0% | 41.0%, 45 of 50 | 40.3% at 1.4% wrong |
| 3% | 53.2% | 64.0% | 58.5% at 2.3% wrong |

I expected 43-50% at 2%. It is 40.3%: the looked-up science questions get no 2%
certificate in any partition, so all of them are refused, and the questions that
brought a passage are answered 55.5% of the time (38.4% under the one
threshold). At 3% two thresholds answer less than one, 58.5% against 64.0%, and
what that buys is that the looked-up answers are 2.1% wrong where under one
threshold they are 4.3% wrong, over the promise. Part L is not a gain in how
much is answered. At 2% the mix is still below round 4.

### 2026-10-11, 15:28. Part N, added after part K was seen

This part was not in the protocol, and it is added knowing what part K said.
That makes it weaker evidence than the parts above, and its one test that does
not depend on me is described last.

**Why.** Part K's gap between what is certified and what hindsight could answer
did not close with more calibration questions. Round 5 read the 22 confident
answers that round 4's certificate was charged with and found 15 plainly right:
on a question whose one reference is a clause, the grading rule calls right
answers wrong. A threshold calibrated on labels like that is stricter than it
needs to be. The `clause` rule mended part of it. The rest can only be mended by
reading.

**What is read.** Among the 5,240, the 2,096 answers the certificate's score is
most confident about (40%). Every one of them that the `clause` rule grades
wrong: 134 answers (a count, taken before any of them was read). And 100 of the
ones it grades right, drawn at random (seed 0), because a reader who only looks
for wrongly failed answers will only find those.

**The verdicts,** as in round 5's audits: plainly right, arguable, plainly
wrong. Plainly right means the answer states what the reference states, at
least as specifically as the question asks, and the passage says so. An answer
that gives something else the passage supports is arguable. Only a graded-wrong
answer read as plainly right becomes right, and only a graded-right answer read
as plainly wrong becomes wrong. Every answer read is written to
`artifacts/round6/label_reading.json` with its verdict before anything is
analysed with them.

**The analysis, once.** The same 5,240, the same score (it is fitted on other
questions, whose labels are not read), the labels above, 50 partitions: the
promises of part K. Then a 5% certificate on all 5,240.

**The test that does not depend on my reading.** That certificate, unchanged, on
the fresh test's 407 explanation questions, graded by the `clause` rule and by
the frozen rule against their several references. No label of those 407 is read
or changed. If my reading was generous, the threshold is too loose and it shows
there as more than 5% wrong.

**What I expect.** 50-70% of the 134 plainly right; at most 3 of the 100 plainly
wrong. A 5% certificate in every partition answering 25-35%. On the 407, 35-50%
answered with at most 5% wrong.

**What it cannot show.** One reader, and the reader is the one who built the
system. Graded-right answers outside the sample of 100 are not read. And 407
questions can contradict a 5% promise only if it is badly broken.

### 2026-10-11, 15:35. The reading, before anything is analysed with it

234 answers read (`bench/read_labels.py`, `artifacts/round6/label_reading.json`):
the 134 graded wrong and 100 of the 1,962 graded right, in one shuffled list
that did not show how the rule had graded each.

| the rule said | plainly right | arguable | plainly wrong |
|---|---|---|---|
| wrong (134) | 54 | 57 | 23 |
| right (100 sampled) | 100 | 0 | 0 |

So 54 labels change from wrong to right and none the other way. I expected
50-70% of the 134 to be plainly right; it is 40%. Most of the rest are the
"arguable" kind the standard was written to hold back: the answer gives another
thing the passage supports (the other child, the other half of the sentence, the
reason behind the reference), and in three the passage sides with the answer
against the reference. Those 57 stay wrong.

No analysis has used these labels yet. Part N's four steps run next, once each.

### 2026-10-11, 15:40. Part N, as it came out

Four steps, once each (`explain_both_draws_read_clause_alpha0.05_fallback_report.json`
and the two `check_explain_both_draws_read_clause_on_...` files).

**The 5,240 with 54 labels changed by the reading,** 50 partitions:

| promise | part K (rule's labels) | part N (54 labels read) | wrong | hindsight |
|---|---|---|---|---|
| 3% | 1.6%, 12 of 50 | 7.7%, 23 of 50 | 2.2% | 33.5% |
| 5% | 13.4%, 39 of 50 | 37.7%, 50 of 50 | 3.5% | 43.0% |
| 7.5% | 37.7% | 45.1% | 5.8% | 51.0% |
| 10% | 45.7% | 53.0% | 8.2% | 60.2% |

No partition contradicts the 5% promise; the worst held-out error rate is 4.8%.
I expected 25-35% at 5% and it is 37.7%.

**The certificate on all 5,240** (5%, threshold 0.460 where part K's was 0.290):
2,029 answered, 72 graded wrong (3.5%), bound 4.3%.

**The test my reading has no hand in.** That certificate, unchanged, on the 407
explanation questions of the fresh test, none of whose labels was read:

| | answered | wrong by the `clause` rule | wrong by the frozen rule |
|---|---|---|---|
| round 5's certificate | 58 | 0 | 0 |
| part K's certificate | 101 | 2 | 3 |
| part N's certificate | 162 (39.8%) | 4 (2.5%) | 6 (3.7%) |

I expected 35-50% answered with at most 5% wrong, and that is what came out. It
is consistent with the promise and it is not proof of it: with 162 answers the
95% upper bound on the error rate is 5.6% under the `clause` rule and 7.2% under
the frozen one.

What this says: the certificate was being held back by 54 labels. 54 answers in
5,240 is one in a hundred, and correcting them moved what a 5% promise answers
from 13% to 38%, because all 54 sit among the answers the score is surest of,
which is exactly where a certificate counts errors.

What it does not say: that the model got better at explanation questions. Its
answers are the same answers. And the 37.7% is measured against labels I read;
only the 407 are free of that.

### 2026-10-11, 15:58. Parts O and P, added after parts L and N were seen

Neither part was in the protocol. Both are added knowing that part L gained
nothing and that part N's reading moved a certificate a long way. They are
written down here before any answer of the mixed set has been looked at and
before any second reading exists.

**Part P: part N's reading, done a second time by someone who has not seen the
first.** Part N's weakest point is in its own text: one reader, and the reader
is the one whose number went up. The same 234 answers, in the same shuffled
list, with the same written standard, are read again by a separate agent: a
second instance of the language model that did the first reading, started for
this and shown neither the rule's verdicts nor mine. Its verdicts go to
`artifacts/round6/label_reading_second.json` before they are compared with
anything.

Then the rule becomes stricter than part N's: a label changes only where *both*
readings say plainly right of an answer the rule failed, or both say plainly
wrong of one it passed. With those labels, once each: the 5,240 over 50
partitions, a 5% certificate on all of them, and that certificate on the fresh
test's 407 explanation questions under both grading rules. This can only take
labels away from part N's 54, never add one.

*What I expect.* The second reading calls 43 to 50 of my 54 plainly right. With
the agreed labels a 5% promise answers 28-36% and is issued in at least 45
partitions of 50. On the 407: 30-40% answered, at most 5% wrong.

**Part O: the mix at a strict promise, with its confident labels read.** Round
5's mixed set (10,914 questions: 7,029 general ones with their passage, 883
science ones with theirs, 3,002 science ones looked up) answered 41.0% at a 2%
promise, under round 4's 44.0%, and part L's two thresholds did not help. Item
36 of FAILURES.md already says what has not been tried: nothing outside the
explanation questions has had its confident failed answers read. The general
questions here have several references each, so I expect less to be wrong with
their labels than with part N's; the science questions have one.

*What is read.* A 2% certificate is calibrated on all 10,914 with the rule's
labels (the frozen rule, which every report on this set has used), only to fix
the score that ranks them. Among the 7,094 answers that score is most confident
about (65%, which is past where a 3% promise reaches today): every one the rule
grades wrong, and 100 of the ones it grades right, drawn at random (seed 0), in
one shuffled list that does not show the rule's verdict. I do not know yet how
many answers that is.

*Two readers from the start.* I read the list; a separate agent reads the same
list blind to the rule and to me. The standard is part N's, word for word. A
label changes only where both say plainly right of a failed answer or both say
plainly wrong of a passed one.

*The analysis, once.* The mixed set with those labels, at 2% and at 3%, each
with one threshold and with the two of part L, 50 partitions.

*What I expect.* 150 to 220 failed answers in the region; a fifth to two fifths
of them plainly right by both readings. At 2% one threshold answers 48-58% and
is issued in all 50 partitions (41.0% in 45 today); at 3%, 66-72% (64.0% today).
The looked-up science questions still get no 2% certificate of their own.

**What neither part can show.** The two readers are the same model given the
same standard. Their agreement says the standard gives the same verdict twice.
It does not say a person would give it. And part O has no test that reading has
no hand in, which part N had: every SQuAD question with several references is
either in the mixed set or was used to fit its score, so there is no untouched
set of the same kind to try the certificate on. Part O's numbers will be shown
beside the rule's, never in place of them, and they are an answer to "how much
of the 2% limit is the labels", not a new guarantee.

### 2026-10-11, 16:13. Part O: what is read, counted before reading

The certificate that ranks the mixed set (2%, all 10,914 to calibrate on, the
rule's labels) answers 51.6% at 1.6% wrong, threshold 0.217. That is more than
the 41.0% of the partitions, which calibrate on six tenths of the set; it is the
same labels and not a result of this part.

The 7,094 most confident answers hold 176 the rule grades wrong (I expected 150
to 220) and 6,918 it grades right. So 276 answers are read: 134 general
questions with their passage, 29 science questions with theirs, 113 science
questions looked up. No answer has been read yet; these are counts.

**One thing the standard has to say first.** Part N's standard asks that "the
passage says so", and every question in part N brought its passage. 113 of these
answers come with a text the lookup found, which may say nothing about the
question. Read to the letter, a right answer beside a silent text would be
called unsupported, and a passed answer could be turned wrong for it. So, fixed
now and given to both readers in the same words: where the text shown says
nothing either way about the question, the reference alone decides. Plainly
right is then an answer that states what the reference states, at least as
specifically as the question asks: the same term, its singular or plural, or
the reference with words around it. A near-synonym, a broader or a narrower
term is arguable. And a passed answer is plainly wrong only if it does not
state what the reference states. Where the text does speak to the question,
the standard is part N's unchanged.

### 2026-10-11, 16:18. Part P: the second reading, before anything is analysed with it

The second reader's verdicts on the same 234 answers are in
`artifacts/round6/label_reading_second.json`; `bench/read_labels.py agree` set
them beside mine. The two readings give the same verdict on 217 of the 234.

| the rule said wrong (134) | second: plainly right | second: arguable | second: plainly wrong |
|---|---|---|---|
| I said plainly right (54) | 49 | 5 | 0 |
| I said arguable (57) | 0 | 57 | 0 |
| I said plainly wrong (23) | 0 | 12 | 11 |

Of the 100 answers the rule passed, both readings call all 100 plainly right.

So 49 labels change where part N changed 54, and none the other way. I
expected the second reading to keep 43 to 50 of my 54. The five it holds back
are answers that say less than the reference or say it another way: `as a
pointer` for `as a pointer mounted on the gun`, the Sumerian word where the
reference gives its meaning, `91% negative response` for `poorly`, `convergent
evolution` for `arisen independently`, and one cut off before its point. The
second reading calls nothing plainly right that I had not.

**A slip in how the second reader was briefed.** The brief showed the output
format with two filled-in lines, for items 0 and 1, and the wording I gave them
came from looking at those two items: "arguable" for item 0 and "right" for item
1. The second reader was told to decide them like the rest and reported the leak
itself. Item 0 is an answer the rule failed; I had read it as plainly wrong, the
example said arguable, and the second reader said arguable. Item 1 is one the
rule passed and both readings call right. Neither can change a label under the
rule above, so the 49 do not depend on it, but on those two items the second
reading was not blind.

No analysis has used the agreed labels yet. Part P's four steps run next, once
each.

### 2026-10-11, 16:26. Part O: the two readings, before anything is analysed with them

I read the 276 answers and saved my verdicts (`label_reading_mix.json`, written
at 16:17) before the second reader had finished; the second reader's are in
`label_reading_mix_second.json`. Neither saw the other's or the rule's. The two
give the same verdict on 268 of the 276.

| the rule said wrong (176) | second: plainly right | second: arguable | second: plainly wrong |
|---|---|---|---|
| I said plainly right (49) | 49 | 0 | 0 |
| I said arguable (83) | 1 | 82 | 0 |
| I said plainly wrong (44) | 0 | 7 | 37 |

Of the 100 answers the rule passed, both readings call all 100 plainly right.

So 49 labels change from wrong to right, 28% of the 176, where I expected a
fifth to two fifths, and none the other way. By kind:

| kind | failed answers read | plainly right by both |
|---|---|---|
| general, passage given (several references) | 68 | 14 |
| science, passage given (one reference) | 17 | 7 |
| science, looked up (one reference) | 91 | 28 |

What the 49 are: a reference that is a misspelling of the answer (`therapods`
for theropods, `latitute`, `glycolsis`, `spermatogensis`, `a biolfilm`), a
plural or another form of the same word (`crossover` for `crossing-over`, `symbiosis`
for `symbiotic`, `Cephalopoda` for `cephalopods`), a number written the other way
(`one hundred or more` for `100 or more`, `day 14` for `14th`, `3600 RPM`), and the passage's own wording
of the reference (`no electric charge` for `neutral`, `to protect from
flooding` for `prevent flooding`). What was held back, 82 times by both: the
answer is the passage's word and the reference is another (`producers` where
the reference says `plants`, `troposphere` for `atmosphere`), or the passage
sides with the answer against a reference that looks wrong (`molality` against
`molarity`, `inductive` against `deductive`, `Plasma` against `ions`). Those
stay wrong, as the standard says, though a number of them are the better
answer.

**The briefing slip of part P, checked here.** This brief had the same two
filled-in format lines, written before I had seen any of these answers
("arguable" for item 0, "right" for item 1). Both readings call item 0 plainly
right and item 1 plainly wrong, so the lines did not carry over.

No analysis has used these labels yet. Part O's two steps run next, once each.

### 2026-10-11, 16:41. Parts P and O, as they came out

Six steps, once each, on the CPU while the looked-up quiz answers were being
generated (`analysis_op.out`).

**Part P: the explanation questions with only the 49 labels both readings
overturn** (`explain_both_draws_read_twice_clause_alpha0.05_fallback_report.json`):

| promise | part K (rule's labels) | part N (my 54) | part P (the 49 both overturn) | wrong | hindsight |
|---|---|---|---|---|---|
| 3% | 1.6%, 12 of 50 | 7.7%, 23 of 50 | 7.4%, 23 of 50 | 2.2% | 32.9% |
| 5% | 13.4%, 39 of 50 | 37.7%, 50 of 50 | 36.3%, 50 of 50 | 3.4% | 42.6% |
| 7.5% | 37.7%, 50 of 50 | 45.1%, 50 of 50 | 44.1%, 50 of 50 | 5.7% | 50.5% |
| 10% | 45.7%, 50 of 50 | 53.0%, 50 of 50 | 52.2%, 50 of 50 | 8.1% | 59.7% |

I expected 28-36% at 5%, in at least 45 partitions. It is 36.3% in all 50, a
point and a half under part N's 37.7%. Taking five labels away cost little
because the five were not what held the threshold.

The 5% certificate on all 5,240 has the same threshold as part N's
(0.460): it answers the same 2,029 and counts 75 of them wrong where
part N counted 72 (bound 4.5%). With the same threshold it lets
through the same outside answers, so the test on the 407 untouched questions is
part N's over again and adds nothing new: 162 answered, 4 wrong by the
`clause` rule, 6 by the frozen one.

What part P adds is only this: the result does not rest on verdicts that one
reader alone would give.

**Part O: the mixed set with the 49 labels both readings overturn**
(`mixed_lookup_read_twice_groups_merged_alpha0.02.json`, `...0.03.json`),
beside part L, which is the same analysis on the rule's labels:

| promise | round 4 | one threshold, rule's labels | one threshold, labels read | two thresholds, rule's labels | two thresholds, labels read |
|---|---|---|---|---|---|
| 2% | 44.0% | 41.0% at 1.5% wrong, 45 of 50 | 60.4% at 1.6% wrong, 50 of 50 | 40.3% at 1.4% wrong | 47.1% at 1.4% wrong |
| 3% | 53.2% | 64.0% at 2.5% wrong, 50 of 50 | 69.2% at 2.4% wrong, 50 of 50 | 58.4% at 2.3% wrong | 69.0% at 2.2% wrong |

I expected 48-58% at 2% under one threshold, in all 50 partitions, and 66-72% at
3%. It is 60.4% and 69.2%: the first is above what I expected.

By kind, with the labels read:

| | 2%, one threshold | 2%, own threshold | 3%, one threshold | 3%, own threshold |
|---|---|---|---|---|
| passage given (7,912) | 58.3% at 1.1% | 64.0% at 1.4% | 67.8% at 1.8% | 73.3% at 2.4% |
| looked up (3,002) | 65.9% at 2.6% | 2.6% at 2.6%, a certificate in 3 of 50 | 72.7% at 3.7% | 57.8% at 1.8% |

Two things in that table need saying. At 2% the one threshold keeps its promise
over the whole mix and not for the looked-up kind, whose answers are
2.6% wrong under it; given its own threshold that kind still cannot be
certified at 2% (I expected none of the 50 partitions; it is 3), so the
number that holds kind by kind at 2% is 47.1%. And at 3% the two
thresholds now cost nothing: 69.0% answered with each kind under 3%, where
the rule's labels gave 58.4%.

Every number in this part is measured against 49 labels that two readers of the
same kind changed. There is no outside set to try it on, as written down before
the reading. The first and third columns are the ones that owe nothing to
reading.

**Three things about the bookkeeping.**

- The two files of part O do not say that they rest on read labels: reports by
  kind did not record it. The code does now (`read_labels` in a `groups`
  report), and these two files are left as they were written; their name
  (`read_twice`) and this entry say it.
- The from-memory quiz analysis (part J's first three steps) was started on the
  CPU at 16:13 and stopped at 16:36 before it wrote anything. Its entailment
  model was getting through about ten questions a minute on one quiet thread,
  which is two hours, and the heat was halving the speed of the generation
  beside it. It will run on the GPU when the generation is done. No number from
  it was seen.
- Part L's entry above says 58.5% for two thresholds at 3%; the file holds
  0.5845 and the summary prints 58.4%. The table here prints from the file.

### 2026-10-11, 16:51. Part Q, added before any quiz result exists

Parts N, O and P were added after results. This one is added before: as this is
written the generator has answered 525 of the 1,000 looked-up training
questions and none of the 2,500 looked-up evaluation questions, and no step of
part J has produced a number (the from-memory analysis was stopped before it
wrote anything, as noted above). So unlike those three, this is a planned step.

**Why.** Twice today a certificate turned out to be held back by labels the
grading rule had wrong among the most confident answers. Quiz questions come
with lists of accepted answers, so I expect less of that here. It should be
looked at all the same, and the plan for looking fixed before there is anything
to look at.

**Part J stays as it is.** Its steps run first, once each, on the rule's
labels, and those are the quiz results. The certificate that part M's twelve
questions are asked with is part J's, calibrated on the rule's labels.

**What is read.** Among the 2,500 looked-up quiz answers, the 1,250 that part
J's saved certificate's score is most confident about (50%): every one of them
the rule grades wrong, and 100 of the ones it grades right, drawn at random
(seed 0), in one shuffled list that does not show the rule's verdict.

**Two readers from the start,** as in part O: me, and a separate agent shown
neither the rule's verdicts nor mine. Its brief will carry no filled-in example
taken from the list. The standard is part O's, with its sentence for a text
that is silent on the question; "the reference" is any of the question's
accepted answers. A label changes only where both readings say plainly right of
a failed answer or both say plainly wrong of a passed one.

**The analysis, once.** The 2,500 with those labels, the same score, 50
partitions, the promises of part J. It is reported beside part J's numbers, not
in place of them.

**What I expect.** 80 to 160 failed answers in the region; 10% to 25% of them
plainly right by both readings, fewer than in parts N and O because of the
accepted-answer lists. What a 10% promise answers rises by 2 to 8 points.

**What it cannot show.** The same as part O: two readers of one kind, and no
outside set of looked-up quiz questions to try the result on.

### 2026-10-11, 17:09. Part Q: the answers the rule passes, fixed before any evaluation answer exists

While the looked-up *training* questions were being generated I looked at how
the frozen rule accepts their answers (852 generated so far; training
questions, which no result is reported on). Of the 577 it passes, 499 match an
accepted answer exactly, 48 contain one, and 30 are accepted on word overlap
alone. Quiz questions come with long lists of accepted answers, some of them
odd, and overlap with one word of an odd one is enough: `human` is passed for a
question about the buttocks because the list has "Human ass", and `Yusuf` for
the better-known name of Yusuf Islam because the list has "Yusuf islam". Most of
the 30 are right (`Pollock` for "Jackson Pollock"); a handful are not.

Parts N and O found none of 200 sampled passed answers wrong, on questions
without such lists. Here the rule plainly errs in both directions, and a sample
of 100 cannot correct the passed answers it does not contain. Correcting only
the failed ones would then tilt the labels towards the model. So part Q reads
more than was written above:

- every failed answer in the region, as planned;
- **every passed answer in the region that the rule accepted on word overlap
  alone** (neither an exact match nor containing an accepted answer), all of
  them and not a sample;
- 100 of the remaining passed answers, drawn at random (seed 0).

All in one shuffled list, for both readers, with nothing to show which is
which. I expect 40 to 80 overlap-only answers in the region and 5% to 20% of
them plainly wrong by both readings; at most 1 of the 100 others.

Whatever the two readings find among the passed answers is also a statement
about part J, whose numbers are the rule's: it will be reported there as how
much the rule flatters the model on quiz questions, whether or not part Q's
labels help.

### 2026-10-11, 19:56. Part Q: the two readings, before anything is analysed with them

**What was read.** The most confident half of the 2,500 looked-up quiz answers
by the 10% certificate's score is 1,250 answers. The frozen rule fails
57 of them (I expected 80 to 160) and passes 32 on word overlap alone
(I expected 40 to 80). With 100 drawn from the other
1,161 passed answers that is 189 answers,
in one shuffled list, read by me and by a second reader who was shown the list
and nothing else. My verdicts were written to `label_reading_quiz.json` before
I opened the second reader's file. The second reader's brief carried no
filled-in line taken from the list.

**The 57 failed answers.**

| | second reader: right | arguable | wrong |
|---|---|---|---|
| first reader: right | 5 | 6 | 0 |
| first reader: arguable | 0 | 11 | 0 |
| first reader: wrong | 0 | 7 | 28 |

I called 11 plainly right, the second reader 5. Both of us
said so of 5: `Beyoncé` where the list's only entry is "Beyonc",
`Colombian` for Colombia where the question asks a nationality,
`Neo-Babylonian Empire` for Babylon, `raw beef` for "Raw meat" and
`the golden apples` for the apples of the Hesperides. That is 5 of
57, 8.8%, under the 10% to 25% I expected. The
6 I alone called right change nothing.

**The 32 passed on word overlap alone.** I called 27 right, 5
arguable and 0 wrong; the second reader 27, 5 and
0. Neither of us called one of them plainly wrong. I expected 5% to
20% of them wrong by both readings; it is none. The two examples that made me
add this reading (`human`, `Yusuf`) were training questions; in this half of
the evaluation questions the loose rule passed nothing that either reader
would fail.

**The 100 others.** 100 of 100 right by my reading, 100 of 100 by the
second. The 1,061 passed answers nobody read are
covered only by that sample.

**Together.** The same verdict on 174 of 189 answers.
5 labels change, all from wrong to right, out of 2,500;
0 change the other way. The set with those labels is
`trivia_lookup_fresh_read_twice.jsonl`.

**What I now expect of the step.** I wrote that a 10% promise would answer 2 to
8 points more. Five labels cannot do that: I expect less than half a point,
and say so before running it. The step runs once all the same, because it was
registered.

**What this says about part J whatever the step shows.** On looked-up quiz
questions the frozen rule's labels stand nearly as they are in the half the
certificate is most confident about: two readers together move 5 of the
89 answers where the rule was most likely to be wrong, and none of the
100 sampled from the rest. Part J's numbers are the rule's and need no
allowance for it in either direction beyond that.

### 2026-10-11, 20:13. Parts J, M and Q and the pool, as they came out

Each step ran once. The looked-up steps and the twelve live questions ran on the
GPU from 19:36, when the last answer had been generated; the from-memory steps
after them; the pool and part Q's step on the CPU beside them.

**Part J.** 2,500 questions, 438,718 passages searched, three handed
over (259 words on average).

| | I expected | it came out |
|---|---|---|
| the text contains an accepted answer | 55-70% | 76.2% |
| wrong from memory | about 60% | 59.4% |
| wrong looked up | 35-45% | 32.3% |
| a 20% promise, looked up | answers 55-70% | 76.4% answered, 17.4% wrong |
| a 20% promise, from memory | answers 25-35% | 35.1% answered, 15.7% wrong |
| a 10% promise, looked up | answers 30-45% | 58.1% answered, 7.6% wrong |
| a 5% promise, looked up | a certificate in most partitions, answers 10-25% | 42.5% answered, 3.1% wrong |

From memory at 10%: 23.0% answered, 6.0% wrong. At 30%: 47.6% answered, 25.4% wrong.
Looked up at 3%: 9.5% answered, 1.4% wrong, a certificate in 22 of 50.

Every looked-up expectation was too low. Nothing was changed on seeing that.
By whether the text held an accepted answer: wrong 17.2% when it did
(55.7% from memory) and 80.7% when it did not (71.4% from
memory). 871 answers wrong from memory are right looked up, and
193 right from memory are wrong looked up. The certificate saved at 10%:
threshold 0.4788, 1,452 of 2,500 answered, 110 wrong, bound
8.8%.

**Part M.** The twelve questions, asked once with that certificate
(`ask_quiz_transcript.txt`): twelve answered. By my reading all twelve are
right (Mercury, Michelangelo, Canberra, Gold, 1989, Jane Austen, the Amazon
River, Vivaldi, diamond, England, Marie Curie, the stapes). I expected at least
four. For two of them the best passage came from a page that has nothing to do
with the question ("Mission: Impossible" for the composer of The Four Seasons,
"Oslo" for the 1966 World Cup), and the answer was right all the same.

**Part Q.** The registered step, a 10% promise with the five labels both
readers changed: 58.6% answered, 7.6% wrong, against 58.1% answered, 7.6% wrong with the rule's. I had
written 2 to 8 points before the reading and "less than half a point" after
it; it is 0.48 points. The same report's other rows, which were not the
registered comparison: at 5%, 46.0% answered, 3.5% wrong (the rule's labels: 42.5% answered, 3.1% wrong);
at 3%, 28.7% answered, 1.2% wrong (the rule's: 9.5% answered, 1.4% wrong, a certificate in 22 of 50). Five labels
among the most confident answers are enough to decide whether a 3% promise can
be made at all. There is no outside set of looked-up quiz questions to try that
on, and part J is reported with the rule's labels.

**The pool.** 13,414 questions, 19.3% wrong if all are answered. One score,
one threshold: at 5%, 68.1% answered, 4.4% wrong; at 10%, 83.0% answered, 9.0% wrong.

| at 5% | questions | one threshold: answered | wrong | own threshold: answered | wrong | certificate in |
|---|---|---|---|---|---|---|
| general passage | 5,029 | 72.8% | 2.5% | 82.6% | 3.9% | 50 of 50 |
| science lookup | 3,002 | 76.9% | 5.8% | 61.2% | 3.2% | 50 of 50 |
| quiz lookup | 2,500 | 47.7% | 5.2% | 34.2% | 3.3% | 50 of 50 |
| general lookup | 2,000 | 59.4% | 7.0% | 3.4% | 5.3% | 5 of 50 |
| science passage | 883 | 89.4% | 3.3% | 36.5% | 3.7% | 22 of 50 |
| looked up | 7,502 | 62.5% | 5.9% | 51.2% | 4.0% | 50 of 50 |
| given | 5,912 | 75.2% | 2.7% | 84.5% | 4.1% | 50 of 50 |

| at 10% | questions | one threshold: answered | wrong | own threshold: answered | wrong | certificate in |
|---|---|---|---|---|---|---|
| general passage | 5,029 | 90.6% | 5.9% | 96.7% | 7.8% | 50 of 50 |
| science lookup | 3,002 | 86.6% | 11.2% | 80.3% | 7.5% | 50 of 50 |
| quiz lookup | 2,500 | 65.1% | 12.4% | 53.5% | 7.1% | 50 of 50 |
| general lookup | 2,000 | 75.4% | 13.4% | 59.2% | 7.0% | 50 of 50 |
| science passage | 883 | 95.9% | 5.0% | 98.5% | 6.4% | 50 of 50 |
| looked up | 7,502 | 76.4% | 12.1% | 68.9% | 8.3% | 50 of 50 |
| given | 5,912 | 91.4% | 5.7% | 97.8% | 8.2% | 50 of 50 |

With one threshold for passages given and one for passages looked up, the pool
answers 65.8% at 4.0% wrong under 5% and 81.6% at 8.2%
under 10%. Under the one threshold the looked-up kinds are over the promise,
as in round 5.

**A wording to pin down.** In the entry of 16:41, "the first and third
columns" of part O's table are the two headed "rule's labels".

### 2026-10-11, 20:26. Part R, added after everything above was seen and reported

**Why now.** The round was reported as finished at 20:21. The owner's check
refused the report again and named what is still small, among them the
looked-up answers whose text does not hold the answer (80.7% wrong) and the
quiz questions under a 3% promise (9.5%, a certificate in 22 partitions of 50).
The owner has set 22:30 tonight as the end of the work. This part uses the time
that is left for the one thing above that needs no new answer: every looked-up
question in this project has also been asked from memory, and the two answers
have never been used together.

**The rule. Nothing is fitted and nothing is chosen.** Each way of asking has
its own fused score, fitted on its own training questions, and a fused score
is a predicted chance that the answer is wrong. The combined system keeps the
from-memory answer only if its score is strictly lower than the looked-up
answer's, and its score is the lower of the two. That is a fixed function of a
question, like every other score here, so a threshold calibrated on it carries
the same guarantee. No label of an evaluation question is used to build it.

**What is measured** (`bench/two_routes.py`, one file per kind, each once).
For the 2,500 quiz questions: looked up alone, from memory alone and the surer
of the two, on the same 50 partitions (those of the looked-up set), the
`fallback` search, delta 0.05, the frozen grader, promises from 3% to 30%. The
looked-up rows should repeat part J's.

If there is time before 22:30, the same for the two other kinds that have been
asked both ways: the 2,000 passage-removed general questions
(`squad_closed_fresh`, `squad_lookup_fresh`) and the 3,002 science questions
(`sciq_fresh`, `sciq_lookup_fresh`). For those the from-memory score is fitted
on the kind's `_train` store alone, which is fixed here and may not be what the
earlier rounds' from-memory analyses used. If they are not run, that is
recorded.

**What I expect, for the quiz questions.** 10% to 25% of answers taken from
memory. Wrong if everything is answered: 27% to 30% (looked up alone: 32.3%).
Where the text holds no accepted answer: 72% to 78% wrong (80.7%). A 5% promise
answers 44% to 50% (42.5%), a 10% promise 60% to 66% (58.1%), a 20% promise 78%
to 84% (76.4%). At 3%, the least sure: a certificate in more than 22 partitions
of 50, answering 12% to 30%. Taking the lower of two scores also lets in the
confident mistakes of both ways, so the strict end could as well get worse.

**What it cannot show.** It is measured on stored answers. The live command
still asks one way; asking both doubles what an answer costs (22 generations).
And it is added after every other result of the round was known, which makes
it weaker evidence than a planned step and is said wherever it is used.

### 2026-10-11, 20:48. Part R, as it came out

It ran for all three kinds, each once. One run did not count: the first start
for the quiz questions (20:26, on the CPU) was looking for its stored
entailment judgements in the wrong folder, found none and began judging every
answer again on the processor. It was stopped at 20:43 having written no
result. The script now reads the round's own stored judgements, and copies in
those that earlier rounds keep beside their results (same judge, entries keyed
by what was judged). The run that counts took about a minute. Its looked-up and
from-memory rows repeat part J's to every digit.

| wrong if everything is answered | questions | from memory | looked up | the surer of the two | if the right route were always known | answers taken from memory |
|---|---|---|---|---|---|---|
| quiz | 2,500 | 59.4% | 32.3% | 29.4% | 24.6% | 42.8% |
| general, passage removed | 2,000 | 87.4% | 30.2% | 34.4% | 26.9% | 34.1% |
| science, no passage | 3,002 | 49.5% | 20.9% | 18.9% | 14.0% | 36.6% |

| promise | quiz: looked up | quiz: the surer | general: looked up | general: the surer | science: looked up | science: the surer |
|---|---|---|---|---|---|---|
| 3% | 9.5%, 1.4% wrong; a certificate in 22 of 50 | 2.2%, 3.2% wrong; a certificate in 7 of 50 | 16.2%, 0.5% wrong | 0.2%, 4.2% wrong; a certificate in 1 of 50 | 49.5%, 1.7% wrong | 1.8%, 1.7% wrong; a certificate in 8 of 50 |
| 5% | 42.5%, 3.1% wrong | 31.4%, 3.0% wrong; a certificate in 47 of 50 | 43.1%, 3.0% wrong | 6.4%, 1.8% wrong; a certificate in 27 of 50 | 67.0%, 3.4% wrong | 37.4%, 3.2% wrong; a certificate in 45 of 50 |
| 10% | 58.1%, 7.6% wrong | 56.9%, 8.1% wrong | 63.2%, 7.2% wrong | 27.9%, 6.3% wrong | 80.8%, 7.7% wrong | 77.0%, 8.2% wrong |
| 20% | 76.4%, 17.4% wrong | 80.3%, 17.3% wrong | 81.3%, 16.6% wrong | 63.3%, 17.2% wrong | 94.6%, 16.5% wrong | 97.5%, 17.0% wrong |

**Against what I expected for the quiz questions.** Answers taken from memory:
42.8%, where I wrote 10% to 25%. Wrong if everything is answered:
29.4% (27% to 30%; right). Where the text holds no accepted answer:
68.7% wrong (72% to 78%; better than that). A 5% promise: 31.4%, 3.0% wrong; a certificate in 47 of 50
(44% to 50%; wrong, and worse than looked up alone). 10%: 56.9%, 8.1% wrong
(60% to 66%; wrong). 20%: 80.3%, 17.3% wrong (78% to 84%; right). 3%:
2.2%, 3.2% wrong; a certificate in 7 of 50 (more than 22 partitions; wrong).

**What it says.** Keeping the surer of two answers makes the model right more
often when nothing is refused, on quiz and science questions, and it helps a
loose promise. It makes every strict promise worse, in all three kinds, and for
the passage-removed questions it is worse everywhere: there the from-memory
answers are 87.4% wrong and their score still calls some of them sure. Two
scores fitted apart are each a fair ranking of their own answers; the lower of
the two is a worse ranking than either (for quiz questions it puts a wrong
answer below a right one 87.9% of the time, against 90.5% and
91.9%). I had written that the strict end "could as well get worse" and
then expected it to get better.

**What follows.** Nothing is changed in the system: the looked-up answer alone
stays what a certificate is issued for, and part J's numbers stand. Choosing
the two-route rule for the promises where it happens to do better would be
choosing on evaluation questions, and is not done.

### 2026-10-11, 20:52. Part S, added after part R was seen

**Why.** Part R failed in a way that says what to try instead. Swapping to the
from-memory answer on the word of two scores that were fitted apart made the
ranking worse. But the from-memory answer is still evidence about the
looked-up one: two ways of asking that arrive at the same answer are less
likely to be wrong than either alone. So the answer is never swapped, and the
second answer is used only to say how far to trust the first.

This is a second rule tried on the same evaluation questions on the same
evening, after seeing the first one fail, and it has to be read as that. What
I have seen of these questions is part R's tables. I have not looked at how
often the two answers agree, or at how often an agreeing answer is wrong, on
any evaluation question.

**The rule. Nothing is fitted and nothing is chosen.** Always give the
looked-up answer. Where the from-memory answer to the same question agrees
with it, multiply its fused score by the from-memory answer's fused score;
otherwise leave it. "Agrees" is the frozen grading rule with each answer as
the other's only reference (exact match, containment, acronym, or word overlap
of 0.6). Agreement can only lower a score. The share of wrong answers when
nothing is refused cannot change.

**What is measured** (`bench/two_routes.py --rule agree`, one file per kind,
`memory_agrees_<kind>.json`, each once): the looked-up answers ranked by their
own score and by the new one, for the quiz, the passage-removed and the science
questions, on the same 50 partitions, the `fallback` search, delta 0.05, the
frozen grader, promises from 3% to 30%.

**What I expect, for the quiz questions.** The two answers agree for 30% to
40% of the questions, and an agreeing looked-up answer is wrong 3% to 8% of the
time. A 3% promise can be made in more than 22 partitions of 50 and answers 12%
to 30% (looked up alone: 9.5%); a 5% promise answers 42% to 50% (42.5%); a 10%
promise 58% to 63% (58.1%). The risk is the one part R ran into from the other
side: where the looked-up text is no help the model may fall back on what it
remembers, so the two answers can agree because they are the same mistake, and
the rule would then push that mistake to the top. If agreeing answers are wrong
more than about 5% of the time, the strict promises get worse again.

**What it cannot show.** Stored answers; the live command asks one way, and
this would double what an answer costs. If it comes out ahead it is a measured
possibility and not yet a feature.

### 2026-10-11, 20:54. Part S, as it came out

Each kind ran once (20:53, about a minute in all). The looked-up rows repeat
part J's and round 5's.

| | the two answers agree | the looked-up answer is then wrong | wrong when they do not agree |
|---|---|---|---|
| quiz | 33.2% | 7.2% | 44.8% |
| general, passage removed | 10.8% | 16.7% | 31.8% |
| science, no passage | 46.6% | 5.6% | 34.2% |

| promise | quiz: its own score | quiz: with agreement | general: its own score | general: with agreement | science: its own score | science: with agreement |
|---|---|---|---|---|---|---|
| 3% | 9.5%, 1.4% wrong; a certificate in 22 of 50 | 7.2%, 1.7% wrong; a certificate in 18 of 50 | 16.2%, 0.5% wrong | 0.5%, 5.2% wrong; a certificate in 2 of 50 | 49.5%, 1.7% wrong | 37.4%, 1.8% wrong; a certificate in 42 of 50 |
| 5% | 42.5%, 3.1% wrong | 45.1%, 3.4% wrong | 43.1%, 3.0% wrong | 10.7%, 4.3% wrong; a certificate in 17 of 50 | 67.0%, 3.4% wrong | 68.6%, 3.5% wrong |
| 10% | 58.1%, 7.6% wrong | 60.5%, 7.8% wrong | 63.2%, 7.2% wrong | 62.3%, 7.6% wrong | 80.8%, 7.7% wrong | 82.7%, 7.6% wrong |
| 20% | 76.4%, 17.4% wrong | 77.4%, 17.5% wrong | 81.3%, 16.6% wrong | 81.5%, 16.5% wrong | 94.6%, 16.5% wrong | 94.8%, 16.5% wrong |

**Against what I expected for the quiz questions.** Agreement for
33.2% (30% to 40%; right). An agreeing answer wrong 7.2% of the time
(3% to 8%; right, and above the 5% I named as the point where the strict end
suffers). 3%: 7.2%, 1.7% wrong; a certificate in 18 of 50 (more than 22 partitions and 12% to 30%;
wrong, it is worse). 5%: 45.1%, 3.4% wrong (42% to 50%; right). 10%: 60.5%, 7.8% wrong
(58% to 63%; right).

**What it says.** Agreement is real evidence and it is not clean enough. For
quiz and science questions it adds one to three points of answers at promises
from 5% to 15%. At 3% it takes answers away in both, and for the
passage-removed questions, where the two answers agree for one question in
nine and are then wrong one time in six, it wrecks the 5% promise. The risk
written down beforehand is what happened: the two ways of asking share their
mistakes, and the rule puts shared mistakes first.

**What follows.** Nothing is changed. A rule that helps two kinds a little at
middling promises and harms the strictest promise and the third kind is not an
improvement, and picking it only where it helps would be choosing on
evaluation questions. Parts R and S are both reported as attempts that did not
earn a place. What they leave behind is narrower than either: a second answer
is worth something as evidence, and using it properly needs a score fitted on
questions that have been asked both ways, which the training questions have
not been.

### 2026-10-11, 21:17. Part T, added after everything above was seen and reported

**Why.** The numbers that are still small are all strict promises, and the
tables already on file say why. For the looked-up quiz questions a 3% promise
answers 9.5% and can be made in 22 partitions of 50, while a threshold chosen
with hindsight on the same test questions would answer 42.5% inside 3%. For
the explanation questions a 3% promise answers 7.4% against 32.9% with
hindsight. The answers are there to be given; what is missing is enough
calibration questions for the bound to say so. Every held-out number in this
round calibrates on 60% of a set and tests on 40%. The certificate that is
issued and used calibrates on all of it. So the 60% tables understate what
the issued certificate can promise, by an amount nobody has measured.

It also answers, without the graphics card, a question I put to the user an
hour ago and should have answered myself: whether generating more quiz
questions to calibrate on would be worth two or three hours of it.

**What is run** (`bench/calibration_share.py`, each step once, one file each):
three analyses of this round with exactly one thing changed, the share of the
questions that calibrate, at 80% and at 90% (the rest is the test, on the same
fifty seeds, the `fallback` search, delta 0.05, the same scores, graders and
labels as the registered step):

1. the looked-up quiz questions, the rule's labels (part J), promises 3% to 40%;
2. the explanation questions with the labels two readings agree on (part P),
   promises 2% to 20%;
3. round 5's mix with the labels two readings agree on, one threshold for
   passages handed over and one for passages looked up, at 2% (part O).

The option `--cal-frac` existed for `abstain analyze`; for `abstain groups` it
is added for this, with a test, and a file name of its own so the registered
files cannot be overwritten.

**How it is to be read.** The 60% numbers stay the round's registered results
and stay in every headline. These are reported beside them, all of them,
whichever way they come out, as a measurement of how much the split costs.
With 90% calibrating the test is a tenth of the set (250 quiz questions), so
a single partition's share of wrong answers is rough; the averages over fifty
partitions are what is quoted. This is the third thing tried tonight after
the results were seen. Unlike parts R and S it changes no rule and no score
and has nothing to choose, which is why I think it is worth a line; but it
was thought of after looking, and is marked so.

**What I expect.**

| | 60% (on file) | 80% | 90% |
|---|---|---|---|
| quiz, 3% promise: answered | 9.5%, in 22 of 50 | 12% to 20%, in 26 to 40 | 14% to 25%, in 28 to 45 |
| quiz, 5% promise: answered | 42.5% | 43% to 46% | 43.5% to 47% |
| explanations, 3% promise: answered | 7.4%, in 23 of 50 | 9% to 16% | 11% to 20% |
| explanations, 5% promise: answered | 36.3% | 36.5% to 39% | 37% to 40% |
| mix at 2%, two thresholds: answered | 47.1% | 48% to 54% | 49% to 56% |

The share of wrong answers among those given should stay under each promise
on average. If the 3% rows do not move, more calibration questions are not
what those promises lack and the graphics-card option was a poor one. If they
move by a few points, the split was hiding a little and the rest needs a
better score, which means a better model or retriever, not more of the same
questions.

**Time.** The user's deadline for all work is 22:30 tonight. No step is
started at or after 21:50; a step that has not run is reported as not run.

### 2026-10-11, 21:29. Part T, as it came out

All six steps ran once, on the processor, starting at 21:17 and taking about
ten minutes; no answer was generated. The 60% columns repeat the registered files. The last column is
what a threshold chosen with hindsight on the test questions would answer
(60% split), roughly the most any amount of calibration could reach with this
score.

Quiz questions, looked up (2,500, the rule's labels):

| promise | 60% calibrating (registered) | 80% | 90% | with hindsight |
|---|---|---|---|---|
| 3% | 9.5%, 1.4% wrong; in 22 of 50 | 28.6%, 2.0% wrong; in 46 of 50 | 30.3%, 1.8% wrong | 42.5% |
| 5% | 42.5%, 3.1% wrong | 44.8%, 3.6% wrong | 45.0%, 4.0% wrong | 51.1% |
| 7.5% | 52.0%, 5.3% wrong | 53.6%, 6.1% wrong | 54.6%, 6.8% wrong | 57.9% |
| 10% | 58.1%, 7.6% wrong | 58.0%, 8.0% wrong | 58.2%, 8.3% wrong | 62.6% |
| 20% | 76.4%, 17.4% wrong | 77.1%, 18.1% wrong | 77.0%, 18.2% wrong | 80.7% |

Explanation questions, the labels two readings agree on (5,240):

| promise | 60% calibrating (registered) | 80% | 90% | with hindsight |
|---|---|---|---|---|
| 2% | 1.2%, 1.7% wrong; in 6 of 50 | 0.2%, 3.3% wrong; in 1 of 50 | 0.2%, 4.5% wrong; in 1 of 50 | 21.2% |
| 3% | 7.4%, 2.2% wrong; in 23 of 50 | 12.9%, 1.5% wrong; in 42 of 50 | 15.5%, 1.2% wrong | 32.9% |
| 5% | 36.3%, 3.4% wrong | 38.6%, 3.6% wrong | 39.0%, 3.6% wrong | 42.6% |
| 10% | 52.2%, 8.1% wrong | 52.9%, 8.3% wrong | 54.0%, 8.7% wrong | 59.7% |

The mix at 2% (10,914), one threshold for passages handed over and one for
passages looked up:

| calibrating | the pool, two thresholds | passages handed over | passages looked up | one threshold, for comparison |
|---|---|---|---|---|
| 60% (registered) | 47.1%, 1.4% wrong | 64.0%, 1.4% wrong; in 50 of 50 | 2.6%, 2.6% wrong; in 3 of 50 | 60.4%, 1.6% wrong |
| 80% | 55.8%, 1.5% wrong | 64.7%, 1.5% wrong; in 50 of 50 | 32.0%, 1.4% wrong; in 32 of 50 | 61.4%, 1.6% wrong |
| 90% | 60.0%, 1.3% wrong | 64.4%, 1.5% wrong; in 50 of 50 | 48.3%, 0.9% wrong; in 50 of 50 | 61.9%, 1.7% wrong |

**Against what I expected.** Quiz at 3%: 28.6% in 46 of 50 at 80%
(12% to 20%, in 26 to 40; wrong, it is higher) and 30.3% in 50 of 50
at 90% (14% to 25%, in 28 to 45; wrong, it is higher). Quiz at 5%: 44.8% and
45.0% (43% to 46%, right; 43.5% to 47%, right). Explanations at 3%:
12.9% and 15.5% (9% to 16%, right; 11% to 20%, right).
Explanations at 5%: 38.6% and 39.0% (36.5% to 39%, right; 37% to
40%, right). The mix at 2%: 55.8% and 60.0% (48% to 54%, wrong, it is higher;
49% to 56%, wrong, it is higher).

**The share of wrong answers.** Under its promise on average in every row of
the two tables but one, and for every kind in the mix. The one is the
explanation questions at 2% (60%: 1.2%, 1.7% wrong; in 6 of 50; 80%: 0.2%, 3.3% wrong; in 1 of 50; 90%: 0.2%, 4.5% wrong; in 1 of 50): where a certificate could be
issued at all it was in a handful of partitions, and at 80% and again at 90%
the single partition that got one answered wrongly more often than 2%. One
certificate in fifty that does not hold is inside the one-in-twenty the
method allows for, and it is also all the evidence there is at 2% for these
questions, and it is bad; no 2% promise is on offer for them at any share.

In the mix the registered 60% file has the same thing in small: the looked-up
threshold existed in 3 partitions of 50 and the answers it let through there
were wrong 2.6% of the time, over the 2% promise. Three partitions are too
few to read, and with 80% and 90% calibrating that kind is at 1.4% and 0.9%.

**What it says.** The strictest promises that could be made at all were short
of calibration questions and not of answers. For the quiz questions a 3%
promise goes from 9.5% of the questions in 22 partitions of 50 to
30.3% in 50 of 50, with 1.8% of the answers wrong. In the mix at 2% the
looked-up science questions' own threshold could be certified in 3 partitions
of 50 with 60% of them calibrating and in 32 and 50 with 80% and 90%, which
is the whole of the pool's move from 47.1% to 60.0%. Promises of 5% and looser
move by one to three points or not at all: those were never short of
calibration questions. The explanation questions at 5% go from 36.3% to
39.0%, under a ceiling of 42.6%: three in five are still refused, and that
is the score, as the ceiling already said.

**What it does not say.** It does not say that the certificate issued on all
2,500 quiz questions answers 30% at a 3% promise; that certificate has no
questions left over to be checked on, which is why the split exists. It says
that what can be checked moves that way as the split is narrowed. With 90%
calibrating a partition's test is 250 quiz questions, so a single partition's
share of wrong answers is rough and only the averages are quoted. And this
was thought of after every other result of the round was seen.

**What follows.** The 60% numbers stay the registered results and the ones in
the headlines; these are printed beside them. For the question I put to the
user: more looked-up quiz questions to calibrate on would lift the 3% promise
and almost nothing else, and the most they could add at 3% is the distance to
the ceiling, about 12 points. That is worth knowing and not worth three
hours of the graphics card tonight.

### 2026-10-11, 21:53. Part U, added after part T was seen: its test on questions no certificate saw

**Why.** Part T's numbers came from narrowing a split after the results were
seen, and its own entry says what it could not show: what a certificate
calibrated on all of a set does on questions that had no part in it. That
test can be made tonight, on the processor, for two of the three sets.

**What is run** (`bench/confirm_strict.py`, each step once, one file each, the
existing `certify` and `check` commands, the `fallback` search, delta 0.05):

1. *Quiz questions, looked up.* The only looked-up quiz questions outside the
   2,500 are the 1,000 the score is fitted on. They are halved by position in
   their file (the order they were drawn in). The score is fitted on the first
   500; a certificate is issued with it on all 2,500 evaluation questions at
   3% and at 5%; each is applied to the second 500. Then the halves change
   places. So 1,000 questions are each tried once, by a certificate they did
   not calibrate and a score they did not fit. The frozen grader throughout.
2. *Explanation questions.* A 3% certificate on all 5,240, the labels two
   readings agree on, applied to the fresh test's 407 explanation questions,
   whose labels nobody read: the same check that was made at 5% (162 answered,
   4 wrong).

Nothing can be done tonight for the mix at 2%: every question of its kinds is
either in it or fitted its score, and halving six training sets is not a
last-half-hour job.

**What I have seen.** Part T's tables. Of the 1,000 training questions: how
often their looked-up text holds an accepted answer (it chose three passages),
and nothing about how they fare under any certificate. The score
fitted on 500 questions is not the registered one (fitted on 1,000) and
should rank a little worse. The number of passages was chosen on these 1,000
questions, by a rule that never looked at an answer.

**What I expect.** Quiz at 3%, the two halves together: 240 to 340 of the
1,000 answered (part T at 90%: 30.3%), and 12 or fewer of the answers wrong
(3% of 300 is 9). Quiz at 5%: 400 to 470 answered, 5% or fewer of them wrong.
Explanations at 3%: a certificate can be issued; 40 to 90 of the 407 answered,
3 or fewer wrong.

**How it is to be read.** Whatever comes out is reported. If the 3% quiz
certificates answer about three in ten of the questions they never saw and
keep their promise, part T's reading stands on something that was written
down first. If they answer far fewer, or break the promise, part T was
flattering and the README will say so in the same place. The registered 60%
tables stay where they are either way: they are the round's design, and this
is one evening's addition to it.

**Time.** No step is started at or after 22:08; a step that has not run is
reported as not run.

### 2026-10-11, 21:57. Part U, as it came out

All ten steps ran once, on the processor, at 21:54 to 21:56; no answer was
generated. Every certificate asked for could be issued.

Quiz questions, looked up. Each certificate is calibrated on all 2,500
evaluation questions with a score fitted on one half of the 1,000 training
questions, and tried on the other half:

| promise | score fitted on | the certificate, on its own 2,500 | tried on | answered | of those, wrong |
|---|---|---|---|---|---|
| 3% | the first 500 | 645 of 2,500 (25.8%), 5 wrong | the second 500 | 151 of 500 (30.2%) | 6 (4.0%) |
| 3% | the second 500 | 807 of 2,500 (32.3%), 13 wrong | the first 500 | 170 of 500 (34.0%) | 7 (4.1%) |
| 3% | both | | all 1,000, each tried once | **321 of 1,000 (32.1%)** | **13 (4.0%)** |
| 5% | the first 500 | 1,048 of 2,500 (41.9%), 34 wrong | the second 500 | 231 of 500 (46.2%) | 11 (4.8%) |
| 5% | the second 500 | 1,048 of 2,500 (41.9%), 39 wrong | the first 500 | 218 of 500 (43.6%) | 9 (4.1%) |
| 5% | both | | all 1,000, each tried once | **449 of 1,000 (44.9%)** | **20 (4.5%)** |

Explanation questions, the labels two readings agree on, a certificate on all
5,240 tried on the fresh test's 407:

| promise | the certificate, on its own 5,240 | answered of the 407 | of those, wrong |
|---|---|---|---|
| 3% | 846 of 5,240 (16.1%), 14 wrong | 67 of 407 (16.5%) | 1 (1.5%) |
| 5% (measured earlier) | | 162 of 407 (39.8%) | 4 (2.5%) |

**Against what I expected.** Quiz at 3%: 321 of 1,000 answered (240 to 340;
right), 13 of them wrong (12 or fewer; wrong). Quiz at 5%: 449 answered,
4.5% wrong (400 to 470, 5% or fewer; right). Explanations at 3%: a certificate
was issued, 67 of 407 answered, 1 wrong (40 to 90, 3 or fewer; right).

**What it says.** Half of part T's reading is confirmed and half is not. A
3% certificate calibrated on every quiz question answers 32.1% of questions it
never saw, which is what part T said (30.3% with 90% calibrating) and three
times the registered 9.5%. But of those answers 4.0% were wrong, and the
promise was 3%. Both halves came out over it (4.0% and 4.1%). If the true share
were exactly 3%, 13 or more wrong among 321 would turn up about one time in
6, so this is inside what chance allows and the command's own verdict on each
half is "above target, within noise". It is still not a promise seen to be
kept, and I said beforehand that 12 was the line. At 5% the same test holds:
44.9% answered, 4.5% wrong. For the explanation questions the 3% certificate
answers 16.5% of the outside questions with 1 wrong among 67, which holds and
is still five questions in six refused.

**What I cannot tell.** Whether the extra point at 3% is chance or a small
difference between the two draws of quiz questions (the 1,000 were drawn and
answered before the 2,500, and the number of passages was chosen on them).
321 answers cannot separate 3% from 4%. Fresh quiz questions in the
thousands could, and that is the graphics card for some hours.

**What follows.** The README says this in the same place as part T, in these
words: the 3% quiz certificate answers about a third of unseen questions and
was 4.0% wrong on them, over its promise by a point and within noise. The
registered tables are unchanged. Nothing is promoted to a headline.

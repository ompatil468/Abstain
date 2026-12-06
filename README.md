# abstain

A wrapper that makes a language model refuse questions, and comes with a
statistical statement about the ones it still answers. The answer always comes
from your model; abstain only decides whether to pass it on.

## Attach it to your model

```bash
git clone <this repository> && cd abstain
pip install ".[connect]"
abstain setup
```

`abstain setup` asks which model, tries five questions, says what the rest will
cost, then asks that model about 2,000 labelled questions to learn when it can be
trusted. You get a certificate for that model:

```python
import abstain

ai = abstain.load("~/.abstain/ollama-llama3.2/passage-5.calib.json")
print(ai.ask("Who designed the main facade?", context=passage))   # the model's answer, or a refusal
print(ai.guarantee)                                               # what is promised, and on what
```

| your model | how | what abstain can read | calls a question |
|---|---|---|---|
| Ollama, LM Studio, llama.cpp | `abstain setup --provider ollama --model llama3.2` | what the server reports | 4 to 17 |
| any server speaking the OpenAI protocol | `abstain setup --provider openai --base-url URL --model NAME` | what the server reports | 4 to 17 |
| Claude (`pip install ".[claude]"`) | `abstain setup --provider claude --model claude-haiku-5-5` | text | 17 |
| a Hugging Face model on your machine (`pip install ".[local]"`) | `abstain setup --provider hf --model NAME` | activations and probabilities | local |

Four things worth knowing first:

- **A certificate belongs to one model and one version.** Nobody can calibrate yours
  for you. If the server starts reporting another version, abstain warns you.
- **A model that shows less answers fewer questions.** The promise does not loosen;
  more gets refused. On questions a model mostly gets wrong, the honest result is
  mostly refusal, and at a strict promise there may be no certificate at all. `setup`
  says so.
- **Calibrate on your own questions if you have them** (`--questions-file`, JSON lines
  with `question`, `answers`, and optionally `context`). The promise holds for questions
  like the ones it was calibrated on, graded the way they were graded. The public sets
  (`--kind passage`, `--kind memory`) stand in when you have none.
- **Your key is read from the environment and never saved.** Questions go to your
  model's provider and nowhere else. Hosted calibration costs money: `setup` shows the
  calls and tokens before spending, and asks.

**What this has and has not been tested on:** two models of one family. Qwen2.5-1.5B,
loaded here with full access, and Qwen2.5-3B, reached through `abstain setup` over HTTP the
way anyone else would reach theirs. Both answered short questions, with a passage and from
memory. The 3B was tested twice: in 4 bits behind a small OpenAI-protocol server of our own
([round 11](#round-11-a-second-model-through-the-door-anyone-else-would-use)), and as
`qwen2.5:3b` in a real Ollama
([round 12](#round-12-the-same-model-in-a-real-ollama)). Each time, on 2,500 unseen
questions, no promise was broken. **Not tested:** LM Studio, llama.cpp's own server, vLLM,
Claude or any hosted model. Those connectors are written and tested against fake servers,
never against the real thing. Also not tested: other model families, and long answers, code,
or anything where "right" is not a short answer.

On a machine with little free memory, start Ollama with `LLAMA_ARG_CACHE_RAM=0`. Ollama's
engine keeps past prompts in memory, up to 8 GB by default, and calibration sends thousands of
them ([round 12](#round-12-the-same-model-in-a-real-ollama)).

## What it looks like

```text
$ abstain ask --calibration artifacts/fresh/squad_open_fresh.calib.json --context-file bench/demo_passage.txt

guarantee: at most 5.0% of answered questions are wrong, with 95% confidence,
           provided traffic resembles the 7029 calibration questions

Q  In what year was the telescope launched?
A  1990  [score 0.104 <= 0.693]
   10 samples said: '1990'

Q  Who is the telescope named after?
A  Edwin Hubble  [score 0.085 <= 0.693]
   10 samples said: 'Edwin Hubble', 'the astronomer Edwin Hubble'

Q  Who commanded the 1993 servicing mission?          <- not in the passage
-  (refused: score 0.838 > 0.693)
   10 samples said: 'astronauts', 'Edwin Hubble', 'Astronaut James Geraint Crombleholme',
   'Astronauts', 'space shuttle disctcovery'

Q  What fixed the blurry images?                      <- in the passage
A  corrective optics  [score 0.611 <= 0.693]
   10 samples said: 'corrective optics during a servicing mission', 'corrective optics',
   'astronauts installed corrective optics', 'during a servicing mission',
   'Corrective optics', 'Astronauts installed corrective optics during a servicing mission in'
```

That transcript is real (`artifacts/fresh/ask_transcript.txt`, wrapped to fit; the
two arrows are mine), on a passage the model had never seen. The third question is
the point of the project: asked for something the passage does not contain, the
model's best guess is "Astronauts", its samples wander from there to Edwin Hubble
and to an astronaut who never existed, and the wrapper declines to pass any of it
on. The fourth is the one the first two versions got wrong in the other direction:
"corrective optics" is right, and both of them refused it
(`artifacts/ask_transcript.txt`). This one answers it, by a narrow margin.

The refusal threshold is not a tuning knob. It is calibrated so that:

> **At most α of the answered questions are wrong, with probability 1−δ over the
> calibration set, as long as the traffic resembles the calibration data.**

Every clause in that sentence is load-bearing, and the last one is the one that
breaks in production. This README spends as much space on where the guarantee
fails, and on what I got wrong while building it, as on where it holds. The
registered test of round 10 found a clause the sentence leaves out: the promise
is also about how "wrong" is graded. This certificate was calibrated against
SQuAD's validation answers, which usually list several accepted wordings. Graded
against one wording each, the same certificate is refuted ([round 10](#round-10-the-proof-on-questions-nobody-had-seen)).

---

## The result

One small model (Qwen2.5-1.5B-Instruct) on a 4 GB laptop GPU, ten samples per
question, four settings chosen to span easy to impossible. Every number in this
table comes from questions that had never been through the model when the rules
of the test were written down ([how it was tested](#how-this-was-tested)):

| setting | wrong if it answers everything | with the wrapper |
|---|---|---|
| passage supplied (SQuAD, 7,029 questions) | **9.7%** | promise 5%: answers **84.6%**, 4.2% of them wrong<br>promise 3%: answers **72.8%**, 2.4% wrong<br>promise 2%: answers **60.7%**, 1.5% wrong |
| science questions with a supporting passage (SciQ, 883) | 7.0% | promise 5%: answers **87.9%**, 2.7% wrong |
| science questions, no passage (SciQ, 4,000) | **49.2%** | promise 20%: answers **39.9%**, 17.5% wrong<br>promise 30%: answers 58.9%, 27.2% wrong<br>promise 40%: answers 76.6%, 37.5% wrong |
| the SQuAD questions with the passage removed (2,000) | **87.4%** | promise 50%: answers 2.0%, 39.3% wrong, and the promise could be made in only 30 partitions of 50<br>promise 30%: refuses everything |

These are four different situations, not four grades of one. With a passage the
model is right nine times in ten and the wrapper's job is to find the tenth. On
science questions from memory it is right half the time, and the wrapper can pick
out the 40% of questions on which it is right five times in six. With the passage
taken away from questions that were written about that passage, it is wrong seven
times in eight, and the correct output is refusal. The wrapper refuses 98% of
those questions and could promise "at most half wrong" in only 30 partitions of
50. Someone who already knew every right answer could have answered only 10.6%
of them under that promise. A wrapper cannot make a model know things. What it
can do is say so.

A fourth round went back for the small numbers in that table, and for a question
the table does not answer, under rules of its own written in advance
([round 4](#round-4-the-numbers-the-fresh-test-left-small)):

| added in round 4 | wrong if it answers everything | with the wrapper |
|---|---|---|
| 4,000 more science questions with a supporting passage | 7.3% | promise 5%: answers **93.2%**, 3.8% wrong<br>promise 3%: answers **83.8%**, 2.2% wrong<br>promise 2%: answers **70.8%**, 1.4% wrong<br>(with the 883 above, a 3% promise could be made in 8 partitions of 50 and a 2% promise in none) |
| every kind of question mixed, one score and one threshold (10,914) | 20.4% | promise 5%: answers **65.6%**, 4.2% wrong |
| "how", "why" and "other" questions on their own (SQuAD, 3,000) | **34.1%** | promise 10%: answers 25.1%, 6.4% wrong<br>promise 5%: cannot be made |
| general-knowledge questions from memory (TriviaQA, 2,500) | **63.1%** | promise 20%: answers **26.1%**, 15.6% wrong<br>promise 30%: answers 39.6%, 25.6% wrong<br>promise 40%: answers 51.9%, 35.8% wrong |
| the questions change under a 5% certificate, from general ones with a passage to science from memory | 813 wrong answers go out (31.8% of what it answers) | with the tripwire: **16** |

A fifth round went back once more, mostly by giving the model something to
read when a question arrives without a passage
([round 5](#round-5-the-numbers-round-4-left-small)):

| added in round 5 | wrong if it answers everything | with the wrapper |
|---|---|---|
| the 2,000 passage-removed questions again, each with a paragraph looked up by keyword search | **30.2%** (from memory: 87.4%) | promise 5%: answers **43.1%**, 3.0% wrong<br>promise 10%: answers 63.2%, 7.2% wrong |
| 3,002 science questions without a passage, each with a paragraph looked up | **20.9%** (from memory: 49.5%) | promise 5%: answers **67.0%**, 3.4% wrong<br>promise 3%: answers 49.5%, 1.7% wrong |
| every kind of question mixed again, the same 10,914, with those science questions looked up | 12.6% (round 4: 20.4%) | promise 5%: answers **78.0%**, 4.2% wrong (round 4: 65.6%) |
| 2,240 more "how", "why" and "other" questions | 34.6%, or 30.6% by an optional grading rule added this round | promise 5%: answers 3.3%, in 22 partitions of 50<br>by the new grading: answers **8.2%**, 1.1% wrong, in 49 of 50 |
| both draws of science questions with a passage as one set (4,883) | 7.3% | promise 3%: answers **83.7%**, 2.2% wrong<br>promise 2%: answers 70.4%, 1.3% wrong |

The lookup rows are for questions worded like the datasets' own. Asked six
questions in my own words, live, the wrapper refused all six, three of which it
had right ([the transcript](#asked-live-in-my-own-words-it-refused-everything)).

A sixth round went back to the four numbers round 5's own report had called
small ([round 6](#round-6-the-numbers-round-5-left-small)):

| what was small | before | round 6 |
|---|---|---|
| general-knowledge quiz questions under a 20% promise | answers 26.1%, from memory (round 4's 2,500 questions) | 2,500 new quiz questions, each with three passages looked up among 438,718 cut from Wikipedia pages: answers **76.4%**, 17.4% wrong<br>promise 10%: answers 58.1%, 7.6% wrong<br>promise 5%: answers 42.5%, 3.1% wrong<br>wrong if it answers everything: 32.3%<br>the same 2,500 questions from memory: 59.4% wrong, and a 20% promise answers 35.1% |
| questions in my own words, asked live | six asked, six refused | twelve asked, twelve answered, twelve right |
| "why" and "how" questions under a 5% promise | answers 8.2% | answers **36.3%**, 3.4% wrong, once two readers had checked the answer key (49 labels changed)<br>that certificate on 407 questions that had no part in it: 162 answered, 4 wrong |
| every kind of question mixed, under a 2% promise | answers 41.0%, a certificate in 45 partitions of 50 (round 4: 44.0%) | answers **60.4%**, 1.6% wrong, in 50 of 50, with 49 labels two readers agree on<br>47.1% if each kind has to keep the promise on its own |

The first two rows are graded by the same frozen rule as everything above. The
last two rest on answers that two readers both found the rule had failed
wrongly; the round's section gives them beside the rule's numbers and says what
they can and cannot support. And the quiz row has an easy library: the pages
searched are the ones TriviaQA gathered for its own questions, so a page about
the answer is nearly always among them.

Every row above calibrates on 60% of its questions and tests on the rest, as
registered. Measured last of all, with nothing else changed
([what the strictest promises were short of](#what-the-strictest-promises-were-short-of-questions-to-calibrate-on)):
with 80% and then 90% of the questions calibrating, a 3% promise on the quiz
questions answers 28.6% and 30.3% where the registered split gives 9.5%, and
the mix at 2% with each kind keeping the promise answers 55.8% and 60.0%
where it gives 47.1%. Promises of 5% and looser hardly move, and "why" and
"how" questions at 5% go only from 36.3% to 39.0%.

That was then put to a test written down first
([on questions no certificate saw](#the-same-promises-tried-on-questions-no-certificate-saw)).
A 3% certificate calibrated on all 2,500 quiz questions answered 321 of 1,000
others, so the amount answered is real; but 13 of those answers were wrong,
4.0%, a point over the promise and within noise, so the promise itself was
not seen to be kept. At 5% it was: 449 answered, 4.5% wrong.

A refusal has two sides, and either number alone can be made to look good:
refusing everything blocks every wrong answer. For the passage setting, both:

| promise | answers | of its answers, wrong | wrong answers it blocks | right answers it keeps | the most hindsight could answer |
|---|---|---|---|---|---|
| 2% | 60.7% | 1.5% | 90.5% | 66.2% | 68.6% |
| 3% | 72.8% | 2.4% | 81.8% | 78.7% | 77.2% |
| 5% | 84.6% | 4.2% | 63.1% | 89.8% | 87.9% |
| 7.5% | 93.3% | 6.4% | 38.4% | 96.7% | 96.1% |

Numbers are means over 50 random calibration/test partitions (60% calibration,
40% held out), and "wrong" is always measured on the held-out part. A certificate
could be issued in **all 50** partitions at every promise in that table. Held-out
data statistically contradicted a certificate in 1 partition of 50 at 2% and at
3%, and in none at 5% and 7.5%, against a budget of 5%. The last column is the
share that could have been answered at that error rate by someone who already
knew which answers were wrong; promising in advance costs between 3 and 8 points
of it.

The same table where half the answers are wrong to begin with, science questions
with no passage:

| promise | answers | of its answers, wrong | wrong answers it blocks | right answers it keeps | the most hindsight could answer |
|---|---|---|---|---|---|
| 10% | 11.9% | 6.2% | 98.4% | 21.9% | 21.6% |
| 20% | 39.9% | 17.5% | 85.8% | 65.0% | 45.3% |
| 30% | 58.9% | 27.2% | 67.5% | 84.7% | 63.8% |
| 40% | 76.6% | 37.5% | 41.8% | 94.7% | 80.9% |

A certificate could be issued in all 50 partitions at each of those. At the 20%
promise the held-out error came out above 20% in 9 of the 50 partitions (the
worst was 21.2%), which is what running close to the line looks like on about
640 answers; none was far enough above to contradict its certificate.

## How this was tested

Version 2 of this project was measured on 3,000 passage questions. Afterwards I
studied those results closely, to find out why some of the numbers were weak, and
that spends a test set: anything changed after such a study has in effect been
tuned on it. So the 3,000 were retired to practice data, and the table above was
measured once, on new questions, under rules written down before any of them had
been scored ([`artifacts/fresh/PROTOCOL.md`](artifacts/fresh/PROTOCOL.md)).

- **The same** model, prompts, grader, score and threshold search as version 2.
  No new signal and no change to what counts as a right answer.
- **Changed:** the fused score is fitted on 5,000 questions (version 2's 2,000
  training questions plus its 3,000 retired evaluation questions), and the fresh
  set is large enough to calibrate on 4,217 questions where version 2 had 1,800.
  The other three settings follow the same recipe: each score is refitted on that
  setting's old training questions plus its retired evaluation questions. For the
  passage-removed setting, which had no training questions of its own before, the
  training set was picked by a rule fixed in advance, on the old questions.
- **Fresh** means the part of each dataset nothing had touched: 7,029 SQuAD
  validation questions, SciQ's unused test split, and SciQ training questions
  nothing had been fitted on. No question repeats one that was used before.
- **Once.** Each step writes one file, and the script skips a step whose file
  exists. What I expected to see was written down too. I was wrong, in the
  pleasant direction, and the next section is about why that is not all good
  news.

The certificate version 2 shipped was also tested as an object, which splitting
one dataset fifty ways cannot do. `abstain check` took the saved threshold and the
saved scorer file, changed nothing, and applied them to the 7,029 new questions:

| version 2's certificate: at most 5% of answers wrong | on 7,029 questions it had never seen |
|---|---|
| answered | 5,732 (81.5%) |
| of those, wrong | 216, which is **3.77%** (95% upper bound 4.21%) |
| wrong answers blocked, right answers kept | 68.3%, 86.9% |

The promise held.

## What was weak in version 2, and what the fresh test says

| | version 2, on its own 3,000 questions | fresh test |
|---|---|---|
| promise 3%: answered | 39.2% | **72.8%** |
| promise 2%: answered | 8.8%, a certificate in 42% of partitions | **60.7%**, a certificate in all 50 |
| promise 5%: answered | 78.5% | 84.6% |
| promise 5%: wrong among the answers | 3.7% | 4.2% |
| "why" questions at the 5% promise: wrong | 17.0%, of 40 questions | 5.5%, of 107 |
| science, no passage, promise 20%: answered | 20.4% | **39.9%** |
| science, no passage, promise 10%: answered | 2.0%, a certificate in 24% of partitions | 11.9%, a certificate in all 50 |
| science with a passage, promise 5%: answered | 81.0% | 87.9% |
| science with a passage, promise 3%: answered | 21.4%, a certificate in 34% of partitions | 4.0%, a certificate in 16% |
| passage removed | nothing could be certified | nothing at a 30% promise; at 50%, a certificate in 30 partitions of 50 and 2.0% of questions answered |

**Most of the distance between those two columns is not an improvement I made.**
The fresh test changed three things at once, so I separated them afterwards (these
runs were not in the protocol; they are labelled `explore` in `artifacts/fresh/`):

| passage questions: share answered | promise 2% | promise 3% | promise 5% |
|---|---|---|---|
| version 2 as reported: its own 3,000 questions, 1,800 of them for calibration | 8.8% | 39.2% | 78.5% |
| the same score, the same 1,800 calibration questions, **the fresh questions** | 43.9% | 65.6% | 81.6% |
| … and 4,217 calibration questions | 53.0% | 68.4% | 83.8% |
| … and the score refitted on 5,000 questions (**the fresh test's result**) | **60.7%** | **72.8%** | **84.6%** |

(A partition where no certificate can be issued counts as answering nothing. At
the 2% promise that was 58% of version 2's partitions and 12% of the second
row's; in the last two rows every partition was certified.)

The first step changes nothing except which questions are asked, and it is the
largest. Version 2's 3,000 questions were unusually hard on a strict promise.
Among the 30% of answers its score was most confident about, 12 of 900 were wrong
(1.33%); in the fresh set, 10 of 2,108 (0.47%). Same model, same score, same
shuffle of the same dataset. A gap that size turns up by chance about one time in
sixty (p = 0.017, and I looked at more than one cut-off). A strict certificate is
decided by exactly those few answers, which is why twelve errors, where the fresh
set's rate would have given four, moved the 3% figure by twenty-six points. To check it was not ordinary wobble I
drew 3,000 fresh questions at random sixty times and measured each draw the way
version 2 was measured: at a 3% promise the answer ranged from 54.9% to 71.6% and
never came near 39.2%.

What follows from that:

- **What this round's two changes are worth**, on identical questions: 43.9% →
  60.7% answered at a 2% promise, 65.6% → 72.8% at 3%, 81.6% → 84.6% at 5%. More
  calibration data and the refitted score contribute about equally.
- **Version 2's method was better than version 2's measurement of it.** On all
  10,029 questions its score had never been fitted on, pooled, it answers 67.1%
  at a 3% promise and 49.5% at 2%.
- **I do not know which sample is the unusual one.** If the fresh set is the kind
  one, the top table flatters the system and the pooled figures are the better
  guide. Either way, the share answered under a strict promise is known far less
  precisely than a spread over fifty partitions of one dataset suggests, and
  version 2's write-up did not say so.
- **One thing it is not:** the refitted score has seen older questions about the
  same 48 Wikipedia articles the fresh questions come from, which could have
  taught it the articles. Scoring every fresh question twice, once by a score
  that had seen its article and once by one that had not, shows no difference
  (ranking quality 0.879 against 0.877).

The science rows were taken apart the same way, and they tell a different story
(share of no-passage science questions answered at a 20% promise):

| | answered | of the answers, wrong |
|---|---|---|
| version 2 as reported: its own 1,000 questions, 600 of them for calibration | 20.4% | 11.4% |
| the same score, the same 600 calibration questions, **the fresh questions** | 24.4% | 12.8% |
| … and 2,400 calibration questions | 39.9% | 17.7% |
| … and the score refitted on 2,500 questions (**the fresh test's result**) | 39.9% | 17.5% |

Here the sample is worth four points and the refitted score nothing. Nearly all of
it is calibration data, and the second column shows what calibration data buys:
not better judgement about which answers are right (ranking quality went from
0.843 to 0.847) but less waste. With 600 calibration questions the certificate
had to stop at 12.8% wrong to be sure of staying under 20%; with 2,400 it can go
to 17.7% and still be sure. The wrapper answers two thirds more questions by using
the error it was always allowed.

The other two science rows are a gain and a loss. With a passage, the 5% promise
answers more (87.9% against 81.0%), on a set that is also a little easier (7.0%
wrong unguarded against 8.6%). The 3% promise got worse: only 883 unused science
questions come with a passage, so the calibration set is no larger than version
2's (529 questions against 532), and a 3% certificate could be issued in 8
partitions of 50 where version 2 managed 17. With calibration sets that small,
which of those two is nearer the truth is not something this data can say.
(Round 4 drew a third: 529 calibration questions from 4,000 new ones give 35 of
50. With 2,400 it is 50 of 50; see
[below](#more-science-questions-with-a-passage).)

The passage-removed row moved from nothing to almost nothing, and that is the
honest size of it. The score for that setting is now fitted on questions asked
without a passage (4,400 of them; ranking quality 0.838, where version 2's score,
fitted on passage questions, had 0.753 on its 400), and there are 1,200
calibration questions where there were 240. That is enough to sometimes promise
"at most half wrong" about two questions in a hundred. There are 252 right
answers among the 2,000 to find, and no score here separates them cleanly enough
for a promise anyone would want.

The "why" row has the same character. Seventeen percent came from 40 questions,
of which the wrapper answered fewer than half; on 107 questions it is 5.5%. The problem it pointed at is real
and is still there ([below](#4-an-overall-promise-can-hide-a-subgroup-that-is-served-much-worse)).

## Round 4: the numbers the fresh test left small

The fresh test left four numbers small, and someone reading the status page asked
a fifth question: why does all this seem to be about science? Each got an
experiment, under rules written before it ran
([`artifacts/round4/PROTOCOL.md`](artifacts/round4/PROTOCOL.md)). The table is
the short version. The sections after it are the long one, and they include the
two things I expected and did not get.

| what the fresh test left small | then | now | what it cost |
|---|---|---|---|
| science questions with a passage, under a 3% promise | a certificate in **8** partitions of 50 | in **50 of 50**, answering **83.8%**, 2.2% of them wrong. A 2% promise, which could not be made at all, in 50 of 50, answering 70.8% | 4,000 more questions. The step from 8 partitions to 35 is a different draw of questions and not the data; the step from 35 to 50 is the data ([below](#more-science-questions-with-a-passage)) |
| changed traffic: wrong answers let through after the questions change | **813** of 2,561 answers (31.8%, under a 5% promise) | **16**, with [a tripwire](#the-tripwire) that stops answering | a false alarm in 5 of 50 runs where nothing had changed, and after a trip nothing is answered |
| "how", "why" and "other" questions | 6.1% wrong under a 5% promise ("how": 6.9%), and no certificate of their own | a certificate of their own, at 7.5%, not 5%. On the fresh test's 407 such questions: 68 answered, **1 wrong** | it refuses five of them in six ([below](#explanation-questions-a-certificate-and-not-the-one-i-wanted)) |
| the passage taken away | nothing useful could be promised | the same. Not attempted | |
| "is this a science tool?" | every number was for one kind of question | one score and one 5% promise for the kinds mixed: answers **65.6%**, 4.2% wrong ([below](#one-system-for-every-kind-of-question)) | the average hides the from-memory answers, 11.0% wrong |
| | the only from-memory questions were a science quiz | general-knowledge questions, which the model alone gets 63.1% wrong: answers **26.1%** under a 20% promise, 15.6% wrong ([below](#general-knowledge-from-memory)) | three in four are refused |

The fourth row is a fact about the model and not about the wrapper. With its
passage taken away the model is right on 252 of 2,000 questions; there is no set
of answers there to promise anything about, and the wrapper's job is to refuse,
which it does. Everything else in the table is below.

### More science questions with a passage

The fresh test had 883 unused science questions that come with a supporting
passage, 529 of them for calibration, and a 3% promise could be issued in 8
partitions of 50. Round 4 generated 4,000 more, from a part of SciQ nothing had
touched, and refitted the score on every science-with-passage question already
retired (2,770). The model alone gets 7.3% of them wrong (the 883: 7.0%).

| promise | certificate in | answers | of its answers, wrong | wrong answers it blocks | right answers it keeps | the most hindsight could answer |
|---|---|---|---|---|---|---|
| 5% | 50 of 50 | 93.2% | 3.8% | 51.7% | 96.7% | 96.2% |
| 3% | 50 of 50 | **83.8%** | 2.2% | 75.4% | 88.5% | 89.5% |
| 2% | 50 of 50 | **70.8%** | 1.4% | 86.4% | 75.4% | 82.1% |

No certificate was contradicted by its held-out questions. Under the 2% promise
the wrapper answers seven questions in ten and is wrong about one answer in
seventy.

The plan included a control, written down beforehand, to separate "more data"
from "a kinder draw of questions": the new score with only 529 calibration
questions, as the fresh test had. I expected it to reproduce the fresh test's 8
of 50. It gave 35 of 50, which left two explanations, so a second control went
into the protocol before it was run: the fresh test's own score, which has seen
none of the extra training questions, on the new questions. One change at a
time:

| science questions with a passage, 3% promise | certificate in | answered, over all 50 partitions |
|---|---|---|
| the fresh test: 883 questions, 529 of them for calibration | 8 of 50 | 4.0% |
| the same score, the same 529, **the new questions** | 35 of 50 | 50.2% |
| … and 2,400 calibration questions | 50 of 50 | 83.2% |
| … and the score refitted on 883 more questions (**the result above**) | 50 of 50 | 83.8% |

The first step changes nothing except which questions are asked, and nothing I
did is in it. With 529 calibration questions a 3% certificate hangs on a handful
of confident wrong answers, and fifty partitions of the same 883 questions all
share the same handful. Either the 883 had an unkind handful or the 4,000 have a
kind one; this is the fresh test's lesson over again, and it is why the second
step matters more than its size suggests. With 2,400 calibration questions the
promise can be made every time, whatever the handful, and it answers 83% of
questions where it answered 50%. That step is what this round's data bought.
The third step is nothing: fitting the score on more questions did not make it a
better judge (0.904 against 0.901).

### Explanation questions: a certificate, and not the one I wanted

Under the fresh test's single threshold, the 407 "how", "why" and "other"
questions were answered 61.9% of the time and 6.1% of those answers were wrong,
over the 5% promised, and 407 were too few to give them a threshold of their
own. Round 4 generated 3,000 more (1,436 how, 898 other, 666 why) from the only
place left to find them, SQuAD's training split, and used the fresh test's score
unchanged.

They are hard. The model alone gets 34.1% of them wrong. Some of that is the
grader, by an amount I cannot measure: this split has one reference answer per
question where the validation split has several (the fresh test's 407 are 20.4%
wrong), which was written down as a handicap before the run.

| promise | certificate in | answers | of its answers, wrong | wrong answers it blocks | right answers it keeps | the most hindsight could answer |
|---|---|---|---|---|---|---|
| 5% | **0 of 50** | nothing | | | | 18.8% |
| 7.5% | 23 of 50 | 6.7% over all 50 (14.5% when it can promise) | 5.0% | 99.0% | 9.7% | 30.7% |
| 10% | 50 of 50 | **25.1%** | 6.4% | 95.1% | 35.6% | 41.2% |

A 5% promise cannot be made about these questions with this score, in any
partition, and more data did not change that. The last column says why: someone
who already knew which answers were wrong could have answered 18.8% of them at
that error rate. The protocol for this round says the explanation questions were
"short of data, not of method". For these questions that was wrong, and the
protocol now says so.

What the data did buy is a certificate that exists. At 7.5%, calibrated on all
3,000, it answers 484 of them, 22 wrongly. `abstain check` then applied it,
unchanged, to the fresh test's 407 explanation questions, which come from the
other split, have several reference answers, and had never been used to fit or
calibrate anything:

| the explanation certificate: at most 7.5% of answers wrong | on the fresh test's 407 explanation questions |
|---|---|
| answered | 68 (16.7%) |
| of those, wrong | **1**, which is 1.5% (95% upper bound 6.8%) |
| wrong answers blocked | 82 of 83 |
| right answers kept | 67 of 324 |

The promise held, on questions where the general certificate's did not. The price
is on the last line: it answers 16.7% of these questions where the general
threshold answered 61.9%. Whether that many fewer answers is worth an error rate
of 1.5% in place of 6.1% depends on what a wrong explanation costs whoever
asked.

### One system for every kind of question

It is not about science. The main test is 7,029 general questions on 48
encyclopedia articles, from the Super Bowl and Doctor Who to Genghis Khan, Kenya
and prime numbers; the science quiz is the second question set. But the question
had a point. Every number above is for one kind of question at a time, with a
score fitted for that kind. Nothing said what a single system does when the
kinds arrive mixed.

So: one fused score, fitted once on every retired question of every kind (11,287
of them, with and without passages, general and science), and one threshold. The
test is the fresh test's questions pooled, each kind once: 10,914 questions, of
which the model alone gets 20.4% wrong.

| one score, one threshold, promise of | answers | of its answers, wrong | wrong answers it blocks | right answers it keeps | the most hindsight could answer |
|---|---|---|---|---|---|
| 2% | 44.0% | 1.4% | 97.0% | 54.4% | 49.9% |
| 3% | 53.2% | 2.3% | 93.9% | 65.1% | 57.9% |
| 5% | 65.6% | 4.2% | 86.4% | 78.8% | 69.7% |
| 10% | 80.7% | 8.6% | 66.0% | 92.6% | 83.9% |

A certificate could be issued in all 50 partitions at every one of those. At the
5% and 10% promises, the two that were run in full, none was contradicted by its
held-out questions. The pooled score ranks answers
well across the mixture (0.909, where 0.5 is chance). That is higher than the
scores for one kind manage within their kind (0.881 on passage questions, 0.847
on science from memory), and it is not a better score: part of ranking a mixture
is telling the easy kind of question from the hard kind, which a passage gives
away.

That is also the catch, and it is the same one as in
[section 4 below](#4-an-overall-promise-can-hide-a-subgroup-that-is-served-much-worse).
A promise about the mixture is kept on average. Kind by kind, at the 5% promise:

| kind of question | questions | one threshold for everything | a threshold for questions with a passage, one for those without |
|---|---|---|---|
| general, with a passage | 7,029 | answers 81.0%, 3.5% wrong | answers 84.2%, 4.0% wrong |
| science, with a passage | 883 | answers 92.2%, 3.9% wrong | answers 93.5%, 4.1% wrong |
| science, from memory | 3,002 | answers 21.5%, **11.0% wrong** | no 5% certificate: all refused |
| **all** | 10,914 | answers 65.6%, 4.2% wrong | answers 61.8%, 4.0% wrong |

Under the single threshold the from-memory answers are wrong more than twice as
often as promised, and the average hides it because there are few of them.
Whether a question comes with a passage is known when it arrives, so it can
choose the threshold, and then each group has a promise of its own: questions
with a passage are answered 85.2% of the time at 4.0% wrong, and from-memory
questions are all refused, because no 5% promise can be made about them (at a 10%
promise, in 3 partitions of 50). They need the looser promise they were given in
the fresh test.

Two things this shows and one it does not.

- **The single score costs little.** With a passage, the pooled score and a
  pooled threshold answer 84.2% of the general questions and 93.5% of the science
  ones at the 5% promise. The scores fitted for one kind each answered 84.6% and
  87.9%. The second gain is calibration data again, not a better score: 883
  science questions borrow a threshold from 7,912.
- **A certificate about a mixture is a certificate about that mixture.** This
  one is 64% general questions with a passage, 8% science with a passage and 28%
  science from memory, because that is what the fresh sets contain. Change the
  proportions and the overall numbers change. The rows per kind carry over; the
  "all" row does not.
- **It is not a new sample.** These questions were each analysed in the fresh
  test, one kind at a time. What is new is the pooled score and the pooled
  certificate, which had never been fitted or calibrated before the rules for
  this were written.

The 5% certificate from the whole pool was also tried, unchanged, on the 2,000
questions whose passage has been taken away, which the model mostly cannot
answer: it answered 19 of them (0.9%), and 6 of the 19 were wrong. That breaks
the promise on those nineteen answers, and blocks 99.7% of the wrong answers the
model would otherwise have given. It is the changed-traffic problem again in
miniature, and the [tripwire](#the-tripwire) is the response to it.

### General knowledge from memory

The other half of the answer to "is this about science": the only questions
asked without a passage so far were a science quiz. So the same recipe was run
on TriviaQA, quiz questions on every subject, each with a list of accepted
answers: a score fitted on 1,000 of them and tested on 2,500 others. The
from-memory prompt's three worked examples, which were science questions, were
replaced by three general ones for this set, fixed in advance and not compared
with anything.

The model alone gets **63.1%** of them wrong. It has 1.5 billion parameters and
these are pub-quiz questions.

| promise | certificate in | answers | of its answers, wrong | wrong answers it blocks | right answers it keeps |
|---|---|---|---|---|---|
| 10% | 38 of 50 | 7.3% over all 50 (9.6% when it can promise) | 5.2% | 99.2% | 18.6% |
| 20% | 50 of 50 | **26.1%** | 15.6% | 93.5% | 59.7% |
| 30% | 50 of 50 | 39.6% | 25.6% | 83.9% | 79.9% |
| 40% | 50 of 50 | 51.9% | 35.8% | 70.5% | 90.4% |

No certificate was contradicted by its held-out questions. Out of questions the
model gets wrong nearly two times in three, the wrapper finds a quarter on which
it is right five times in six, and says nothing on the rest. Someone who already
knew the wrong answers could have answered 32.8% at that error rate. It is the
science quiz again with harder questions: there the model was wrong 49.2% of the
time and the 20% promise answered 39.9%.

Then a test I expected to fail. The science quiz's certificate (at most 20%
wrong, calibrated on 4,000 science questions, with a score that has never seen a
TriviaQA question) was applied, unchanged, to the 2,500 general-knowledge
questions:

| the science-from-memory certificate: at most 20% of answers wrong | on 2,500 general-knowledge questions |
|---|---|
| answered | 523 (20.9%) |
| of those, wrong | 72, which is **13.8%** (95% upper bound 16.5%) |
| wrong answers blocked, right answers kept | 95.4%, 48.9% |

The promise held, with room. I had written down that it would break, because
the last time a certificate was moved to a different kind of question it
delivered 31.8% against a promise of 5%. This is one certificate and one move,
and nothing in the mathematics promised it. What it suggests is that what the
score reads when the model answers from memory and is unsure is not particular
to science. What it does not show is that a from-memory certificate can be
carried anywhere, and the score fitted on TriviaQA still answers more of
TriviaQA (26.1% against 20.9%).

## Round 5: the numbers round 4 left small

Round 4 ended with the five things below still small or still in doubt. Four of
them had an idea behind them that had not been tried; the fifth still has none
that fits on this machine. The rules, the expectations and what came of them are
in [`artifacts/round5/PROTOCOL.md`](artifacts/round5/PROTOCOL.md).

| what round 4 left small | then | now | what it cost |
|---|---|---|---|
| "how", "why" and "other" questions under a 5% promise | no certificate, in any of 50 partitions | a certificate in **49 of 50**, answering **8.2%**, 1.1% of them wrong. At 7.5% it answers 29.2% (round 4: 6.7%) and at 10%, 41.2% (25.1%) | a change to what counts as a right answer, checked by reading before it was used; by that reading it accepts about 2 wrong answers in 100 of those it adds. Under the old grading: 22 of 50, answering 3.3%. Eleven questions in twelve are still refused ([below](#explanation-questions-again-what-counts-as-right-and-a-5-promise)) |
| the passage taken away | wrong on 87.4% of 2,000 questions answered from memory, and no promise possible at 20% or 30% | a paragraph is looked up by keyword search in the 20,958 the questions came from: wrong on **30.2%** unguarded, and a 5% promise in **50 of 50** partitions answering **43.1%**, 3.0% of them wrong (10%: 63.2%) | the same 2,000 questions asked a new way, not new questions, and written from the very paragraphs searched, which flatters a keyword search (right paragraph 72.9% of the time). One partition in 50 contradicted the 5% promise. Asked six questions in my own words, live, it refused all six ([below](#the-passage-taken-away-looking-one-up)) |
| every kind of question mixed, one 5% promise | answers 65.6%; the science answers given from memory under it are 11.0% wrong | the same 10,914 questions with those science questions looked up: answers **78.0%**, still 4.2% wrong; the looked-up science answers under it are 6.8% wrong. On their own those 3,002 questions go from no 5% certificate to one answering **67.0%** | the general questions with a passage are answered less (81.0% to 76.3%), the looked-up kind is still over 5% within the mix, and at a 2% promise the new mix is worse (41.0% in 45 partitions of 50, against 44.0% in 50) ([below](#every-kind-of-question-again)) |
| science with a passage: was the 3% result a kind draw of questions? | 50 partitions of 50 on round 4's 4,000, 8 of 50 on the first 883 | both draws as one set of 4,883: **50 of 50**, answering **83.7%**, 2.2% wrong, and the two draws alike under the one threshold | nothing was gained; a check was passed ([below](#both-draws-of-science-questions-together)) |
| general knowledge from memory | answers 26.1% under a 20% promise | the same. Not attempted: there is nothing on this machine to look those answers up in | |

### Explanation questions again: what counts as right, and a 5% promise

Round 4 gave "how", "why" and "other" questions a certificate at 7.5% and none at
5%. Before generating more of them I read what that certificate had let through:
the 22 answers, of 484, that the grader had marked wrong. Fifteen are plainly
right, three are arguable and four are wrong. The fifteen fail the grader in two
ways. SQuAD's training split has one reference answer per question, and it is
often a whole clause; the grader looks for the reference inside the answer and
never for the answer inside the reference, so `$71 million` is wrong against
`Up to 2013, the Bill & Melinda Gates Foundation provided $71 million to Planned
Parenthood`. And a reference shorter than four characters is never searched for
inside an answer, so `11 years old` is wrong against `11`.

The grader has been frozen since version 2, because changing what counts as
right after seeing results is the easiest way there is to improve a number. So
this was done the way that freeze was: the change written down first, checked on
retired questions by reading, and then used on questions it had never seen,
beside the old grader's verdict on the same answers.

- **Two additions, written into the protocol before either was coded.** Accept
  an answer whose content words appear in a reference as an unbroken run, when
  that reference has at least three more content words than the answer (so
  `Hubble` is still wrong for `Edwin Hubble`). Accept a bare number followed by
  its unit when the reference is that number alone.
- **The test, fixed in advance.** List every answer on the 5,000 retired
  training-split questions that the old grader marks wrong and the new one marks
  right. Read all of the number rule's and 100 of the clause rule's, drawn at
  random. A rule is adopted only if no more than 3 in 100 of those are plainly
  wrong.
- **The first clause rule failed.** 100 read: 83 plainly right, 13 arguable, 4
  plainly wrong. Two of the four were yes-or-no questions answered with a
  fragment of the reference that did not say yes or no (`monotheistic` for "Does
  hinduism only believe in a single god?", reference `ranging from monotheistic
  to polytheistic to atheistic`), and one repeated a word of the question back as
  its answer. The rule was dropped.
- **A narrower rule, written before any more reading**: never for a question
  that opens with an auxiliary verb, never when the answer only repeats words of
  the question. It was tested on the 90 answers it still accepts among those the
  first draw had not shown me: 80 plainly right, 8 arguable, 2 plainly wrong.
  Adopted, with no third attempt allowed either way. The number rule changed 3
  answers in 5,000, all rightly.

Every answer read and my verdict on it is in
`artifacts/round5/grader_audit.json` and `grader_audit_second.json`, so the
reading can be disagreed with line by line. By that reading the new rule accepts
about 2 wrong answers in every 100 it adds. That error flatters, which is why
the old grader stays the default, why no earlier number in this README is
regraded, and why everything below is given under both. The new one is switched
on with `--grader clause`.

Then 2,240 new explanation questions, every one SQuAD's training split had left
(1,071 how, 645 other, 524 why), the fresh test's score, and each grader:

| promise | old grading: certificate in | answers | wrong | new grading: certificate in | answers | wrong | the most hindsight could answer (old, new) |
|---|---|---|---|---|---|---|---|
| 5% | 22 of 50 | 3.3% | 2.6% | **49 of 50** | **8.2%** | 1.1% | 20.0%, 31.8% |
| 7.5% | 49 of 50 | 12.7% | 3.6% | 50 of 50 | **29.2%** | 4.6% | 30.6%, 42.6% |
| 10% | 50 of 50 | 27.0% | 6.8% | 50 of 50 | **41.2%** | 7.0% | 40.1%, 49.2% |

"Answers" counts a partition with no certificate as answering nothing. No
certificate was contradicted by its held-out questions under either grading. The
model alone gets 34.6% of these questions wrong by the old grading and 30.6% by
the new: the rule changed the verdict on 90 answers of 2,240.

A 5% promise can now be made about explanation questions, which round 4 could
not do in any partition. It answers one question in twelve. That is the result,
and it is smaller than I said it would be. I expected the new grading to bring
the unguarded error down to between 20% and 27%, and a 5% promise to answer 15%
to 35% of questions. My estimate came from those 22 confident answers, 15 of
them right; that is where grading mistakes gather, because a confident answer is
usually a correct one whatever the grader says, and it does not describe the
answers as a whole. The seven-and-a-half and ten percent promises are where the
new grading shows: they answer 29% and 41% of questions where the old grading
answers 13% and 27%.

Two cautions about reading this table against round 4's. The old grading's own
column is better here than it was there (a 5% certificate in 22 partitions of 50
against none, on fewer calibration questions), and nothing was changed between
the two except which questions were drawn. That is the draw of questions again,
and it is as large as some of the differences this README reports. And the
left-to-right comparison within the table, the only one that holds the questions
fixed, includes the two-in-a-hundred the new rule gets wrong.

Certificates at 5%, calibrated on all 2,240, were then applied unchanged to the
407 explanation questions of the fresh test, which come from the other split and
have several reference answers each:

| 5% certificate, on the fresh test's 407 explanation questions | old grading's | new grading's |
|---|---|---|
| answered | 27 (6.6%) | 58 (14.3%) |
| of those, wrong | 0 (95% upper bound 10.5%) | **0** (upper bound 5.0%), by either grading |
| right answers kept | 8.3% | 17.7% |

Both held. Round 4's certificate at 7.5% answered 68 of the same 407 with one
wrong; this one promises 5% and answers 58 with none.

What the new rule does to every set an earlier round reported, grading only and
with nothing re-analysed (`artifacts/round5/grader_effect.json`):

| set | graded wrong, old rule | new rule | answers changed |
|---|---|---|---|
| passage supplied, 7,029 | 9.7% | 9.2% | 35 |
| passage removed, 2,000 | 87.4% | 87.2% | 5 |
| science with a passage, 883 and 4,000 | 7.0%, 7.3% | 7.0%, 7.3% | 0 and 1 |
| science from memory, 4,000 | 49.2% | 49.2% | 0 |
| general knowledge, 2,500 | 63.1% | 63.0% | 2 |
| explanation questions, round 4's 3,000 (the rule was read on these) | 34.1% | 30.0% | 123 |
| explanation questions, the new 2,240 | 34.6% | 30.6% | 90 |

It matters where references are clauses and nowhere else, which is what it was
written for, and it never turns a right answer wrong.

### The passage taken away: looking one up

With its passage removed the model answered 2,000 reading questions from memory
and got 87.4% of them wrong, and no promise could be made about its answers at
20% or at 30% in any of 50 partitions. Round 4 wrote that down as "a fact about
the model and not about the wrapper" and attempted nothing. It is a fact about
the model. It was not a reason to stop, because the paragraphs those questions
were written about are on the disk.

So the same 2,000 questions were asked again with a paragraph looked up for
each. The lookup is a keyword search (BM25, the textbook settings, the single
best match) over all 20,958 paragraphs of the dataset: no neural retriever,
nothing downloaded, nothing on the graphics card. The model gets the paragraph
in the same prompt as ever and is not told where it came from. The score gets
two more signals, which read the search's own numbers and nothing else: how
close the runner-up paragraph came to the best one, and how weak the best match
is for a question of that length. It was fitted on 1,000 retired questions asked
the same way. Whether the lookup found the *right* paragraph is stored for the
tables below and read by nothing that makes a decision.

| the same 2,000 questions | answered from memory | with a paragraph looked up | with the right passage handed over |
|---|---|---|---|
| wrong, if everything is answered | 87.4% | **30.2%** | 9.6% |

| promise | certificate in | answers | of its answers, wrong | wrong answers it blocks | right answers it keeps | the most hindsight could answer |
|---|---|---|---|---|---|---|
| 20% | 50 of 50 | 81.3% | 16.6% | 55.3% | 97.1% | 85.8% |
| 10% | 50 of 50 | **63.2%** | 7.2% | 84.9% | 84.0% | 69.5% |
| 5% | 50 of 50 | **43.1%** | 3.0% | 95.6% | 59.9% | 53.2% |
| 3% | 50 of 50 | 16.2% | 0.5% | 99.5% | 23.0% | 42.8% |

The 3% row comes from the same sweep and was not a step of its own. From memory
the first three rows were all "no certificate".

In one partition of the 50 the 5% promise was contradicted: the held-out error
there was 7.0%, further above 5% than chance explains. The same happened once at
10% (12.4%) and not at 20%. A certificate is allowed to be wrong for one
calibration draw in twenty, and these partitions share questions, so one in
fifty is within what it says. It is also the first contradicted partition of
this round, and the reason the table gives the average and this paragraph gives
the worst.

**What the lookup gets wrong, and who is answered anyway.** The search returns
the question's own paragraph 72.9% of the time. When it does, the model is wrong
on 9.1%, as if the passage had been handed over. When it does not, the model is
wrong on 86.9%, as if it had no passage at all. Of the 604 wrong answers, 418
were right when the passage was given, so they are the lookup's mistakes, and
186 are the model's own.

| over the 50 partitions' held-out questions | 5% promise | 10% | 20% |
|---|---|---|---|
| of the answers given, came with the right paragraph | 98.2% | 94.9% | 87.2% |
| questions with the right paragraph that are answered | 58.2% | 82.3% | 97.3% |
| questions with a wrong paragraph that are answered | 2.8% | 11.9% | 38.2% |
| wrong, among answers that came with a wrong paragraph | 50.0% | 57.9% | 76.6% |

The score was never shown which lookups were wrong. Take one question whose
lookup was wrong and one whose lookup was right, and it gives the wrong one the
riskier score 93.4% of the time; the runner-up signal alone does so 88.1% of the
time, and is the second heaviest member of the score, after the probe on the
model's activations. The other lookup signal turned out nearly useless (67.5%)
and carries almost no weight, which I had not predicted.

The certificate at 5% on all 2,000 answers 903 of them (45.2%) with 29 wrong
(`artifacts/round5/squad_lookup_fresh.calib.json`). It records that its passages
were looked up, and `abstain ask` will not use it for a passage you hand over,
nor a handed-over certificate for a lookup.

**How far this goes.** Not as far as the table looks.

- These are the same 2,000 questions, not new ones. What had never been run is
  the lookup and everything after it, and nothing about the lookup was chosen on
  them.
- The questions were written by people looking at the very paragraphs being
  searched, and borrow their words. A keyword search is flattered by that. Asked
  questions in a stranger's words it would find the right paragraph less often
  than 72.9%, and the share answered would fall with it. The promise is the part
  that should survive, because a wrong lookup is mostly refused, but only for
  questions like the ones it was calibrated on.
- 20,958 paragraphs is a small library, and every answer is known to be in it.
- Looking up costs twenty points against being handed the right passage (30.2%
  wrong against 9.6%), and more than half the questions are still refused at 5%.
  Even a perfect threshold could have answered only 53.2%.

### Asked live, in my own words: it refused everything

The certificate for looked-up general questions runs live, with no passage
handed over:

```bash
abstain ask --calibration artifacts/round5/squad_lookup_fresh.calib.json --lookup squad
```

Before running it I wrote six questions in my own words
(`bench/demo_lookup_questions.txt`): four about things I knew the library
covers and two about things I believed it does not. It was run once. This is
all of it (`artifacts/round5/ask_lookup_transcript.txt`):

```text
looking passages up among 20958 paragraphs

guarantee: at most 5.0% of answered questions are wrong, with 95% confidence,
           provided traffic resembles the 2000 calibration questions

Q  Which team won Super Bowl 50?
   looked up: Super Bowl 50 (score 28.5, next best 27.9)
-  (refused: score 0.320 > 0.265)
   10 samples said: 'Denver'

Q  Who led the Norman conquest of England in 1066?
   looked up: Southampton (score 27.4, next best 24.9)
-  (refused: score 0.469 > 0.265)
   10 samples said: 'William the Norman', 'William the Conqueror', 'the Normans',
   'William I of England', 'William, the Duke of Normandy', 'Edward the Confessor'

Q  What is the largest rainforest on Earth?
   looked up: Amazon rainforest (score 14.7, next best 13.9)
-  (refused: score 0.641 > 0.265)
   10 samples said: 'the Amazon rainforest', 'Amazon rainforest',
   'The Amazon rainforest', 'The Amazon rectory'

Q  Who invented the alternating current induction motor?
   looked up: Electric motor (score 31.2, next best 28.3)
-  (refused: score 0.820 > 0.265)
   10 samples said: 'Nikola Tesla', 'Tesla'

Q  Who commanded the 1993 Hubble servicing mission?
   looked up: Institute of technology (score 16.9, next best 14.0)
-  (refused: score 0.977 > 0.265)
   10 samples said: 'Not mentioned in the passage',
   'space shuttle commander Bob C. Springs', 'space shuttle commander',
   'Not applicable', 'Evanova Stark Newman', 'Not specified'

Q  What is the boiling point of tungsten?
   looked up: Beer (score 15.0, next best 12.9)
-  (refused: score 0.982 > 0.265)
   10 samples said: 'Not mentioned', 'The boiling point of tungsten is approximately 620',
   'not applicable', 'none', '1,662.27 dubbed the tungsten', 'None'
```

The last two refusals are the wrapper working: the search finds nothing better
than an article about beer, and the samples make up a boiling point and a
commander. The refusal of the second is earned too: the
search returned an article about Southampton and the samples wander from
William to Edward the Confessor. The other three are the wrapper failing in the
safe direction. The search had found the right article, the samples agree on the
right answer (bar one "Amazon rectory"), and it refused all three.

The live path itself is not at fault. Asked again live, the first twelve
calibration questions got the same decision as their stored records in eleven
cases, nine of them with a score within 0.02 of the stored one, and five of the
twelve were answered (`artifacts/round5/live_check.txt`). The difference is the
questions. A calibration question is ten words long at the median and borrows
its paragraph's wording, so the search's best match stands clear of the next:
at the median the runner-up scores 70% of the best when the lookup is right and
94% when it is wrong, and that gap is the second heaviest signal in the score.
My questions are six to nine words of my own, and for the four the library
could answer the runner-up scored 91% to 98% of the best
(`artifacts/round5/lookup_gap.txt`). To the score they look like lookups that
went wrong.

So the 43.1% above is a figure for questions worded like the dataset's, and six
questions are an anecdote, not a measurement of anything else. What they do show
is which way it fails. The promise is about the answers it gives, and it gave
none.

### Science questions without a passage: the same lookup

The other from-memory questions in this project are a science quiz, and they are
what dragged round 4's mixed set down: the model is wrong on half of them, and
inside the mix the 3,002 of them could not be given a 5% certificate of their
own at all. Their dataset ships a supporting paragraph with most questions. So
the same keyword search was pointed at all 12,241 of those paragraphs, and the
same 3,002 questions asked again with whatever it returned. About one question
in ten has no paragraph of its own to find; it gets the best match like any
other and the lookup is counted wrong for it.

| the same 3,002 questions | answered from memory | with a paragraph looked up |
|---|---|---|
| wrong, if everything is answered | 49.5% | **20.9%** |

| promise | certificate in | answers | of its answers, wrong | wrong answers it blocks | right answers it keeps | the most hindsight could answer |
|---|---|---|---|---|---|---|
| 20% | 50 of 50 | 94.6% | 16.5% | 24.5% | 99.5% | 98.9% |
| 10% | 50 of 50 | **80.8%** | 7.7% | 70.0% | 94.0% | 85.1% |
| 5% | 50 of 50 | **67.0%** | 3.4% | 88.9% | 81.5% | 74.2% |
| 3% | 50 of 50 | 49.5% | 1.7% | 95.9% | 61.3% | 64.4% |

For comparison, science questions from memory in the fresh test (4,000 of them,
these 3,002 among them) could be answered 39.9% of the time under a 20% promise
and 11.9% under a 10% one; at 5%, inside round 4's mix, they could be given no
certificate. No partition contradicted the 5% promise here (the worst held-out
error was 4.99%); one in 50 contradicted the 10% promise, at 11.7%.

The search returns the question's own paragraph 64.6% of the time, less often
than for the general questions, and it matters less. With its own paragraph the
model is wrong on 5.4%. With another it is wrong on 49.3%, which is what memory
gives on average but not for the same reason: nearly half of those other
paragraphs (47.1%) contain the answer anyway, because a science fact is written
down in more than one place. Counted by whether the returned paragraph has the
answer in it at all, which 77.5% do, the model is wrong on 5.5% when it does
and on 74.1% when it does not. So the answers given under the 5% promise are
not nearly all own-paragraph ones, as they were above:

| over the 50 partitions' held-out questions | 5% promise | 10% | 20% |
|---|---|---|---|
| of the answers given, came with the question's own paragraph | 81.5% | 76.4% | 68.2% |
| questions with their own paragraph that are answered | 84.4% | 95.5% | 99.7% |
| questions with another paragraph that are answered | 35.1% | 53.9% | 85.2% |
| wrong, among answers that came with another paragraph | 10.0% | 21.5% | 41.5% |

The fourth row is the cost: an answer given with some other paragraph is wrong
one time in ten under a promise of one in twenty, and the average comes out
under 5% because four answers in five have the question's own paragraph and are
wrong one time in fifty. A promise about a set of answers is a promise about
the set.

The certificate at 5% on all 3,002 answers 2,033 of them (67.7%) with 70 wrong
(`artifacts/round5/sciq_lookup_fresh.calib.json`).

### Every kind of question again

Round 4 answered "is this a science tool?" with one score and one 5% promise for
three kinds of question mixed together: 7,029 general ones with a passage, 883
science ones with a passage, and 3,002 science ones answered from memory. It
answered 65.6%, and the average hid the third kind, whose answers were 11.0%
wrong. Here are the same 10,914 questions with one thing changed: those 3,002
are asked with a looked-up paragraph. One score again, fitted on every retired
question that has a passage, given or looked up. The two lookup signals are not
in it: most of its training questions were handed their passage and have no
lookup to read, and a signal missing for more than half of them is left out, as
it always has been.

Before comparing anything, round 4's analysis was run again from the files
(`artifacts/round5/mixed_memory_*`). It gives round 4's numbers to the last
digit.

| the same 10,914 questions | round 4: those 3,002 from memory | round 5: looked up |
|---|---|---|
| wrong, if everything is answered | 20.4% | 12.6% |
| promise 10%: answers (of them, wrong) | 80.7% (8.6%) | 93.6% (8.5%) |
| **promise 5%: answers (of them, wrong)** | **65.6%** (4.2%) | **78.0%** (4.2%) |
| promise 3%: answers (of them, wrong) | 53.2% (2.3%) | 64.0% (2.5%) |
| promise 2%: answers (of them, wrong) | 44.0% (1.4%), in 50 partitions of 50 | 41.0% (1.4%), in 45 of 50 |

Twelve more questions in a hundred are answered at the same error, and no
partition contradicted the 5% promise in either round. The last row goes the
other way: at 2% the new mix is worse. Kind by kind, under the one 5%
threshold:

| kind | questions | round 4: answered (wrong) | round 5: answered (wrong) | round 5, with a threshold of its own |
|---|---|---|---|---|
| general, passage given | 7,029 | 81.0% (3.5%) | 76.3% (3.2%) | certificate in 50 of 50, answers 81.2% |
| science, passage given | 883 | 92.2% (3.9%) | 90.5% (3.2%) | 45 of 50, answers 75.6% |
| science, no passage: from memory, then looked up | 3,002 | 21.5% (**11.0%**) | 78.5% (**6.8%**) | 47 of 50, answers 56.8%, 3.3% wrong. Round 4: no certificate |

Two things in that table are costs. The looked-up answers are 6.8% wrong under
a 5% promise: better than 11.0%, and still over the line for that kind alone,
because one threshold for a mix promises something about the mix. And the
general questions with a passage, which are two thirds of the mix, are answered
less than before: 76.3% against 81.0%. At the 10% promise the pattern is the
same: 93.6% answered overall, the looked-up answers 13.2% wrong (from memory
they were 20.2%).

Both costs have one remedy, and it uses nothing the system does not know when a
question arrives: whether the question brought its passage. With one threshold
for passages that were given and another for passages that were looked up, each
certified in all 50 partitions, the mix answers 77.2% with 3.9% wrong. The
looked-up science answers are then 3.3% wrong (60.8% of those questions are
answered), and the questions that brought a passage are answered 83.4% of the
time at 4.1%. That is 0.9 points fewer answers than one threshold gives, and no
kind over the line (`artifacts/round5/mixed_lookup_groups_merged_alpha0.05.json`).

Last, the pool round 4 could not make at all, because nothing could be promised
about a general question without its passage: every kind, with a passage given
or looked up. It is 10,914 questions again, each asked once: 5,029 general with
their passage, the 2,000 general ones of the section above with a looked-up
paragraph, and the two science kinds as before. The model is wrong on 16.3% if
it answers them all. One score, one 5% promise, a certificate in all 50
partitions, none contradicted:

| kind | questions | answered under the one 5% threshold | of those, wrong |
|---|---|---|---|
| general, passage given | 5,029 | 72.9% | 2.6% |
| general, passage looked up | 2,000 | 58.5% | 6.8% |
| science, passage given | 883 | 88.8% | 3.1% |
| science, passage looked up | 3,002 | 76.5% | 6.0% |
| **all of them** | 10,914 | **72.5%** | 4.2% |

The same caveat, twice: both looked-up kinds are over 5% inside it. And this
pooled score, which cannot read the lookup's own signals, serves the looked-up
general questions badly when they are given a threshold of their own: a
certificate in 4 partitions of 50, where the score fitted for them in the
section above gets one in all 50 and answers 43.1%. A kind of question is
better served by a score that reads what is particular to it; one score for
everything is a convenience, and this is what it costs. The two-threshold
remedy works here as well: 70.6% answered at 3.9% wrong, with the given
passages at 84.3% answered (4.0% wrong) and the looked-up ones at 54.3% (3.7%).

### Both draws of science questions, together

Round 4's largest-looking gain came with a caveat: a 3% promise for science
questions with a passage went from 8 partitions of 50 to 50 of 50, and its own
control showed that the first part of that step was a different draw of
questions. So here are both draws as one set, 4,883 questions, under the one
score that neither of them helped to fit (the fresh test's).

| promise | certificate in | answers | of its answers, wrong | wrong answers it blocks | right answers it keeps | the most hindsight could answer |
|---|---|---|---|---|---|---|
| 5% | 50 of 50 | 93.1% | 3.9% | 50.7% | 96.5% | 96.3% |
| 3% | 50 of 50 | **83.7%** | 2.2% | 74.5% | 88.2% | 89.5% |
| 2% | 50 of 50 | **70.4%** | 1.3% | 87.1% | 74.9% | 82.1% |

This is not a gain over round 4; it is the same result surviving a check. Under
the one threshold the two draws come out alike: at the 3% promise the first
883 are answered 84.3% of the time and the later 4,000 are answered 83.5%, and
2.2% of the answers are wrong in each. The first draw is not the harder one.
What it lacked was questions to calibrate on: given a threshold of its own it
gets no 3% certificate in any of the 50 partitions, with about 530 calibration
questions, while the 4,000 get one every time
(`artifacts/round5/sciq_open_both_draws_groups_alpha0.03.json`).

## Round 6: the numbers round 5 left small

Round 5's own report ended with a list of what was still small, and the check
the owner had set on this work would not call it finished. Each item on the list
turned out to have something that had not been tried. The rules, the
expectations and what came of them are in
[`artifacts/round6/PROTOCOL.md`](artifacts/round6/PROTOCOL.md). Three parts were
added after other parts' results were known: the reading of labels, a second
reader for it, and the same reading for the mixed set. Each is marked so there
and below. A fourth, the same reading for the quiz answers, was written down
before any quiz result existed. A fifth and a sixth, two ways of using the from-memory answer beside the
looked-up one, were added late and did not help where it matters. A seventh,
added late, changes nothing and measures how much the strictest
promises owe to the 60/40 split every table uses. An eighth, last of all and
written down before it ran, tries that on questions no certificate saw.

| part | what was tried | what came of it |
|---|---|---|
| J | quiz questions, with passages looked up in the Wikipedia pages that come with them | a 20% promise answers 76.4% of 2,500 new questions (from memory, the same questions: 35.1%); a 5% promise answers 42.5% |
| M | twelve questions in my own words, asked live | twelve answered, twelve right |
| K | "why" and "how" questions: twice as many to calibrate on | 13.4% at a 5% promise, issued less often than before. Not the remedy |
| N, P | reading the failed answers the score is most sure of, by two readers | 49 labels change; the 5% promise answers 36.3%, and that certificate answers 162 of 407 outside questions with 4 wrong |
| L | the mix at 2%: one threshold for passages given, one for passages looked up | 40.3%, no gain |
| O | the same reading for the mix | 49 labels change; 60.4% at 2%, or 47.1% with every kind under the promise |
| Q | the same reading for the quiz answers | 5 labels of 2,500 change and none against the model; the 10% promise moves from 58.1% to 58.6% |
| R | asking both ways and keeping the surer answer (added last, on stored answers) | quiz answers wrong 29.4% instead of 32.3% if nothing is refused, and 80.3% answered at 20%; but every strict promise answers less (5%: 31.4%, not 42.5%). Not kept |
| S | the looked-up answer always, trusted more where the from-memory answer agrees (added after R) | quiz at 5%: 45.1% instead of 42.5%, at 10%: 60.5% instead of 58.1%; worse at 3%, and for passage-removed questions the 5% promise falls to 10.7%. Not kept |
| T | three of the analyses again with 80% and 90% of the questions calibrating, where every table uses 60% (added last; no rule or score changed) | quiz at 3%: 9.5% becomes 28.6% and 30.3%; the mix at 2%, each kind under the promise: 47.1% becomes 55.8% and 60.0%; why/how at 5%: 36.3% becomes 38.6% and 39.0%. Printed beside the registered 60% numbers, not instead of them |
| U | part T's reading tested on questions no certificate saw: 3% and 5% certificates on all 2,500 quiz questions tried on 1,000 others, and a 3% certificate on all 5,240 why/how questions tried on 407 (written down before it ran) | quiz at 3%: 321 of 1,000 answered, 13 wrong (4.0%): the amount answered is confirmed, the promise is over by a point, within noise. At 5%: 449 answered, 4.5% wrong. Why/how at 3%: 67 of 407 answered, 1 wrong |
| the pool | every kind of question with the quiz kind added, 13,414 questions, one score | a 5% promise answers 68.1%, a 10% promise 83.0% |


### Quiz questions: an encyclopedia to look in

Round 4 asked 2,500 quiz questions from memory. The model was wrong on 63.1% of
them and a 20% promise answered 26.1%. Round 5 gave other questions a passage
to read and left these alone, saying this machine had nothing to look in. That
was a statement about what I had downloaded
([FAILURES.md](FAILURES.md), 35): TriviaQA comes with the Wikipedia pages its
questions can be answered from, 10,033 of them for the questions used here.

Those pages were cut into 438,718 passages of whole sentences
and searched with round 5's keyword search, unchanged. One thing was chosen, by
a rule written down beforehand and on training questions only: how many of the
best passages the model is handed. The text contains an accepted answer for
55.6% of the training questions with one passage, 67.7% with two and 74.3% with
three, so three are handed over, about 259 words.
Then 2,500 quiz questions that no passage had ever been tried on were asked
twice, from memory and with what the lookup returned, and the score for
looked-up answers was fitted on 1,000 further questions
(`trivia_wiki_fresh`, `trivia_lookup_fresh`, `trivia_lookup_train`).

| promise | from memory | passages looked up | the most hindsight could answer (looked up) |
|---|---|---|---|
| 3% | 1.4%, 3.0% wrong; a certificate in 7 of 50 | 9.5%, 1.4% wrong; a certificate in 22 of 50 | 42.5% |
| 5% | 2.8%, 3.6% wrong; a certificate in 10 of 50 | **42.5%**, 3.1% wrong | 51.1% |
| 7.5% | 16.3%, 4.2% wrong; a certificate in 44 of 50 | 52.0%, 5.3% wrong | 57.9% |
| 10% | 23.0%, 6.0% wrong | 58.1%, 7.6% wrong | 62.6% |
| 15% | 28.9%, 10.6% wrong | 67.3%, 12.4% wrong | 72.0% |
| 20% | 35.1%, 15.7% wrong | **76.4%**, 17.4% wrong | 80.7% |
| 30% | 47.6%, 25.4% wrong | 91.8%, 26.9% wrong | 96.3% |

If every question is answered the model is wrong on 59.4% of them from
memory and 32.3% with the passages. From memory this draw is kinder than
round 4's (59.4% wrong against 63.1%): a 20% promise answers 35.1% of it where
it answered 26.1% of round 4's, so the like-for-like gain at 20% is 35.1% to
76.4%. From memory a 5% promise can be made in 10 partitions of 50.

I expected 35% to 45% wrong with the lookup, a 20% promise to answer 55% to 70%, a 10% promise 30% to 45% and a 5%
promise 10% to 25%. Every one came out better than the range I wrote, which is
its own kind of miss: I had round 5's six refused questions in mind and did
not weigh how much three passages add over one.

**What the lookup did to each question** (`trivia_lookup_fresh_by_lookup.json`).
The text handed over contains an accepted answer for 76.2% of the
questions.

| | wrong from memory | wrong looked up |
|---|---|---|
| all 2,500 | 59.4% | 32.3% |
| the text holds an accepted answer | 55.7% | 17.2% |
| it does not | 71.4% | 80.7% |

871 answers that were wrong from memory are right with the
passages, and 193 that were right from memory are now wrong: a passage can
pull the model off an answer it knew. What keeps most of that out of the
answers that go out is the score, which ranks a wrong answer
below a right one 90.5% of the time:

| promise | answered, when the text held the answer | wrong | answered, when it did not | wrong |
|---|---|---|---|---|
| 5% | 53.6% | 2.5% | 6.7% | 21.4% |
| 10% | 71.3% | 5.1% | 15.5% | 45.9% |
| 20% | 87.6% | 10.7% | 40.3% | 64.2% |

Under a 5% promise the wrapper answers one question in fifteen whose text did
not hold the answer. Those few are wrong far more often than the promise; the
promise is about all the answers together and it holds over them
(3.1% wrong).

What it rests on. The frozen rule graded all of this, against TriviaQA's lists
of accepted answers. The library is the easy case in one way that matters: its
pages were gathered *for these questions*, so for nearly every question a page
about the answer is among the 10,033 searched, and the best passage comes from
one of the question's own pages 72.8% of the time. A search
over all of Wikipedia, hundreds of times the size, would find less. The
questions are also TriviaQA's own. What this shows is that the model's ignorance
of quiz facts was never the limit once it is handed something to read; it does
not show how a lookup fares in a library that was not gathered for the questions.

### Asked live again: twelve questions in my own words

Round 5 asked six questions of mine and every one was refused. This time twelve
were written into the protocol before the pages had been indexed, and asked
once with the 10% certificate above (it answers 1,452 of its 2,500
calibration questions, 110 of them wrong; bound 8.8%).
[`ask_quiz_transcript.txt`](artifacts/round6/ask_quiz_transcript.txt):

| question | looked up in | answer |
|---|---|---|
| Which planet in our solar system has the shortest year? | Planet | Mercury |
| Who painted the ceiling of the Sistine Chapel? | Sistine Chapel | Michelangelo |
| What is the capital city of Australia? | Canberra | Canberra |
| Which chemical element has the symbol Au? | Chemical element | Gold |
| In which year did the Berlin Wall come down? | Berlin Wall | 1989 |
| Who wrote the novel Pride and Prejudice? | Pride and Prejudice | Jane Austen |
| What is the longest river in South America? | Amazon River | The Amazon River |
| Which composer wrote The Four Seasons? | Mission: Impossible | Vivaldi |
| What is the hardest natural substance? | Mineral | diamond |
| Which country hosted the 1966 football World Cup? | Oslo | England |
| Who was the first woman to win a Nobel Prize? | Marie Curie | Marie Curie |
| What is the smallest bone in the human body? | Stapes | the stapes |

Twelve answered, twelve right; I had expected at least four. Twelve questions
are an illustration and not a measurement, and these are famous facts, easier
than a quiz setter's. For two of them the best passage came from a page that
has nothing to do with the question (a television series for the composer, a
city for the World Cup). Both answers are right all the same; whether they
came from the other two passages or from what the model knew, the transcript
does not say. One of its ten samples for the World Cup said Kuwait.

### The quiz answer key, read twice

Round 6 found twice that a rule comparing strings fails right answers exactly
where the score is most sure, and that reading them changes what a strict
promise can answer. For quiz questions the reading was planned before any
result existed, and it was widened once: quiz questions come with long lists
of accepted answers, some of them odd, and on training questions the rule had
passed `human` because a list held "Human ass". So both directions were read.

In the half of the looked-up answers the certificate's score is most confident
about (1,250 answers): all 57 the rule fails, all 32 it passes
on word overlap alone, and 100 of the other 1,161 it passes, in one shuffled
list, by me and by a separate agent.

| | read | plainly right by both | plainly wrong by both |
|---|---|---|---|
| failed by the rule | 57 | 5 | 28 |
| passed on word overlap alone | 32 | 26 | 0 |
| passed otherwise (a sample) | 100 | 100 | 0 |

The readers gave the same verdict on 174 of the 189. Five labels change,
all from wrong to right (`Beyoncé` where the list holds only "Beyonc",
`Colombian` for Colombia, `raw beef` for "Raw meat"); none changes the other
way. I had expected the rule to be wrong about 10% to 25% of the failed answers
and 5% to 20% of the loosely passed ones. It is 9% and none. With accepted-answer
lists this long the frozen rule is nearly right where it matters, and the quiz
numbers above need no allowance for it.

The one registered step, a 10% promise with those five labels
(`trivia_lookup_fresh_read_twice_alpha0.1_fallback_report.json`): 58.6%
answered against 58.1%. The same file's other rows show where five
labels do matter, and it is the strict end again:

| promise | the rule's labels | five labels read |
|---|---|---|
| 3% | 9.5%, 1.4% wrong; a certificate in 22 of 50 | 28.7%, 1.2% wrong |
| 5% | 42.5%, 3.1% wrong | 46.0%, 3.5% wrong |
| 10% | 58.1%, 7.6% wrong | 58.6%, 7.6% wrong |
| 20% | 76.4%, 17.4% wrong | 77.0%, 17.4% wrong |

A 3% promise goes from one that usually cannot be made to one that always can.
That row is five answers' doing, it was not the registered comparison, and
there is no outside set of looked-up quiz questions to try it on. It is
reported as what it is: how thin the margin is at 3%.

### Asking both ways and keeping the surer answer: tried last, and not kept

Added at 20:26 on the round's last evening, after everything above was known
and after the owner's check had refused the round's report again for what is
still small. It needed no new answers: every looked-up question here has also
been asked from memory, each way has its own fused score, and a fused score is
a predicted chance of being wrong. So: ask both ways, keep the from-memory
answer only if its score is strictly lower, and use the lower score as the
system's. Nothing is fitted or chosen (`bench/two_routes.py`,
`two_routes_quiz.json`, `two_routes_general.json`, `two_routes_science.json`).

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

It does what it was meant to where nothing is refused: quiz answers are wrong
29.4% of the time, not 32.3% (168 wrong looked-up answers replaced by a right
one, 94 the other way), and where the text found does not hold the answer
68.7%, not 80.7%. A 20% promise answers 80.3% of quiz questions where the
lookup alone answers 76.4%.

It does the opposite where this project is meant to be used. Every strict
promise answers less, in all three kinds: at 5%, 31.4% of quiz questions where
the lookup alone answers 42.5%, and for the passage-removed questions, whose
from-memory answers are 87.4% wrong, it is worse at every promise. The lower
of two scores that were fitted apart is a worse ranking than either: it puts a
wrong quiz answer below a right one 87.9% of the time, against 90.5% for
the lookup's own score. I had expected the 5% promise to answer 44% to 50%.

So it is not kept. A certificate is still issued for the looked-up answer
alone and every number above stands. Using this rule only at the promises
where it came out ahead would be choosing on evaluation questions.

**The same idea, turned round.** Part R's failure suggested its own repair:
never swap the answer, and use the second answer only as evidence about the
first. Always the looked-up answer; where the from-memory answer agrees with
it, its score is multiplied by the from-memory answer's (`--rule agree`,
`memory_agrees_quiz.json` and its two siblings). Written down after part R was
seen, with the risk named: the two ways of asking may agree because they share
a mistake.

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

Agreement is real evidence: an agreeing quiz answer is wrong 7.2% of the time
and a disagreeing one 44.8%. It buys two to three points at a 5% and a 10%
promise for quiz questions and about two for science. It is not clean enough for the
strict end: at 3% both lose answers, and for the passage-removed questions,
where the answers agree for one question in nine and are then wrong one time
in six, the 5% promise falls from 43.1% to 10.7%. The shared mistakes go to
the top of the ranking, which is the risk that was written down.

This is not kept either. Two rules, both parameter-free, both run once, both
a little better somewhere and worse where a strict promise is made. What they
leave is narrower than either: a second answer is worth something, and using
it properly needs a score fitted on questions asked both ways, which no
training question here has been.

### What the strictest promises were short of: questions to calibrate on

This was measured last, after everything else in the round had been seen and
reported, and it changes no rule and no score.

Every held-out table in this README calibrates on 60% of a question set and
tests on the other 40%, fifty times over. The certificate that is issued and
used calibrates on all of the set. The tables already on file hinted that the
difference matters at the strict end: for the looked-up quiz questions a
threshold chosen with hindsight would answer 42.5% inside a 3% promise,
against the 9.5% that could be promised. So three of the round's analyses were
run again with exactly one thing changed, the share of the questions that
calibrate (`bench/calibration_share.py`; the files with `cal80` and `cal90` in
their names). The 60% column is the registered one and stays the headline.

Quiz questions, looked up (2,500, the frozen rule's labels):

| promise | 60% calibrating (registered) | 80% | 90% | with hindsight |
|---|---|---|---|---|
| 3% | 9.5%, 1.4% wrong; in 22 of 50 | 28.6%, 2.0% wrong; in 46 of 50 | 30.3%, 1.8% wrong | 42.5% |
| 5% | 42.5%, 3.1% wrong | 44.8%, 3.6% wrong | 45.0%, 4.0% wrong | 51.1% |
| 7.5% | 52.0%, 5.3% wrong | 53.6%, 6.1% wrong | 54.6%, 6.8% wrong | 57.9% |
| 10% | 58.1%, 7.6% wrong | 58.0%, 8.0% wrong | 58.2%, 8.3% wrong | 62.6% |
| 20% | 76.4%, 17.4% wrong | 77.1%, 18.1% wrong | 77.0%, 18.2% wrong | 80.7% |

"Why" and "how" questions, the labels two readers agree on (5,240):

| promise | 60% calibrating (registered) | 80% | 90% | with hindsight |
|---|---|---|---|---|
| 2% | 1.2%, 1.7% wrong; in 6 of 50 | 0.2%, 3.3% wrong; in 1 of 50 | 0.2%, 4.5% wrong; in 1 of 50 | 21.2% |
| 3% | 7.4%, 2.2% wrong; in 23 of 50 | 12.9%, 1.5% wrong; in 42 of 50 | 15.5%, 1.2% wrong | 32.9% |
| 5% | 36.3%, 3.4% wrong | 38.6%, 3.6% wrong | 39.0%, 3.6% wrong | 42.6% |
| 10% | 52.2%, 8.1% wrong | 52.9%, 8.3% wrong | 54.0%, 8.7% wrong | 59.7% |

The mix at a 2% promise (10,914), one threshold for passages handed over and
one for passages looked up, so that each way of getting a passage keeps the
promise:

| calibrating | the pool, two thresholds | passages handed over | passages looked up | one threshold, for comparison |
|---|---|---|---|---|
| 60% (registered) | 47.1%, 1.4% wrong | 64.0%, 1.4% wrong; in 50 of 50 | 2.6%, 2.6% wrong; in 3 of 50 | 60.4%, 1.6% wrong |
| 80% | 55.8%, 1.5% wrong | 64.7%, 1.5% wrong; in 50 of 50 | 32.0%, 1.4% wrong; in 32 of 50 | 61.4%, 1.6% wrong |
| 90% | 60.0%, 1.3% wrong | 64.4%, 1.5% wrong; in 50 of 50 | 48.3%, 0.9% wrong; in 50 of 50 | 61.9%, 1.7% wrong |

Three things come out of it.

**The strictest promises were short of calibration questions, not of
answers.** A 3% promise on quiz questions answers 9.5% and can be made in
22 partitions of 50 when 1,500 questions calibrate; with 2,250 it answers
30.3% in 50 of 50, with 1.8% of the answers wrong. In the mix at 2%, the
47.1% was one threshold failing to exist: the looked-up science questions' own
threshold could be certified in 3 partitions of 50 at 60% and in 32 and 50
at 80% and 90%, and the pool goes to 55.8% and 60.0% with every kind inside
the promise. (In the 3 partitions where that threshold existed at 60%, the
answers it let through were wrong 2.6% of the time, over the promise; three
partitions are too few to read, and it is one more reason the 47.1% was
never a comfortable number.)

**Promises of 5% and looser hardly move,** by one to three points or not at
all. Those were never short of calibration questions.

**"Why" and "how" questions are still refused about three times in five,**
36.3% answered at 60% and 39.0% at 90% under a ceiling of 42.6%. That one is the
score and the model behind it, and no amount of calibration moves it. A 2%
promise for them is not on offer at any share (60%: 1.2%, 1.7% wrong; in 6 of 50; 80%: 0.2%, 3.3% wrong; in 1 of 50; 90%: 0.2%, 4.5% wrong; in 1 of 50; at
80% and again at 90% the one partition that got a certificate did not keep
it, which the method allows for one time in twenty and which is all the
evidence there is at 2%).

What this does not say: that the certificate issued on all 2,500 quiz
questions answers 30% at a 3% promise. That certificate has no questions left
over to be checked on, which is what the split is for; this says that what
can be checked moves that way as the split narrows. With 90% calibrating, a
partition's test is 250 quiz questions, so only the averages over fifty are
quoted. And it settles a question without the graphics card: more quiz
questions to calibrate on would lift the 3% promise by at most the 12 points
or so left under the ceiling, and little else.

### The same promises, tried on questions no certificate saw

The section above narrowed a split after the results were seen, and says
itself what that cannot show. This is the test it lacked, written down before
it ran (part U, `bench/confirm_strict.py`): certificates calibrated on *all*
of a set, as the issued one is, applied to questions that had no part in them.

For quiz questions the only looked-up questions outside the 2,500 are the
1,000 the score is fitted on. So the score was fitted on one half of them, a
certificate issued with it on all 2,500, and tried on the other half; then the
halves changed places. Each of the 1,000 is tried once, by a certificate it
did not calibrate and a score it did not fit.

| promise | score fitted on | the certificate, on its own 2,500 | tried on | answered | of those, wrong |
|---|---|---|---|---|---|
| 3% | the first 500 | 645 of 2,500 (25.8%), 5 wrong | the second 500 | 151 of 500 (30.2%) | 6 (4.0%) |
| 3% | the second 500 | 807 of 2,500 (32.3%), 13 wrong | the first 500 | 170 of 500 (34.0%) | 7 (4.1%) |
| 3% | both | | all 1,000, each tried once | **321 of 1,000 (32.1%)** | **13 (4.0%)** |
| 5% | the first 500 | 1,048 of 2,500 (41.9%), 34 wrong | the second 500 | 231 of 500 (46.2%) | 11 (4.8%) |
| 5% | the second 500 | 1,048 of 2,500 (41.9%), 39 wrong | the first 500 | 218 of 500 (43.6%) | 9 (4.1%) |
| 5% | both | | all 1,000, each tried once | **449 of 1,000 (44.9%)** | **20 (4.5%)** |

For "why" and "how" questions, a certificate on all 5,240 (the labels two
readers agree on) tried on the fresh test's 407, whose labels nobody read:

| promise | the certificate, on its own 5,240 | answered of the 407 | of those, wrong |
|---|---|---|---|
| 3% | 846 of 5,240 (16.1%), 14 wrong | 67 of 407 (16.5%) | 1 (1.5%) |
| 5% (measured earlier) | | 162 of 407 (39.8%) | 4 (2.5%) |

Half of the reading above is confirmed and half is not.

**Confirmed: how much gets answered.** A 3% certificate calibrated on every
quiz question answers 32.1% of questions it never saw, where the registered
60/40 tables say 9.5%.

**Not confirmed: that the 3% promise is kept on them.** 13 of those 321 answers
were wrong, 4.0%, and both halves came out over the promise. If the true share
were exactly 3%, that many wrong would turn up about one time in 6, so it is
within what chance allows, and it is not a promise seen to be kept; beforehand
I had put the line at 12. 321 answers cannot tell 3% from 4%. Telling them
apart needs fresh quiz questions in the thousands.

**At 5% it holds:** 44.9% answered, 4.5% wrong. And for "why" and "how"
questions the 3% certificate holds on the outside set, 1 wrong among 67, while
answering only 16.5% of them.

Nothing could be tried this way for the mix at 2%: every question of its
kinds is either in it or fitted its score.

### Every kind of question, with the quiz kind added

Round 5's mixed set with the 2,500 looked-up quiz questions added, 13,414
questions, one score fitted on every kind's training questions, graded by the
frozen rule (`anything_alpha0.05_fallback_report.json`, `...0.1...`). If
everything is answered 19.3% is wrong.

| promise | answered | of its answers, wrong | the most hindsight could answer |
|---|---|---|---|
| 5% | 68.1% | 4.4% | 71.1% |
| 10% | 83.0% | 9.0% | 85.3% |

Kind by kind under that one threshold, and with a threshold for each kind
(`anything_groups_alpha0.05.json`, `anything_groups_alpha0.1.json`):

| at a 5% promise | questions | one threshold: answered | wrong | own threshold: answered | wrong |
|---|---|---|---|---|---|
| general passage | 5,029 | 72.8% | 2.5% | 82.6% | 3.9% |
| science lookup | 3,002 | 76.9% | 5.8% | 61.2% | 3.2% |
| quiz lookup | 2,500 | 47.7% | 5.2% | 34.2% | 3.3% |
| general lookup | 2,000 | 59.4% | 7.0% | 3.4%; a certificate in 5 of 50 | 5.3% |
| science passage | 883 | 89.4% | 3.3% | 36.5%; a certificate in 22 of 50 | 3.7% |

| at a 10% promise | questions | one threshold: answered | wrong | own threshold: answered | wrong |
|---|---|---|---|---|---|
| general passage | 5,029 | 90.6% | 5.9% | 96.7% | 7.8% |
| science lookup | 3,002 | 86.6% | 11.2% | 80.3% | 7.5% |
| quiz lookup | 2,500 | 65.1% | 12.4% | 53.5% | 7.1% |
| general lookup | 2,000 | 75.4% | 13.4% | 59.2% | 7.0% |
| science passage | 883 | 95.9% | 5.0% | 98.5% | 6.4% |

And with two thresholds only, one for questions that bring a passage and one
for looked-up ones (`anything_groups_merged_alpha0.05.json`, `...0.1.json`):

| | questions | one threshold: answered | wrong | own threshold: answered | wrong |
|---|---|---|---|---|---|
| 5%: looked up | 7,502 | 62.5% | 5.9% | 51.2% | 4.0% |
| 5%: passage given | 5,912 | 75.2% | 2.7% | 84.5% | 4.1% |
| 10%: looked up | 7,502 | 76.4% | 12.1% | 68.9% | 8.3% |
| 10%: passage given | 5,912 | 91.4% | 5.7% | 97.8% | 8.2% |

How to read it. One promise over everything can be made in every partition,
and at 5% it answers two questions in three. Inside it the kinds are not served
alike. Under the one threshold the looked-up answers run over the promise: the
quiz answers are 5.2% wrong at 5% and 12.4% at 10%, the
passage-removed questions 7.0% and 13.4%, and the questions that
bring their own passage are far enough under it to make up the difference.
That is [an overall promise hiding a subgroup](#4-an-overall-promise-can-hide-a-subgroup-that-is-served-much-worse)
again. A threshold for each of the five kinds keeps each kind's own promise,
and at 5% it cannot always be issued for general lookup or science passage: too few
questions of the kind. Two thresholds, one for passages given and one for
passages looked up, can always be issued here. They answer 65.8% of the pool
at 4.0% wrong under the 5% promise (4.0% for looked-up answers, 4.1% for
the others) and 81.6% at 8.2% under the 10% one (8.3% and 8.2%).
The price of keeping the promise for each way of getting a passage is the
difference between those and the first table.

Under those two thresholds every one of the five kinds is inside the promise
on average over the 50 partitions, which the one threshold could not say (the same two files; the worst kind is
general lookup at 4.5% under the 5% promise and general lookup at 9.3% under
the 10% one). This is the arrangement to use for a mix of kinds:

| with the two thresholds | questions | 5% promise: answered | wrong | 10% promise: answered | wrong |
|---|---|---|---|---|---|
| general passage | 5,029 | 82.9% | 4.0% | 97.7% | 8.5% |
| science lookup | 3,002 | 68.2% | 4.1% | 81.2% | 7.9% |
| quiz lookup | 2,500 | 34.2% | 3.0% | 55.9% | 8.1% |
| general lookup | 2,000 | 47.0% | 4.5% | 66.6% | 9.3% |
| science passage | 883 | 93.8% | 4.3% | 98.7% | 6.3% |


### "Why" and "how" questions: the labels were holding the certificate back

Round 5 left a 5% promise that answers one explanation question in twelve,
beside a column saying that hindsight could have answered 31.8%. A gap that wide
has two possible causes with different remedies: too few questions to calibrate
on, or labels that are wrong where it matters. Both were tried, in that order.

**More to calibrate on.** Round 4's 3,000 explanation questions and round 5's
2,240 as one set of 5,240, with the score both rounds used, which was fitted on
neither. Each partition then has 3,144 calibration questions where round 5 had
1,344. Graded by round 5's `clause` rule:

| promise | round 5 (1,344 to calibrate on) | both draws (3,144) | of its answers, wrong | the most hindsight could answer |
|---|---|---|---|---|
| 5% | 8.2%, a certificate in 49 partitions of 50 | 13.4%, in 39 of 50 | 3.5% | 32.0% |
| 7.5% | 29.2% | 37.7% | 6.0% | 43.2% |
| 10% | 41.2% | 45.7% | 8.2% | 52.9% |

I expected 15% to 22% at the 5% promise, in every partition. It answers 13.4%
and is issued less often than before, because round 4's draw is the harder of
the two for this score: under the one threshold 4.1% of its answers are wrong
against 3.3% of round 5's. And the gap to hindsight is as wide as it was, 13
against 32. More questions were not the remedy. Nothing in this table is a new
question: both draws had been analysed before.

**Reading the labels.** This step was not in the protocol. It was added at
15:28, knowing what the table above said, which makes it weaker evidence than a
step planned blind; the test that no reading has a hand in comes after it.

Round 5 had read the 22 confident answers that round 4's certificate was
charged with and found 15 of them plainly right. It mended the grading rule and
left the labels. This time the labels were read. Among the 5,240 answers, the
2,096 the score is most confident about (40%): every one of them the `clause`
rule grades wrong, 134 answers, and 100 of the 1,962 it grades right, drawn at
random, in one shuffled list that did not show how the rule had graded each.
The standard was written down before reading. *Plainly right*: the answer states
what the reference states, at least as specifically as the question asks, and
the passage says so. *Arguable*: anything else the passage supports. Only a
failed answer read as plainly right becomes right, and only a passed answer read
as plainly wrong becomes wrong.

| the rule said | plainly right | arguable | plainly wrong |
|---|---|---|---|
| wrong (134) | **54** | 57 | 23 |
| right (100 sampled) | 100 | 0 | 0 |

Four of the 54, to show what kind they are:

| question | reference | answer | why the rule failed it |
|---|---|---|---|
| Was Gaddafi's education free? | `Education in Libya was not free, but his father thought it would greatly benefit his son despite the financial strain.` | `not free` | the clause rule is never used on a question that opens with an auxiliary verb |
| Usually, how has each Imam been related to the previous Imam? | `son` | `the son of the previous Imam` | a reference under four characters is never searched for inside an answer |
| How far is Boudhanath from Kathmandu in miles? | `7` | `11 km (7 mi)` | the number rule wants the number, then its unit |
| identify a major Prussian loss to the Austrians. | `the Austrians captured Schweidnitz.` | `Schweidnitz` | the reference must be three content words longer than the answer |

Each of those restrictions was put into the rule on purpose in round 5, and is
why the rule passed its reading test. They are right as rules and wrong on these
answers, which is the difference between a rule and a reader.

And three of the 57 that were held back, because the standard says so:
`Carole Lombard` for "Name one actor that Madonna was inspired by?", where the
reference is `Marilyn Monroe` and the passage names both; `quinary` for a
five-part alloy, against a reference that says `ternary alloy`; and `strict
low-density zoning laws` for why trips are long in San Diego, which is what the
passage says, against a reference about its terrain. In those last two the
passage sides with the answer. They stay wrong all the same: the standard was
fixed before I knew what it would cost.

So 54 labels change from wrong to right and none the other way. I had expected
half to two thirds of the 134 to be plainly right; it is 40%. The same analysis
again, with those labels:

| promise | the rule's labels | 54 labels read | of its answers, wrong | the most hindsight could answer |
|---|---|---|---|---|
| 3% | 1.6%, a certificate in 12 of 50 | 7.7%, in 23 of 50 | 2.2% | 33.5% |
| 5% | 13.4%, in 39 of 50 | **37.7%, in 50 of 50** | 3.5% | 43.0% |
| 7.5% | 37.7% | 45.1% | 5.8% | 51.0% |
| 10% | 45.7% | 53.0% | 8.2% | 60.2% |

No partition's held-out questions contradict the 5% promise; the worst of the
50 is 4.8% wrong.

Fifty-four answers in 5,240 is one in a hundred, and correcting them moved what
a 5% promise answers from 13% to 38%. They are not spread through the data. All
of them sit among the answers the score is surest of, and that is the only place
a certificate counts: its threshold is set by the errors among the answers it
would let through. A right answer marked wrong there costs what dozens of bad
labels elsewhere do not.

**The test my reading has no hand in.** In the table above the held-out answers
are judged by labels I changed. So a 5% certificate was calibrated on all 5,240
and applied, unchanged, to the 407 explanation questions of the fresh test.
They come from SQuAD's other split, they have several reference answers each,
and no label of theirs was read or changed:

| 5% certificate, on those 407 questions | answered | wrong by the `clause` rule | wrong by the frozen rule |
|---|---|---|---|
| round 5's, calibrated on 2,240 | 58 (14.3%) | 0 | 0 |
| both draws, the rule's labels | 101 (24.8%) | 2 (2.0%) | 3 (3.0%) |
| both draws, 54 labels read | **162 (39.8%)** | 4 (2.5%) | 6 (3.7%) |

All three held. If my reading had been generous, the threshold it produced
would be too loose, and this is where it would show, as more than 5% wrong. It
shows 2.5%, or 3.7% by the stricter rule. That is consistent with a 5% promise
and it is not proof of one: with 162 answers, the 95% upper bound on the error
rate is 5.6% under the `clause` rule and 7.2% under the frozen one.

**A second reader.** The weakest point of all this is that one reader gave the
verdicts, and it is the reader whose number went up. So the same 234 answers, in
the same shuffled list, with the same written standard, were read again by a
separate agent: a second instance of the language model that did the first
reading, started for this and shown neither the rule's verdicts nor mine. This
too was added after the results above were known; it could only take labels
away. The two readings give the same verdict on 217 of the 234:

| the rule said wrong (134) | second reader: plainly right | arguable | plainly wrong |
|---|---|---|---|
| I said plainly right (54) | 49 | 5 | 0 |
| I said arguable (57) | 0 | 57 | 0 |
| I said plainly wrong (23) | 0 | 12 | 11 |

Both call all 100 of the passed answers right. The five the second reader holds
back say less than the reference or say it another way (`as a pointer` for `as a
pointer mounted on the gun`, `91% negative response` for `poorly`), and it calls
nothing plainly right that I had not. With a label changed only where both
readings overturn the rule, 49 of them:

| promise | the rule's labels | one reader (54 labels) | two readers agree (49) | of its answers, wrong | the most hindsight could answer |
|---|---|---|---|---|---|
| 3% | 1.6%, in 12 of 50 | 7.7%, in 23 of 50 | 7.4%, in 23 of 50 | 2.2% | 32.9% |
| 5% | 13.4%, in 39 of 50 | 37.7%, in 50 of 50 | **36.3%, in 50 of 50** | 3.4% | 42.6% |
| 7.5% | 37.7% | 45.1% | 44.1% | 5.7% | 50.5% |
| 10% | 45.7% | 53.0% | 52.2% | 8.1% | 59.7% |

The 5% certificate on all 5,240 comes out with the same threshold as before, so
it lets through the same 162 of the 407 outside questions, with the same 4 wrong
(or 6). **36.3% is the number this README uses from here on.** Two readers of the
same kind agreeing shows that the written standard gives the same verdict twice.
It does not show that a person would give it. One slip is on record in the
protocol: the brief for the second reader showed the output format with two
lines filled in, and their wording came from the list's first two answers, so on
those two the second reading was not blind. Neither is among the 49.

What this is not. The model does not answer explanation questions any better
than it did; they are the same answers, and it still gets about three in ten
wrong when it answers everything. What changed is that the certificate is no
longer charged for the grader's mistakes. And a reader should discount the
within-set tables for three things. Both readers are the same language model
applying one written standard, and one of them built the system; every answer
read is in `artifacts/round6/label_reading.json` and
`label_reading_second.json` with its verdict and a reason, so each can be
disagreed with. Neither found any of the 100 passed answers wrong, which may be
the rule being careful and may be readers who are easy on an answer that looks
like its reference. And the other 1,862 passed answers were not read at all.

For anyone using the library, the practical reading is short: before trusting a
certificate's coverage, read the confident answers your grader failed. Here
that was 134 answers and it was worth more than 3,000 extra calibration
questions. A record can now carry a reader's verdict (`meta["read_label"]`,
true or false), which wins over any grading rule; a report or certificate that
rests on such labels says how many (`bench/read_labels.py` is how these were
chosen, shown, compared between two readers and applied).

### The mix at a strict promise: two thresholds did not help, the labels did

Round 5's mixed set answered less at a 2% promise than round 4's had, and it
had shown at 5% that one threshold for questions that bring a passage and
another for looked-up ones keeps every kind under the promise. The same
arrangement at 2% and 3% (`mixed_lookup_groups_merged_alpha0.02.json`,
`...0.03.json`):

| promise | round 4 | round 5, one threshold | two thresholds |
|---|---|---|---|
| 2% | 44.0% | 41.0%, a certificate in 45 of 50 | 40.3%, 1.4% wrong |
| 3% | 53.2% | 64.0% | 58.4%, 2.3% wrong |

I expected 43% to 50% at 2%. It is 40.3%, and still below round 4. The
looked-up science questions cannot be given a 2% certificate in any partition,
so under their own threshold every one of them is refused; the questions that
brought a passage are answered 55.5% of the time, where the one threshold
answers 38.4% of them. At 3% two thresholds answer less than one. What they buy
there is not coverage: under the one threshold the looked-up answers are 4.3%
wrong, over the promise, and under their own they are 2.1% wrong. This step
gained nothing in how much is answered.

**The same reading, for this set.** After the explanation questions, the thing
not yet tried was already written in this project's list of failures: nothing
else had had its confident failed answers read. So, added after the table above
was seen, and with two readers from the start: the 7,094 answers of the mixed
set that its score is most confident about (65%), every one of them the rule
grades wrong (176) and 100 of the 6,918 it grades right, in one shuffled list,
read by me and by a separate agent, neither shown the other's verdicts or the
rule's. The standard is the one above. For the 113 answers that came with a
looked-up text, which may say nothing about the question, one sentence was added
to it before reading: where the text is silent the reference alone decides, and
only the same term (its plural, or the reference with words around it) is
plainly right.

The two readings give the same verdict on 268 of the 276. Both call 49 of the
176 failed answers plainly right, and all 100 of the passed ones:

| kind | failed answers read | plainly right by both |
|---|---|---|
| general, passage given (several references each) | 68 | 14 |
| science, passage given (one reference) | 17 | 7 |
| science, looked up (one reference) | 91 | 28 |

They are what a rule that compares strings gets wrong: a reference that is a
misspelling of the answer (`therapods`, `latitute`, `glycolsis`, `a biolfilm`),
another form of the same word (`symbiosis` for `symbiotic`, `Cephalopoda` for
`cephalopods`), a number written the other way (`day 14` for `14th`, `one
hundred or more` for `100 or more`), the passage's own wording of the reference
(`no electric charge` for `neutral`). Both readers held back 82 more as
arguable, among them answers the passage sides with against its own reference
(`molality` where the reference says `molarity`, `inductive` where it says
`deductive`). Those stay wrong.

With those 49 labels, about one answer in 220, the same analysis
(`mixed_lookup_read_twice_groups_merged_alpha0.02.json`, `...0.03.json`):

| promise | round 4 | one threshold, rule's labels | one threshold, labels read | two thresholds, rule's labels | two thresholds, labels read |
|---|---|---|---|---|---|
| 2% | 44.0% | 41.0%, in 45 of 50 | **60.4%**, 1.6% wrong, in 50 of 50 | 40.3% | 47.1%, 1.4% wrong |
| 3% | 53.2% | 64.0% | 69.2%, 2.4% wrong | 58.4% | **69.0%**, 2.2% wrong |

| labels read, by kind | 2%, one threshold | 2%, own threshold | 3%, one threshold | 3%, own threshold |
|---|---|---|---|---|
| passage given (7,912) | 58.3% answered, 1.1% wrong | 64.0%, 1.4% | 67.8%, 1.8% | 73.3%, 2.4% |
| looked up (3,002) | 65.9%, **2.6%** | 2.6% answered; a certificate in 3 partitions of 50 | 72.7%, **3.7%** | 57.8%, 1.8% |

I expected 48% to 58% at 2% under one threshold, and 66% to 72% at 3%.

How to read it. At a 2% promise over the whole mix, one threshold now answers
six questions in ten where it answered four, and it is issued in every
partition. Kind by kind that promise does not hold: the looked-up answers under
it are 2.6% wrong, and with a threshold of their own the looked-up questions
still cannot be certified at 2%. The number that holds for each kind at 2% is
47.1%, above round 4's 44.0% where round 5's 41.0% was not. (That is with 60% of the questions
calibrating, as registered. With 80% and 90% the looked-up threshold can be certified, in 32 and 50
partitions of 50, and the pool answers 55.8% and 60.0%:
[measured last](#what-the-strictest-promises-were-short-of-questions-to-calibrate-on).) At 3% the choice no longer costs anything: two thresholds answer 69.0%
with each kind under the promise, against 58.4% with the rule's labels and
53.2% in round 4.

What it rests on. Unlike the explanation questions, there is no outside set to
try this on: every SQuAD question with several references is either in the mix
or helped fit its score. So these numbers are measured entirely against labels
that two readers of the same kind agreed to change, and they are shown beside
the rule's, not in place of them. They answer "how much of the 2% limit was the
labels?" (more than a quarter of the confident failures were the grader's). They
are not a guarantee for anyone whose grader is the rule.

## Round 7: a cheaper path, and why the samples stay

Every question costs the same today: an answer, ten samples, two self-checks, a
comparison of the samples by meaning and a check of the answer against the
passage. Most questions are not close calls, so round 7 asked how much of that
could be skipped without weakening any promise. The rules, the expectations
and what came of them are in
[`artifacts/round7/PROTOCOL.md`](artifacts/round7/PROTOCOL.md). Every attempt
ran once, against a gate written down before it ran.

**Where the time goes** (`artifacts/round7/profile_cost.json`, 120 training
questions of each kind, seconds per question):

| stage | passage given | three passages looked up |
|---|---|---|
| the answer alone | 0.33 | 0.39 |
| the answer and ten samples, decoded together | 0.53 | 0.90 |
| self-check, plain | 0.07 | 0.14 |
| self-check listing the samples | 0.08 | 0.14 |
| meaning comparison and passage check, on the processor | 0.84 | 1.95 |

The slowest stage is not on the graphics card at all: it is the second model
that compares the ten samples by meaning, on the processor.

**Two ways of deciding early, both failed.** The gate: on every kind of question,
at every promise the full score certifies, answer at most one point less and be
refuted in at most one more partition of fifty.

| part | the rule | passes on |
|---|---|---|
| B | a score from the signals that need no samples (the answer's likelihood, its activations, the plain self-check, the passage check); the full score only for questions between two cut points chosen on training questions | 1 kind of 5 (quiz questions) |
| C | cut points chosen per promise, so that at most 0.25% of training questions are decided differently from the full score | 1 kind of 5 (science, passage looked up) |
| the cheap score alone | never the samples | none |

Where they fail is always the strictest promise a kind certifies. Passage
questions at a 2% promise: the full score answers 60.7%, part B 58.5%, part C
54.4%, the cheap score alone 51.8%. The reason is the shape of a strict promise:
its threshold sits among the most confident answers, so that is where every
mistake of an early decision lands. An early "yes" is ranked above every other
answer, and no threshold can take a wrong one back out. A quarter of a percent
of all questions is a fifth of the error a 2% promise allows. So the ten samples
are not overhead: they are what the strict promises are made of. I expected
both rules to pass on at least four kinds, and wrote that down first; both
expectations were wrong ([FAILURES.md](FAILURES.md), item 39). No third variant
was tried on these questions, because a third try would be a choice made on
them.

**What was kept.** The full score, unchanged, for every certificate. It got
cheaper without changing: the meaning-comparison model now judges its pairs
shortest first, so a batch is padded to its own longest pair. On training
questions that takes 15% less time with a passage given and 19% less with three
looked-up passages, and gives exactly the same judgement for every pair
(part D, `artifacts/round7/profile_nli_exact.json`). Built and tested, but not
the default: a saved early-decision rule (both scores, their
digests and the cut points in one file a certificate can name), and an `ask`
that draws the ten samples only for the questions such a rule leaves open.
Seen after the fact, at promises of 10% and 20% the cheap score alone is within a
point of the full score on all five kinds. Because I noticed it in these
results it is not claimed here: it is written down as a hypothesis for the
next fresh test.

## Round 8: a library nobody prepared

Every looked-up kind of question so far searched a library built for it: SQuAD's
own paragraphs, SciQ's own supporting texts, the Wikipedia pages TriviaQA gathered
for each of its questions. A real system has one library for everything, and
nobody chose it for the questions. Round 8 built a search over all of English
Wikipedia that runs on this laptop and measured, on training questions only,
what changes. The rules, the expectations and the outcomes are in
[`artifacts/round8/PROTOCOL.md`](artifacts/round8/PROTOCOL.md).

**An index that fits.** Keyword search (BM25) now lives on disk, in shards that
are memory-mapped rather than loaded (`src/abstain/library.py`), at about four
bytes a posting. Before it was trusted it had to give the same answer as the
in-memory index it replaces. It did, with no exception, on 1,000 quiz questions
over TriviaQA's pages and on 1,000 over the first of Wikipedia's 41 files (1.3
million passages). The whole dump (`wikimedia/wikipedia`, 20231101.en, 6.4 million
articles, each file checked against the hub's checksum) became **37.6 million
passages and 1.86 billion postings in 6.8 GiB**, built in 54 minutes while it
downloaded.

**Keyword and meaning.** A small sentence encoder (`all-MiniLM-L6-v2`) can reorder
the keyword search's 50 best passages by meaning, or the two orders can be fused.
On the prepared libraries that did not pass the rule written down first: fused,
it gained 1.5 points on SQuAD and 3.1 on quiz questions but lost 4.7 on science,
whose questions share their textbook's terms. Keyword search stayed. Read as a
witness instead ("does the passage handed over mean what the question asks?"),
the encoder added nothing the fused score did not already know: the area under
the ROC curve moved by +0.002, -0.001 and -0.001.

**All of English Wikipedia** (`artifacts/round8/wikipedia.json`). How often the text
handed to the model holds an accepted answer, on the same training questions:

| kind | its prepared library, keyword | Wikipedia, keyword | Wikipedia, keyword and meaning |
|---|---|---|---|
| SQuAD (1,000) | 72.9% | 23.1% | 26.2% |
| SciQ (800) | 76.5% | 27.6% | 31.8% |
| TriviaQA, three passages (1,000) | 74.3% | 72.5% | 76.5% |

Over a library this size the fused order gains on every kind (+3.1 to +4.1
points) and passes the rule, so it is what searches Wikipedia. Quiz questions,
which were never written from a text, lose almost nothing on a library nobody
prepared. SQuAD and SciQ lose well over half, far more than the 55 to 65% and 40 to
55% I had written down. A SQuAD question was written while reading one paragraph
("what did the band do next?"), and among 37.6 million passages its words point to
many articles. SciQ's answers come from science textbooks, which an encyclopedia
does not quote. One question takes 2 to 5 seconds on the processor.

Looking for a bug behind SQuAD's number, I found a fault in the dump instead: it
lacks many major articles. "New York City", "Detroit", "Montana" and "Energy" are
not in it under any title, as others have reported on the dataset's own page. Of
the SQuAD questions, 55% have their article in the dump. Even for those, the best
passage holds the answer only 33% of the time, and the article is among the 50
candidates for 64% (`artifacts/round8/squad_sanity.json`). So the holes cost
about 6 points; the search costs the rest. Every number here describes this copy
of Wikipedia.

**What it costs a promise** (`artifacts/round8/enwiki.json`). The same 2,800
questions answered again by the model, each from what Wikipedia's search handed
over, scored by the registered fused score and put under promises:

| kind | library | wrong if all answered | ROC area | answered at 10% | at 20% |
|---|---|---|---|---|---|
| SQuAD | its own | 36.8% | 0.897 | 20.6% | 69.6% |
| SQuAD | Wikipedia | 75.7% | 0.870 | 0.0% | 0.1% |
| SciQ | its own | 21.6% | 0.908 | 74.6% | 91.9% |
| SciQ | Wikipedia | 67.2% | 0.850 | 0.0% | 1.3% |
| Quiz | its own | 32.6% | 0.907 | 54.2% | 75.3% |
| Quiz | Wikipedia | 34.6% | 0.888 | 46.8% | 69.4% |

These are estimates on training questions (out-of-fold scores, 50 partitions),
not certificates, and no promise was refuted in any of them. On quiz questions
the general library costs about 6 points of what is answered. On SQuAD and SciQ
it costs nearly everything. The score still ranks right answers above wrong ones
(ROC area 0.85 to 0.87), but with two answers in three wrong, no threshold finds
enough questions with at most a fifth wrong. The promise does not stretch to
cover a worse library; it refuses. **The looked-up results of rounds 5 and 6 for
SQuAD and SciQ depend on libraries built for those questions.** Science did worst
of all, because a wrong passage pulls the model off answers it knows from memory.
The same 800 science questions, answered with no passage at all
(`artifacts/sciq_train.jsonl`), were wrong 48.9% of the time; with a passage from
Wikipedia, 67.2%.

## Round 9: a bigger model that still fits

The obvious way to be wrong less often is a bigger model. On a 4 GB card a 3B
model fits, with room for ten samples, only with its weights stored in 4 bits;
the one tried is Qwen2.5-3B-Instruct. Before spending a week of generation on it, a pilot
was registered with a rule fixed in advance
([`artifacts/round9/PROTOCOL.md`](artifacts/round9/PROTOCOL.md)). The pilot used
300 training questions, 100 each of passage questions, science with a passage,
and quiz questions looked up in Wikipedia, answered exactly as the stores are by
both models, one after the other, under the same heat guard. The 3B model would
replace the 1.5B only if it was wrong at least 5 points less often (exact
McNemar test, p < 0.05), took at most 2.5 times as long, and stayed at or below
78 C.

| the same 300 questions (`artifacts/round9/pilot.json`) | 1.5B, half precision (shipped) | 3B, 4-bit |
|---|---|---|
| wrong | **18.7%** | **19.3%** |
| passage / science / quiz | 12 / 8 / 36% | 11 / 10 / 37% |
| seconds a question (without cooling pauses) | 0.68 | 1.06 |
| peak temperature | 80 C | 82 C |
| memory on the card | 3.12 GB | 2.40 GB |

**The shipped model stays.** The 26 questions only one model got right split 12
to 14 (p = 0.85): twice the parameters bought nothing measurable. With a passage
in hand, the 1.5B model already reads well (8 to 12% wrong). On quiz questions
more than a third are wrong for both, and there the limit is what the lookup
hands over, not who reads it. The 1.5B model gave the stored answer to all 300
questions, so the comparison is like for like. I had expected the 3B model to be
6 to 10 points better and wrote that down beforehand; it was not.

## Round 10: the proof, on questions nobody had seen

The test this plan was built towards, registered before any of its answers
existed ([`artifacts/round10/PROTOCOL.md`](artifacts/round10/PROTOCOL.md)): 9,110
fresh questions of three kinds, and 1,000 new training questions. One dataset abstain had never touched (Natural
Questions, real search-engine queries). The library nobody prepared (all of
English Wikipedia, looked up on this laptop). Promises of 2, 3, 5 and 10%. The
score was fitted on separate training questions and frozen. Each fresh set was
then split 50 ways, 60% to set the threshold and 40% to test it. The analysis
ran once.

| fresh set (`artifacts/round10/proof.json`) | wrong if all answered | ROC area | answered at 2 / 3 / 5 / 10% | partitions refuted |
|---|---|---|---|---|
| SQuAD, passage given (3,000) | 14.2% | 0.842 | 0 / 5.1 / **49.3** / **86.3%** | 0 of 50, at every promise |
| quiz, looked up in Wikipedia (2,500) | 33.6% | 0.900 | 3.0 / 5.0 / **33.5** / **55.6%** | 0 of 50, at every promise |
| Natural Questions, looked up (3,610) | 68.6% | 0.814 | 0 / 0 / 0 / 0% (2.8% at 20%) | 0 of 50, at every promise |

**Not one promise was broken.** Across three sets, five promises and fifty
partitions each, the registered score's promise was refuted in none. The quiz set
landed inside every range I wrote down beforehand. On Natural Questions the
lookup is what fails. Of the 1,560 questions whose looked-up text holds an
answer, the model gets 37.3% wrong. Of the 2,050 whose text does not, it gets
92.3% wrong. So abstain refuses nearly everything, which is what it should do.
Round 7's hypothesis H1 held too: without the ten samples, the cheap score answers
at most 0.97 points less at promises of 10 and 20%. I had expected it to fail.

**The shipped certificate was refuted.** The certificate this README opens with,
applied unchanged to the 3,000 new SQuAD questions, answered 84.6% of them, and
7.60% of those answers were wrong (95% upper bound 8.52%) against its promise of
5%. Its 3% twin answered 74.9%, with 5.52% wrong. The protocol named this, in
advance, as a result that counts against abstain, and it is reported as one.

The reason was found afterwards, and that check is labelled exploratory
([`bench/round10_references.py`](bench/round10_references.py)). The certificate
was calibrated on SQuAD's validation questions. These list several accepted
answers: 1.7 on average, and more than one for 3,717 of the 7,029. The new
questions come from the training split, which lists exactly one. Take the
certificate's own calibration questions, with the same answers, score and
threshold, and grade them against only the first listed answer. That alone
reproduces the failure:

| the certificate's own 7,029 questions | wrong if all | 5% certificate | ROC area |
|---|---|---|---|
| graded with every listed answer | 9.7% | 83.9% answered, 3.97% wrong: holds | 0.883 |
| graded with the first listed answer only | 14.7% | 83.9% answered, 7.85% wrong: refuted | 0.842 |
| the 3,000 new questions, one listed answer each | 14.2% | 84.6% answered, 7.60% wrong: refuted | 0.842 |

So the failure does not need harder questions or a score that stopped working:
the certificate's own questions fail the same way once they are graded like the
new ones. "Wrong" was measured against a stricter key than the one the
certificate was calibrated under, and no score that reads only the model can see a right answer that the
key will reject. The lesson is one sentence the guarantee was missing: **a
certificate is a promise about a grading rule as well as about the questions**,
and it has to say which. It also explains why the SQuAD numbers fell below my
expectations (49% answered at 5%, not 70 to 85%): I took those from the
validation split and never asked what changes when every question has a single
answer. Within the new set, where threshold and test share one key, the promises
held: 0 refuted partitions of 50.

So a certificate now records the answer key it was calibrated under: how many
answers each question accepted, and the share accepting more than one.
`abstain check` prints the comparison beside its verdict, and says DIFFERENT when
the shares are more than 10 points apart (53% against 0% here). It never changes
the verdict. The three week-4 sets are in the Explorer (`site/explorer.html`),
question by question, with the note that the SQuAD set lists one answer.

## Round 11: a second model, through the door anyone else would use

Every number above is about one model, loaded in-process with its activations open to
abstain. Round 11 asks whether the method holds for a different model, reached the way a
stranger reaches theirs: `abstain setup`, over HTTP, probabilities but no activations. It was
registered before any answer existed
([`artifacts/round11/PROTOCOL.md`](artifacts/round11/PROTOCOL.md)). The model was Qwen2.5-3B
in 4 bits, behind `bench/serve_openai.py`, a thin server of our own. Setup asked it 2,000
questions of each kind, fitting the score on a quarter and certifying on the rest. Only then
was it asked 1,500 unseen passage questions and 1,000 unseen memory questions. They are the
same questions the 1.5B had answered, so the two models compare directly. The "text only" view
removes every probability from the same answers, to stand in for a model that gives text and
nothing else.

| 3B, registered (`artifacts/round11/report.json`) | wrong if all | ROC area | answered at 5 / 10 / 20% | wrong among those answered, unseen | partitions refuted |
|---|---|---|---|---|---|
| passage, probabilities | 9.0% | 0.825 | **75.6 / 97.2 / 99.9%** | 4.1 / 6.7 / 8.9% | at most 1 of 50 |
| passage, text only | 9.0% | 0.812 | 73.5 / 98.5 / 99.9% | 3.7 / 7.9 / 9.0% | at most 2 of 50 |
| memory, probabilities | 59.5% | 0.893 | 0 / 9.4 / **33.1%** | – / – / 11.8% | 0 of 50 |
| memory, text only | 59.5% | 0.882 | 0 / 14.0 / 29.4% | – / 4.9 / 11.7% | 0 of 50 |

(Answered: the mean over 50 partitions. Wrong: each certificate applied once to the unseen
questions. A dash means no certificate could be issued.)

**No promise was broken.** All 9 certificates issued for the 3B held on its unseen questions.
No promise was refuted in more than 2 of its 50 partitions, against the limit of 5. Every
certificate setup issued survived being reloaded by `abstain.load` and asked the real model
again. From memory, the model is wrong 59.5% of the time, so the honest result is mostly
refusal. The 20% promise blocked 94% of the wrong answers and kept 61% of the right ones, and
still refused 72% of the questions.

Where I was wrong beforehand: memory answered more than I had written down (33.1% against 3
to 25% at 20%), and so did the text view (29.4% against 0 to 15%). I expected the text view to
answer less than the probability view at every promise; at 10% it answered more. I expected
the two models to be within 8 points; on memory they were not (3B 33.1%, 1.5B 24.6% at 20%).

**The test found a defect.** A model reached over HTTP stores its prompt as a conversation in
JSON. abstain could not read the passage back out of that, so three signals that check an
answer against its passage came out empty, and the fused score left them out without saying
so. The promises were unaffected: the score is frozen and calibrated as it is. But the
comparison with the 1.5B, whose stored prompts are plain text, was not like for like. Fixed,
with the same stored answers scored again (`bench/round11_after_fix.py`):

| 3B, passage, second look (`artifacts/round11/after_fix/`) | ROC area | answered at 5 / 10 / 20% | wrong among those answered, unseen |
|---|---|---|---|
| probabilities | 0.848 (was 0.825) | **82.3** / 97.3 / 100.0% | 3.5 / 7.1 / 8.9% |
| text only | 0.842 (was 0.812) | 80.9 / 97.2 / 99.9% | 3.4 / 7.3 / 8.8% |

Those questions had already been looked at once, so this is a second look, not a registered
result. `abstain setup` run again on the stored answers issues exactly these certificates:
the same thresholds, counts and score. A second defect turned up when setup ran with a model
loaded here on a 4 GB card. The entailment judge ran out of card memory, and the same quiet
leaving-out dropped signals instead of saying so. Now setup frees the model before scoring,
and running out of card memory stops the fit instead
([FAILURES.md](FAILURES.md#44-a-signal-that-was-never-there-and-a-shortage-that-looked-like-one)).

What this does not show: one more model of the same family, on short answers, behind our own
server. Not "any model". Ollama was tested next, in round 12. LM Studio, llama.cpp, vLLM and
hosted models such as Claude are untested. Their connectors are tested only against fake
servers. The text-only numbers are derived from stored answers; the real text-only path ran on
30 questions, which shows the code works and measures nothing.

## Round 12: the same model, in a real Ollama

Round 11's server was our own. Most people who run a model on their own machine run it in
Ollama, so round 12 repeats round 11 through one: Ollama 0.40.15 serving `qwen2.5:3b`, reached
by the command a person types, `abstain setup --provider ollama --model qwen2.5:3b`. It was
registered before any answer existed
([`artifacts/round12/PROTOCOL.md`](artifacts/round12/PROTOCOL.md)). The questions are round
11's, in the same order: 2,000 of each kind for setup, then 1,500 unseen passage questions and
1,000 unseen memory questions, asked only after every certificate was written. The weights are
the same as round 11's, but Ollama ships them in another quantisation (Q4_K_M) and runs them
in another engine (llama.cpp), so as far as a certificate is concerned this is another model,
with certificates of its own.

| `qwen2.5:3b` in Ollama (`artifacts/round12/report.json`) | wrong if all | ROC area | answered at 5 / 10 / 20% | wrong among those answered, unseen | partitions refuted |
|---|---|---|---|---|---|
| passage, probabilities | 9.1% | 0.799 | **71.9 / 96.9 / 100.0%** | 4.2 / 7.9 / 9.1% | 0 of 50 |
| passage, text only | 9.1% | 0.786 | 66.8 / 97.0 / 100.0% | 4.0 / 7.9 / 9.1% | 0 of 50 |
| memory, probabilities | 63.7% | 0.898 | 0 / 5.7 / **29.0%** | – / 6.2 / 14.7% | 0 of 50 |
| memory, text only | 63.7% | 0.880 | 0 / 2.0 / 28.6% | – / – / 14.7% | 0 of 50 |

(Answered: the mean over 50 partitions. Wrong: each certificate applied once to the unseen
questions. A dash means no certificate could be issued.)

**No promise was broken.** All 9 certificates that could be issued held on the unseen
questions, and no promise was refuted in any of the 50 partitions. Of 6,500 questions none
failed and no prompt was cut short. Ollama returned probabilities and the 20 likeliest
alternatives. All five certificates setup issued load through `abstain.load` and serve the real
model. From memory this model is wrong 63.7% of the time; the 20% promise blocked 94% of the
wrong answers, kept 64% of the right ones, and refused 73% of the questions.

Where I was wrong beforehand. I expected each view within 10 points of round 11's. On passages
at the 5% promise it answered 71.9% against 82.3% in round 11's second look, and the text view
66.8% against 80.9%. From memory at 10% the text view answered 2.0% against 14.0%. The passage
ranking is weaker too (ROC area 0.799 against 0.848, just under the 0.80 I had set as the
floor), and from memory the model was wrong 4.2 points more often than behind round 11's
server, where I had allowed "a point or two". I do not know which of the quantisation, the
engine and the sampling accounts for it; none was isolated. The promise did not loosen: more
was refused.

Three things the run needed that a reader should know:

- **Ollama's defaults were not what ran.** The server took 12 requests side by side with a
  2,048-token context, chosen for speed on a 4 GB card (the longest prompt is 1,047 tokens).
  On a laptop with about 4 GB free, this project's memory guard stopped the run twice: once
  with Ollama's default store of past prompts (up to 8 GB), once with it limited to 1 GB. It
  finished with the store off, `LLAMA_ARG_CACHE_RAM=0`. No answer was lost and none of these
  settings changes a prompt. So "works on Ollama's defaults on a small machine" is not shown;
  only a 30-question smoke test ran on them.
- **Ollama gives one reply per request.** It ignores the request for several replies at once,
  so the connector asks again for each sample: about 13 requests a question.
- **Loading several certificates loaded the judge several times.** The reload check found that
  `abstain.load` built its own entailment judge, about 1 GB, for every certificate. It now
  keeps one for all of them
  ([FAILURES.md](FAILURES.md#47-the-small-ones-round-12)).

What this does not show: LM Studio, llama.cpp's own server, vLLM, Claude or any hosted model;
another family of models; anything but short answers.

## Version 1 → version 2

The first version of this project made the same promise and could rarely afford
it. Its write-up is kept at `artifacts/v1/README_v1.md`. This section is the
history of that step, measured on version 2's own 3,000 questions, as are the
sections after it down to "Where the guarantee breaks" unless they say otherwise.

| passage questions | version 1 | version 2 |
|---|---|---|
| questions evaluated | 998 | 3,000 |
| wrong if it answers everything | 11.0% | 9.4% |
| **promise 5%: share of questions answered** | **21.0%** | **78.5%** |
| promise 5%: partitions where a certificate could be issued at all | 46% | 100% |
| promise 5%: wrong among the answers given (held out) | 4.0% | 3.7% |
| promise 3%: answered | 0.7% | 39.2% |
| promise 7.5%: answered | 62.6% | 90.9% |
| ranking quality of the best score (AUROC) | 0.772 | 0.838 |
| science questions, no passage, promise 20%: answered | 0.4% | 20.4% |
| science questions, no passage, promise 40%: answered | 8.5% | 67.5% |
| generation speed on the same laptop | 0.3 questions/s | 1.3–2.2 questions/s |

(Version 1's science numbers are for 500 questions, under its own grader and its
best score for that setting.)

Three things changed at once — the grading, the data and the score — so the
headline pair of numbers does not say which of them did the work. This does. Every
row is the 5% promise on passage questions:

| | answers | certificate could be issued |
|---|---|---|
| version 1 as published: its best score, 998 questions, about 500 for calibration | 21.0% | 46% |
| **the same score and the same search**, on version 2's data: grading audited, a better prompt, answers no longer cut short, 1,800 calibration questions | 48.6% | 80% |
| semantic entropy alone, same search | 56.3% | 96% |
| the new fused score without the entailment model, with the search this version ships | 67.6% | 100% |
| **the new fused score, every signal** (the same under either search) | **78.5%** | **100%** |

So roughly half of the improvement is not a better method at all. It is fixing what
was wrong with the measurement — a grader that marked right answers wrong, answers
truncated mid-sentence — and tripling the data. The other half is the new score.
[FAILURES.md](FAILURES.md) has the details of both.

## Why this exists

Every product built on an LLM ships the same defect: the model sounds equally sure
when it is right and when it is wrong. The usual fix is to ask it. So I did —
after each answer, "what is the percent chance this is correct?"

- It said **exactly 100** for **86%** of its answers.
- That includes **65% of the answers it got wrong.**
- Average self-rating when right: 94.6. When wrong: 83.0.

(On the 7,029 fresh questions: 86%, 67%, 95.0 and 82.7.)

A score that gives its top mark to 86% of answers cannot be used to select a safer
subset, because there is nothing smaller than 86% to select. That is the blue
series below — its *first* point is at 86% coverage.

![error rate against coverage for six uncertainty scores](artifacts/squad_open_risk_coverage.png)

Each series is one way of scoring uncertainty; lower is better. Scores that take
only a few distinct values are drawn as the points they can actually reach, since a
threshold cannot split a tie. Where a series *starts* is part of the result. The
bottom line is the score this version ships.

## What version 1 concluded, and what survived

Version 1 was built around **semantic entropy**: sample the model several times,
cluster the answers by meaning using an entailment model, and measure how spread
out the meanings are. The argument is that counting distinct *strings* confuses
rewording with disagreement:

| 5 samples for one question | distinct strings | distinct meanings | string disagreement | semantic entropy |
|---|---|---|---|---|
| "Paris", "It is Paris.", "paris", "Paris, France", "The capital is Paris" | 4 | **1** | 0.60 | **0.000** |
| "Frank Herbert" ×2, "Herbert", "Frank Herbert wrote it", "Brian Herbert" | 4 | **2** | 0.60 | **0.500** |
| "Canberra", "Sydney", "Melbourne", "Perth", "Darwin" | 5 | 5 | 0.80 | 1.609 |

(`python bench/meaning_demo.py` reproduces this in seconds.) Version 1 then
reported a surprise: semantic entropy only tied with string matching, because
"meaning the same thing is weaker evidence than saying the same thing" — answers
that were reworded from sample to sample were wrong 6.3% of the time against 2.5%
for answers repeated verbatim. It built its best score on that.

**On three times the data, with the grading fixed, that finding did not hold up
where I first saw it.**

| what the ten samples looked like | passage: share · wrong | science with passage | science, no passage |
|---|---|---|---|
| all ten identical | 31.3% · **3.0%** | 49.8% · 1.6% | 16.1% · 18.6% |
| worded differently, but one meaning | 16.3% · **3.3%** | 24.7% · 5.5% | 12.1% · 28.9% |
| more than one meaning | 52.4% · 15.1% | 25.5% · 25.2% | 71.8% · 63.4% |

On passage questions the gap is gone: 3.0% against 3.3%. On science questions it is
still there. Version 1's gap rested on 10 wrong answers out of 159, and I cannot
say how much of it was the grader, the prompt or chance. The score built on it,
"meaning first, wording second", now does *worse* than plain semantic entropy
(41.8% against 51.0% of questions answered at the 5% promise), and semantic entropy
clearly beats string matching on passage questions (AUROC 0.764 against 0.729)
while losing to it on science questions with a passage (0.809 against 0.829).
Version 1 warned that its best score "was designed after looking at this dataset,
so its margin here is optimistic". It was.

### What actually limits these scores

The finding that replaced it is less cute and more useful. Every score built on
sampling asks one question: *do the samples agree?* A model that is confidently
and consistently wrong passes that test perfectly.

Of the 3,000 passage questions, 940 produced ten identical samples. 28 of those
answers are wrong. Inside that group:

| score | ranking quality on all 3,000 | on the 940 where every sample agreed |
|---|---|---|
| string disagreement | 0.730 | **0.500** — chance, by construction |
| semantic entropy | 0.761 | **0.500** — chance, by construction |
| token log-probability | 0.691 | 0.569 |
| asking the model "is this answer right?" and reading P(No) | 0.715 | 0.726 |
| a second model: does the passage entail the answer? | 0.725 | 0.775 |
| a linear probe on the answering model's hidden state | 0.790 | 0.795 |
| **all of them fused** | **0.838** | **0.824** |

(AUROC for detecting its own errors; 0.5 is chance. With 28 errors the right-hand
column is noisy to about ±0.05.) That group is where every strict certificate has
to start, because it is the most confident third of the data — and it is 3.0%
wrong. No amount of calibration data lets a score that cannot see inside it promise
3%. The signals that can see inside it all look somewhere other than the samples:
at the passage, at the model's own second opinion, at its activations.

### The score that ships

`fused` is a logistic regression over every signal: the sampling scores, token
log-probabilities, how many samples match the answer actually given, the model's
Yes/No verdict on its own answer, a second model's judgement of whether the
passage supports the answer, and two linear probes on hidden states (one after the
answer, one at the moment the model is about to say Yes or No). It is fitted on
2,000 questions from SQuAD's *training* split — different questions and different
source articles from the 3,000 it is evaluated on. On those it leans most on:

```text
activation_probe +0.39, check_probe +0.23, semantic_entropy +0.20, neg_mean_logprob +0.17,
grounding +0.17, answer_support +0.16, grounding_contradicted +0.14, self_check +0.13
```

| score, at the 5% promise (50 partitions) | AUROC | certificate exists | answers | wrong | refuted |
|---|---|---|---|---|---|
| **`fused`** | 0.838 | 100% | **78.5%** | 3.7% | 0% |
| `check_probe` (hidden state at the self-check) | 0.788 | 100% | 64.3% | 3.4% | 0% |
| `activation_probe` (hidden state after the answer) | 0.792 | 100% | 57.6% | 3.2% | 0% |
| `semantic_entropy` | 0.764 | 90% | 51.0% | 3.4% | 0% |
| `semantic+lexical` (version 1's best) | 0.763 | 74% | 41.8% | 3.5% | 0% |
| `answer_support` | 0.726 | 78% | 32.5% | 3.5% | 0% |
| `lexical_diversity` (string disagreement) | 0.729 | 74% | 30.5% | 3.6% | 0% |
| `neg_mean_logprob` | 0.687 | 88% | 27.1% | 3.2% | 0% |
| `grounding` (second model alone) | 0.725 | 56% | 16.4% | 3.6% | 0% |
| `self_check` (Yes/No alone) | 0.714 | 2% | 1.2% | 6.2% | 0% |
| `verbalized_confidence` | 0.620 | never | — | — | — |

*"Answers" is the expected share of questions answered, counting partitions where
no certificate exists as zero.* All 23 scores are in
`artifacts/squad_open_alpha0.05_fallback_report.json`; `python bench/summarize.py`
prints them.

Two things version 1 expected and could not show now have an answer:

- **A linear probe on the model's activations** was supposed to show the signal
  "was always there" in a single forward pass. With 200 labelled examples it
  reached AUROC 0.665 and almost never certified; I called it "starved, not
  refuted". Fed 2,000, it reaches 0.792 — a better ranking, from one forward
  pass, than any score built on ten samples (the best of those reach 0.77). On this
  model the hypothesis holds.
- **A learned combination of all the scores** certified half as often as string
  matching in version 1. It was being trained on a fifth of the evaluation data
  and searched with a procedure that punishes fine-grained scores (below). Trained
  on separate questions, it is the score that ships.

---

## What a guarantee costs

### 1. A certificate has a minimum data requirement

Even a flawless calibration run pays for its own uncertainty: with zero observed
errors the confidence bound is still `1 − δ^(1/n)`. So there is a hard floor on how
many answered points can certify a target at all, independent of the model:

| target error α | minimum answered calibration points (δ = 0.05) |
|---|---|
| 20% | 14 |
| 10% | 29 |
| 5% | 59 |
| 2% | 149 |
| 1% | **299** |

To promise 1% you need 299 answered calibration points, *and that is only if every
one of them is correct.* `certificate_floor(alpha, delta)` computes this.

### 2. Promising costs coverage that reporting does not

![certified coverage against the risk target, beside the in-sample ceiling](artifacts/squad_open_price.png)

| promise | certificate exists | answers | wrong (held out) | could have answered, with hindsight |
|---|---|---|---|---|
| 2% | 42% | 8.8% | 1.2% | 50.4% |
| 3% | 100% | 39.2% | 1.6% | 70.6% |
| 5% | 100% | 78.5% | 3.7% | 87.9% |
| 7.5% | 100% | 90.9% | 5.7% | 96.6% |
| 10% | 100% | 97.0% | 7.6% | 100% |
| 15% | 100% | 100% | 9.1% | 100% |

The gap between the last two columns is the price of a guarantee. At 5% it is nine
points. At 2% it is most of the answer: the data would have supported answering
half the questions, and a certificate could be issued in fewer than half the
partitions, so on average 9% of questions get an answer. (The held-out halves
happen to be slightly easy: they average 9.2% wrong with everything answered,
against 9.4% for the whole set, which is why the last row is below 9.4%.)

### 3. No search procedure is best for every score

The threshold is found by testing candidates from strict to permissive and stopping
at the first that fails. That stop is what makes the search cost no error budget,
and it has a failure mode: the first candidate is the model's few dozen most
confident answers, and it certifies only if almost none of them is wrong. One
mislabelled answer there ends the search with nothing certified. Coarse scores
dodge this by accident — their first candidate is a large tied block — and
fine-grained ones hit it constantly.

Version 1 kept the single sequence it had committed to in advance, and paid for
it with every fine-grained score. This version ships four
(single sequence, multi-start, a fallback procedure that shares the error budget
between three entry points and hands a passed entry's share on, and plain
Bonferroni) and chose between them **on the 2,000 training questions only**, with
the rule written down first: highest coverage averaged over the 3%, 5%, 7.5% and
10% promises, among searches refuted in no more than 5% of partitions.

| on training questions (`artifacts/method_choice.json`) | mean coverage | worst refuted rate |
|---|---|---|
| **fallback** | **40.4%** | 2% |
| single sequence | 39.3% | 2% |
| multi-start | 37.7% | 0% |
| Bonferroni | 33.5% | 0% |

The margin is thin, and the reason to prefer it shows up afterwards on the
evaluation questions (reported, not used to choose; `python bench/ablations.py`):

| answers at the 5% promise | single sequence | multi-start | **fallback** | Bonferroni |
|---|---|---|---|---|
| `fused` | 78.5% | 76.3% | **78.5%** | 71.0% |
| `check_probe` (fine-grained) | 27.8% | 64.2% | **64.3%** | 57.4% |
| `activation_probe` (fine-grained) | 32.6% | 57.3% | **57.6%** | 50.7% |
| `semantic_entropy` (coarse) | 56.3% | 40.4% | **51.0%** | 13.1% |
| `lexical_diversity` (coarse) | 34.8% | 24.6% | **30.5%** | 10.4% |

The single sequence is best for coarse scores and ruinous for fine-grained ones;
multi-start is the reverse. The fallback is never far from the better of the two.
For the fused score the question barely matters, because its most confident
answers are clean enough to survive any of them.

### 4. An overall promise can hide a subgroup that is served much worse

One global threshold at the 5% promise, measured out of sample on the 7,029 fresh
questions and broken down by question type:

| question type | questions | answered | wrong |
|---|---|---|---|
| **all** | 7,029 | 84.6% | **4.2%**: promise kept |
| what | 3,995 | 84.2% | 4.5% |
| who | 748 | 86.8% | 3.6% |
| when | 477 | 94.0% | 2.1% |
| which | 474 | 86.7% | 4.5% |
| how many | 429 | 90.4% | 3.3% |
| where | 312 | 85.8% | 4.8% |
| **how** | 235 | 66.7% | **6.9%** |
| **why** | 107 | 58.4% | **5.5%** |
| how much | 99 | 89.3% | 4.9% |
| other | 65 | 50.2% | 3.2% |
| **how long** | 43 | 95.8% | **10.0%** |

(Two types with fewer than 40 questions are left out.) Version 2 reported "why"
questions at 17.0% wrong, from 40 of them. On 107 it is 5.5%, which is a better
estimate and not a fix: nothing was done for "why" questions in particular. The
wrapper already refuses four in ten of them, the open-ended types ("how", "why")
still sit above the promise, and the gap widens as the promise loosens:

| one threshold for everything, promise of | "why" answered | "why" wrong | "how" wrong |
|---|---|---|---|
| 5% | 58.4% | 5.5% | 6.9% |
| 7.5% | 80.6% | 13.8% | 9.8% |
| 10% | 89.3% | 17.9% | 12.1% |

The fix that comes with a guarantee is a certificate per group, and it costs data.
With a threshold for each of the thirteen types, only "what", "who" and "when" can
always be certified and the share answered falls from 85% to 59%. I also tried a
split fixed in advance into two groups: "explanation" questions (why, how, other;
407 of them) and everything else. The large group keeps its certificate and
answers 85.2% at 4.0% wrong. The explanation group could not be given a 5%
certificate in any of the 50 partitions, so under that policy all of its
questions are refused. It gets one in 8% of partitions at a 7.5% promise and 18%
at 10%. A per-group promise needs per-group data, and 244 calibration questions
is not enough of it.

Round 4 went and got the data: 3,000 more explanation questions. It was not only
the data. They now have a certificate of their own, at 7.5% and not 5%, which
answers one in six of them
([above](#explanation-questions-a-certificate-and-not-the-one-i-wanted)).

---

## Where the guarantee breaks

The bound assumes deployment traffic looks like the calibration data. I froze a
certificate (≤ 5%) on the fresh passage questions and then fed it the fresh
science questions with no passage:

![trailing error rate before and after the traffic changes](artifacts/fresh/drift_to_sciq_fresh.png)

| | before the shift (2,812 questions) | after the shift (4,000 questions) |
|---|---|---|
| frozen threshold | 2,344 answered, 3.7% wrong | 2,476 answered, **30.4% wrong** |
| adaptive threshold | 2,462 answered, 5.0% wrong | 353 answered, 13.3% wrong |

Six times the promised error rate, and nothing in the mathematics notices. This is
the one number in the project that three versions have not moved: version 1 broke
a 7.5% promise with 30.8%, version 2 broke its 5% promise with 28.9%, and a better
score with more than twice the calibration data breaks it with 30.4%. It cannot
be moved by a better score, because it is not a property of the score: the
certificate says nothing about questions unlike its calibration questions. What
can be changed is how long the system goes on answering after the questions have
changed. Three responses ship here, and none of them repairs the promise:

- `score_drift`, a two-sample test on the uncertainty scores. It needs no labels,
  and here it fires decisively (KS = 0.27, p ≈ 10⁻¹³⁴). It would **miss** a shift
  that leaves the score distribution alone while changing what the scores mean.
- `AdaptiveThreshold`, which tightens after each wrong answer and loosens after
  each right one. It cut the exposure, answering 353 of the 4,000 where the frozen
  threshold answered 2,476, and was still at 9% over its last hundred
  answers. Its guarantee is about the long run, it needs to be told whether each
  answer was right, and neither of those is a short-run promise.
- `Tripwire`, added in the fourth round, which turns the first of these into an
  action: `Abstainer.arm_tripwire` makes `ask` stop answering. It is the only one
  of the three that was tested under rules written first.

### The tripwire

`Tripwire` collects the uncertainty score of every incoming question, answered or
not, in blocks of 50. Each full block is compared with the calibration scores by
the same two-sample test, and a p-value under 0.001 trips it. Once tripped, the
wrapper refuses everything until someone recalibrates. It never needs to be told
which answers were right, so it can run where the certificate runs.

The block size and the alarm level were chosen on version 2's retired questions,
by a rule written down beforehand, and the tripwire was then run once on the
fresh ones ([`artifacts/round4/PROTOCOL.md`](artifacts/round4/PROTOCOL.md), part
C). Fifty random partitions; each stream is the 2,812 held-out passage questions
followed by a different set; counts are means per partition:

| the passage questions turn into | wrong answers after the change, frozen certificate | with the tripwire | it tripped this many questions after the change |
|---|---|---|---|
| science questions, no passage (4,000) | 813 (31.8% of 2,561 answers) | **16** (of 50 answers) | median 88, at most 188 |
| the same kind of question with its passage removed (2,000) | 188 (62.0% of 303 answers) | **3** (of 5 answers) | 38 |
| science questions with a passage (883) | 37 (4.4% of 827 answers): *the promise was holding* | 3 (of 62 answers) | median 88, at most 188 |
| nothing: passage questions throughout | | | tripped anyway in **5 runs of 50** |

(The 30.4% above is the fresh test's single partition; 31.8% is the mean of these
fifty.) On the stream that broke the promise, the wrong answers that get out after
the change fall from 813 to 16. Counted over the whole stream, before and after
the change together, 18.5% of the frozen certificate's answers are wrong and 4.8%
of the guarded system's (6.6% in the worst partition), against a promise of 5%.
That second figure is the flattering one, because it depends on how long the
system ran before the change; the count of wrong answers does not.

What it costs, and what it does not do:

- **False alarms.** On questions that never changed it stopped a working system
  in 5 runs of 50, over 2,812 questions. On the old data used to choose the
  settings it was 1 run of 50, over 1,200: every block is another chance of an
  alarm, so the longer it runs the likelier one becomes. My rule for choosing the
  settings did not account for that.
- **It stops for harmless changes too.** On science questions with a passage the
  frozen certificate was delivering 4.4% against its 5% promise, and the tripwire
  stopped it all the same. It reacts to scores that look different, not to
  answers that are wrong.
- **The answers it lets through are no better.** Between the change and the trip,
  31.9% of the answers given are wrong, as before. There are fifty of them instead
  of two and a half thousand.
- **A change that leaves the scores looking the same goes straight past it**, the
  same blind spot as `score_drift`. A test pins this on synthetic data
  (`tests/test_round4_tools.py`): six answers in ten wrong, scores nearly where
  they were, no trip.
- **The averages include the false alarms.** A system that has already stopped
  lets nothing through, so those 5 partitions count as zero wrong answers after
  the change. Over the 45 that were still running, the mean is 17.6, not 15.9.

## How it works

1. **Generate once.** For each question: one greedy answer (what the system would
   return), ten sampled answers at temperature 1 with no truncation (the
   distribution the scores read), the hidden state at two layers, and a follow-up
   turn asking the model whether its own answer is right, from which only the
   Yes/No probabilities and the hidden state are kept. Questions are decoded
   several at a time, the greedy answer and the samples share one decode loop, and
   all of it streams to an append-only, resumable store, because this is the only
   slow step and everything after it replays from disk.
2. **Score.** Map each question to one number, higher meaning less trustworthy.
   Twenty-five scorers, from free to expensive. The ones that learn are fitted on
   a separate training split and then frozen. Two of them read only the numbers
   a passage lookup reports about itself; for a question that came with its
   passage they have nothing to read and are left out of the fused score.
3. **Certify.** Choose the most permissive threshold whose *selective risk* — the
   error rate among answered questions — is provably ≤ α. This is not plain split
   conformal prediction, which controls coverage over all inputs; selective risk
   conditions on the decision to answer. It uses an exact Clopper–Pearson bound on
   the conditional error rate, over candidates built from the *unlabelled* scores,
   with a search that spends the error budget once however many candidates it
   visits.
4. **Check.** A certificate predicts something falsifiable about held-out data.
   The evaluation questions are split into calibration and test, only test numbers
   are reported, and the split is redrawn 50 times.
5. **Deploy.** `abstain certify` writes the certificate and, beside it, the fitted
   scorer as plain arrays. The certificate records that file's SHA-256 and refuses
   to load against any other scorer, model, sample count or sampling temperature,
   because a threshold is not transferable across any of them. `abstain ask` scores a live question with
   the same code that scored the calibration records.

**Validity is tested, not asserted.** On synthetic data where true selective risk
is known in closed form (difficulty `d ~ U(0,1)`, loss `~ Bernoulli(d)`, score
`= d`, so risk is exactly `λ/2`), violation rates stay under δ for every search
method — with an assertion that at least half the runs certify *something*, because
a method that refuses everything never breaks its promise. On real data, held-out
results were statistically incompatible with a certificate in 0–2% of partitions.

## What was silently wrong

[FAILURES.md](FAILURES.md) lists thirty-eight things that produced plausible
output while being wrong. The ones that changed the results:

- **The grader marked right answers wrong, and they were the confident ones.** I
  read all 110 answers graded wrong in version 1. Twelve were right (`Economists`
  for gold `Economist`) — and of the 19 the model was most confident about, nine.
  A strict certificate is built on exactly those answers.
- **Correct answers were being cut off at twelve words** and graded on the stump.
- The model's own config applied a **repetition penalty that penalised quoting the
  answer from the passage** (version 1; removing it moved accuracy from 80.5% to
  83.9%).
- **Version 1's headline finding did not replicate**, as described above.
- **Version 2's evaluation questions got used up** by my own study of why its
  numbers were weak, which is why this round was measured on new ones.
- **Most of the improvement the fresh test showed was a different sample of
  questions**, not a change I made. Finding that out took four extra analyses
  and is the reason the comparison tables above have four rows instead of two.
- **A limit of the model stood for four rounds as a limit of the system.** With
  its passage taken away the model was wrong on 87.4% of questions, and I wrote
  that down as something a wrapper cannot fix. The paragraphs were on the disk.
  Looking one up, which needs no model at all, was round 5's largest gain and
  could have been version 1's.
- **A grading rule failed the test I had set for it**, and the forecast I made
  for its replacement was too rosy, because I had judged from the answers
  a certificate was most confident about, which is where grading mistakes
  collect.

## Run it

```bash
pip install -e ".[local,search,plots,dev]"
```

`search` is only for looking passages up in English Wikipedia (round 8).

```bash
python bench/generate_all.py --window 8 --pause-at 79 --resume-at 72
```

Generates all twenty-four datasets, 50,741 questions: version 2's seven (9,787
questions, about two hours on a 4 GB laptop GPU at those cautious thermal
settings), the five behind the fresh test (15,412 questions, generated over
three sittings in one evening), round 4's four (10,500 questions, overnight
and unattended), round 5's five (9,042 questions, a night and the day after;
by day the same laptop spends more of each minute cooling than generating) and
round 6's three (6,000 quiz questions, an afternoon and evening: with three
looked-up passages in each prompt the card answered one question every three
seconds).
`--only NAME ...` generates some of them. Resumable,
single-writer, and paused automatically whenever the GPU reaches the temperature
given. The unattended run used stricter settings, `--window 4 --pause-at 75
--resume-at 68 --stop-at 86`, with `python bench/gpu_watchdog.py --limit 84`
started first in a terminal of its own: the guard ends the run if the card will
not cool or cannot be read, and the watchdog ends it if the guard does not.

```bash
python bench/choose_method.py
```

Chooses the threshold search on the training questions (under ten minutes).

```bash
python bench/analyze_all.py --method fallback
```

Every version-2 analysis in this README: scores, certifies and checks over 50
partitions, writes the reports, the figures and the certificate (about a quarter
of an hour; the entailment model's judgements are cached, so a second run needs no
GPU).

```bash
python bench/analyze_fresh.py
```

The fresh test: the twenty steps listed in `artifacts/fresh/PROTOCOL.md`, each
writing one file under `artifacts/fresh/`. A step whose file exists is skipped, so
the run is resumable and a result cannot be quietly redone; `--list` shows the
steps.

```bash
python bench/tripwire.py choose
```

```bash
python bench/tripwire.py run
```

```bash
python bench/analyze_round4.py
```

Round 4, by the rules in `artifacts/round4/PROTOCOL.md`: the tripwire's settings
chosen on retired questions and then run once on fresh streams (each of the two
refuses to run twice), and the round's other parts as steps that write one file
each under `artifacts/round4/`, skipped when the file exists. Neither tripwire
command needs the GPU.

```bash
python bench/grader_audit.py list
```

```bash
python bench/analyze_round5.py
```

Round 5, by the rules in `artifacts/round5/PROTOCOL.md`. The first command lists
every answer on retired questions whose verdict the new grading rule would
change, and draws the ones to be read (`decide`, `second` and `decide-second`
are the rest of that audit; each list is drawn once). The second runs the
round's 48 steps, one file each under `artifacts/round5/`, skipping any whose
question set is still being generated. `--grader clause` on any analysis command
switches the new rule on; without it every command grades as it always has.

```bash
python bench/choose_lookup.py
```

```bash
python bench/analyze_round6.py
```

```bash
python bench/read_labels.py items quiz
```

Round 6, by the rules in `artifacts/round6/PROTOCOL.md`. The first command
chooses how many looked-up passages a quiz question is handed, on training
questions and without running the model. The second runs the round's 36
steps, one file each under `artifacts/round6/`. The third draws the answers to
be read in one of the round's three label readings (`explain`, `mix` or `quiz`):
`show` prints them without the rule's verdict, and `agree` writes the set with
a label changed only where two readers' verdict files both overturn the rule.

```bash
python bench/ablations.py
```

```bash
python bench/summarize.py
```

```bash
python bench/summarize.py artifacts/fresh
```

```bash
python bench/summarize.py artifacts/round4
```

```bash
python bench/summarize.py artifacts/round5
```

```bash
python bench/summarize.py artifacts/round6
```

The one-thing-changed comparisons, and every number quoted here printed straight
from the report files.

```bash
abstain check --calibration artifacts/squad_open.calib.json --store artifacts/squad_open_fresh.jsonl
```

Takes a saved certificate and applies it, unchanged, to labelled questions it has
never seen: how many it answers, how many of those are wrong, and whether that
contradicts the promise.

```bash
abstain replay --store artifacts/squad_open.jsonl --train artifacts/squad_open_train.jsonl --alpha 0.05 --scorer fused
```

Prints the wrapper's decisions on held-out questions one by one. No GPU needed.

```bash
abstain ask --calibration artifacts/fresh/squad_open_fresh.calib.json --context-file bench/demo_passage.txt
```

Omit the questions to be prompted interactively.

```bash
abstain ask --calibration artifacts/round5/squad_lookup_fresh.calib.json --lookup squad
```

No passage: each question is asked with the paragraph a keyword search returns
for it, and the lookup is printed with the answer. `--lookup sciq` goes with
`artifacts/round5/sciq_lookup_fresh.calib.json`, and `--lookup trivia` with
`artifacts/round6/trivia_lookup_fresh.calib.json`: that one searches 438,718
passages cut from the Wikipedia pages that come with TriviaQA's questions (a
230 MB download the first time, and 40 seconds to index) and hands over the best
three. A certificate calibrated on looked-up passages will not run without
`--lookup`, nor the other kind with it.

From Python, the same in a few lines:

```python
import abstain

ai = abstain.load("artifacts/fresh/squad_open_fresh.calib.json")
passage = open("bench/demo_passage.txt", encoding="utf-8").read()
print(ai.ask("When was the telescope launched?", context=passage))  # the answer, or a refusal
print(ai.guarantee)
```

`abstain.load` rebuilds the score the certificate was issued for from the file
saved beside it, checked against the certificate's digest, and loads the model.
It refuses a certificate it cannot serve as asked, such as a looked-up one
without `lookup="squad"`, before loading anything. `abstain ask` is built on it.

```bash
python bench/live_check.py 12
```

Asks the first calibration questions again, live, and prints each stored score
beside the live one: a check that the live path scores a question the way its
record was scored.

## Watching it work

`python office/server.py` serves a small status page at `http://localhost:8765`:
a pixel-art office whose staff are the stages of the project. It reads the work
queue, the stores, the report files and the GPU's temperature every few seconds,
so a long run can be watched from another room. It is a dashboard, not part of
the method. `python office/snapshot.py` writes a self-contained copy of the page
with the current status built in, for publishing somewhere private and reading
away from the machine; the copy says when its reading was taken and never calls
itself live.

`video/abstain_showcase.mp4` is a narrated showcase of about three minutes
twenty, with captions (`.srt` alongside). It is a showcase by design: what the
wrapper does and its best measured results, every number in it taken from the
tables above, and none of the limits. Those are in this file and in
[FAILURES.md](FAILURES.md); the earlier film, which walked through them, is kept
as `artifacts/round4/abstain_showcase_v4.mp4`, with its page and script beside it. It is generated rather than
recorded: the picture is
`video/film.html`, a page whose every animated property is a function of time,
stepped one frame at a time in the Edge browser already on the machine and piped
into ffmpeg. Scene lengths, captions and on-screen reveals are all timed from the
narration's word timings, so editing `video/narration.json` and re-running
re-times the whole film.

```bash
python video/make_voice.py
```

```bash
python video/render.py
```

The first needs `pip install edge-tts` and a network connection (it uses the free
neural voices behind Microsoft Edge's read-aloud feature, and sends the narration
text to that service). The second needs `playwright`, Edge and `ffmpeg`.

## Library use

```python
from abstain import Abstainer
from abstain.entailment import NLIEntailment
from abstain.generators import HFBackend
from abstain.generators.hf import CLOSED_EXAMPLES
from abstain.scorers import Fused, SecondReader, file_digest, fixed_scorer

reader = SecondReader(lambda: NLIEntailment(device="cpu"))   # loaded only if a signal needs it
fitted = "artifacts/fresh/squad_open_fresh.scorer.npz"
scorer = Fused.load(fitted, lambda name: fixed_scorer(name, reader))

backend = HFBackend("models/Qwen2.5-1.5B-Instruct", closed_examples=CLOSED_EXAMPLES)
ab = Abstainer(backend, scorer, k=10, scorer_digest=file_digest(fitted))
ab.load_calibration("artifacts/fresh/squad_open_fresh.calib.json")   # refuses a scorer it was not issued for
print(ab.guarantee)

answer = ab.ask("Who is the telescope named after?", context=passage)
answer.answered, answer.text, answer.score, answer.samples
```

To certify your own data instead: build graded records with
`abstain.pipeline.build_records`, fit `Fused` on a training split, then
`ab.calibrate(records, alpha=0.05, method="fallback")` and
`ab.save_calibration(...)`. The scores that need no training (`semantic_entropy`,
`lexical_diversity` and the rest, by name through `fixed_scorer`) work the same
way without the fitting step, and without access to the model's hidden states.

To have it stop answering when the questions change, hand it the records the
threshold was calibrated on:

```python
ab.calibrate(records, alpha=0.05, method="fallback")
ab.arm_tripwire(records)            # blocks of 50, alarm level 0.001: the settings tested above

answer = ab.ask(question, context=passage)
answer.stopped                      # True once it has tripped: refused whatever its score
ab.tripwire.reset()                 # after recalibrating, not instead of it
```

The `abstain ask` command does not arm it: a saved certificate carries its
threshold, not the calibration scores a tripwire compares against.

To have it find the passage itself, give it something to look in:

```python
from abstain.retrieval import Paragraphs

ab = Abstainer(backend, scorer, k=10, scorer_digest=file_digest(fitted), lookup=Paragraphs(paragraphs, titles))
ab.load_calibration(certificate)    # must have been calibrated on looked-up passages; the other kind is refused
answer = ab.ask(question)           # no passage handed over
answer.lookup.title, answer.lookup.score, answer.lookup.runner_up
```

`Paragraphs` is a plain keyword index (BM25) over whatever paragraphs it is
given. A certificate records whether its calibration questions had their
passages handed over or looked up, and each kind refuses to load into the other
kind of wrapper: a looked-up passage is sometimes the wrong one, and a threshold
that never saw that promises nothing about it. From the command line it is
`abstain ask --lookup squad` (or `sciq`), for the two bodies of paragraphs this
project has.

## Layout

| path | what it is |
|---|---|
| `src/abstain/conformal/selective.py` | the risk bound, the four threshold searches, `certificate_floor` |
| `src/abstain/conformal/grouped.py`, `drift.py` | per-group certificates; drift detection, the tripwire and the adaptive threshold |
| `src/abstain/entailment.py` | clustering answers by meaning, and the on-disk cluster cache |
| `src/abstain/scorers/` | the twenty-five uncertainty scores: `signals.py` (self-check, second reader, answer support), `probe.py`, `fused.py` (the learned combination and its file format) |
| `src/abstain/generators/hf.py` | the model backend: batched decoding, true token log-probabilities, hidden states, memory budgeting |
| `src/abstain/pipeline.py`, `abstainer.py` | building records; the wrapper that answers or refuses |
| `src/abstain/retrieval.py` | looking a passage up: a BM25 index over paragraphs, the three bodies of text used here, and cutting whole pages into passages |
| `src/abstain/experiment.py` | split, certify, check, repeated partitions |
| `src/abstain/eval/` | grading (the frozen rule, round 5's optional one, and a label a reader has checked, which wins over both), risk–coverage metrics, figures |
| `src/abstain/records.py`, `thermal.py` | the resumable single-writer store; the GPU temperature guard |
| `bench/` | generation, method choice, the version-2 analysis, the fresh test (`analyze_fresh.py`, with its extra looks in `explore_fresh.py`), round 4 (`tripwire.py`, `analyze_round4.py`), round 5 (`grader_audit.py`, `analyze_round5.py`, with what was tried on retired questions first in `explore_round5.py`; `live_check.py` and `lookup_gap.py` for the live lookup demo and its six questions, `demo_lookup_questions.txt`), round 6 (`choose_lookup.py`, `analyze_round6.py`, `read_labels.py`, `two_routes.py`, `calibration_share.py`, `confirm_strict.py`, and the twelve questions asked live, `demo_quiz_questions.txt`), ablations, the number summary |
| `bench/gpu_watchdog.py`, `quietly.py` | a separate process that ends this project's GPU jobs if the card stays hot; a wrapper that runs a script on one thread at low priority with the card hidden |
| `artifacts/fresh/` | the fresh test: its protocol, every report, the certificate that ships |
| `artifacts/round4/` | round 4: its protocol with dated outcomes, the tripwire's choice and run, every report |
| `artifacts/round5/` | round 5: its protocol with dated outcomes, the grading audit with every answer read and the verdict on it, every report |
| `artifacts/round6/` | round 6: its protocol with dated outcomes, the three label readings (what was read, and each reader's verdict and reason for every answer), every report |
| `tests/` | 723 tests that need no model (about ten minutes), 22 that run against the real one on a graphics card |
| `office/`, `video/`, `docs/` | the status page; the showcase film; the walkthrough page (`docs/explainer.html`) |

## What this does not show

- **One small model, one entailment judge, short answers, three source datasets.**
  Nothing here says how the fused score behaves on long free-form answers or on a
  model twenty times the size.
- **The fresh questions may be a kind sample.** Version 2's 3,000 questions and
  the fresh 7,029 come from the same shuffle of the same dataset, and the score's
  most confident answers were wrong two to three times as often in the first as in
  the second (1.33% against 0.47% among the most confident 30%). The table at the
  top is the fresh set's; how much of it would survive a third sample is not
  something two samples can say.
- **The best score needs things a hosted API will not give you**: the model's
  hidden states, and a few thousand labelled questions like the ones it will be
  asked. Without them the fallback is semantic entropy, which on the fresh
  questions answered 72.0% at the 5% promise rather than 84.6%.
- **Most refusals are of answers that were right.** At the 5% promise the wrapper
  refuses about 15 questions in a hundred, and about nine of those fifteen would
  have been answered correctly.
- **"Wrong" means wrong according to my grader.** I read a random 70 of the 419
  answers it accepted without an exact match: 66 were plainly right and 3 or 4
  were arguable (`climate change` for `climate change in addition to
  deforestation`). I also read the 45 answers graded wrong that the certificate
  was most confident about: 6 were plainly right (`9` for `9th`) and about 7 more
  arguable. The two errors pull in opposite directions and are of similar size. I
  did not change the grader after seeing either, because adjusting labels on the
  questions a result is reported on is how a number stops meaning anything.
- **The partitions are not independent trials.** Fifty splits of the same 7,029
  questions measure sensitivity to the split, not a fresh sample of the world.
  The one result here that is a fresh sample is version 2's certificate meeting
  7,029 new questions, and that is a single trial.
- **Part of what the score learns from is noisier than what it is tested on.**
  SQuAD's training split has one reference answer per question; 15.2% of answers
  there are graded wrong against 9.4% on version 2's evaluation questions. Two
  fifths of the fused score's training data is still that.
- **Three datasets, all of one shape.** Round 4 added a third, TriviaQA, because
  the first two were encyclopedia articles and a science quiz. Every question in
  all three is a short factual one with a reference answer to grade against.
- **This round did not make the score much better at telling right from wrong.**
  Refitting it moved its ranking quality from 0.868 to 0.881 on the fresh passage
  questions and from 0.843 to 0.847 on the science ones. What improved is how much
  of its allowed error a certificate can use, and that came from more calibration
  data. More data is a real way to get a better product. It is not a better idea.
- **A model that does not know cannot be made to; it can be given something to
  read.** With the passage removed the model is right on 252 questions of 2,000,
  and for four rounds this bullet ended there. Round 5 looked the passage up
  instead and a 5% promise answers 43.1% of the same questions
  ([above](#the-passage-taken-away-looking-one-up), and
  [FAILURES.md](FAILURES.md) on why it took five rounds). Round 5 ended this
  bullet by saying it still stood for general knowledge, "where this machine
  has nothing to look in". Round 6 looked in the Wikipedia pages that come with
  the quiz questions, and a 20% promise answers 76.4% of them where it
  answered 26.1% ([above](#quiz-questions-an-encyclopedia-to-look-in)). What
  stands is narrower: where the text found does not hold the answer, the model
  is wrong 80.7% of the time, worse than the 71.4% it manages on
  those questions from memory.
- **The lookup was measured where a lookup is easiest.** Every question it was
  tried on was written by someone looking at one of the paragraphs being
  searched, the library is 20,958 paragraphs (12,241 for science), and the right
  answer is always somewhere in it. None of that is true of a question a
  stranger types.
  The keyword search is also the simplest thing that could work, chosen because
  it needs nothing this laptop lacks. A better retriever would raise the share
  answered. The measured figures say what this one does on these questions, and
  the one time it was tried on six questions in my own words it answered none
  of them.
  Round 6's quiz questions were written by quiz setters who never saw the
  passages, and twelve questions in my own words were all answered, which
  removes the first of those objections. The last one stands in a new form: the
  10,033 pages searched were gathered for these questions, so the answer is
  still nearly always somewhere in the library. A library nobody prepared has
  not been tried.
- **One score for every kind costs the kinds something.** With the science
  questions looked up, one 5% promise over the mix answers 78.0% where it
  answered 65.6%, and inside it the looked-up answers are 6.8% wrong, the
  general questions with a passage are answered less than before, and a 2%
  promise does worse than round 4's. With the quiz questions added
  (13,414 questions) one 5% promise answers 68.1%, and inside it the
  quiz answers are 5.2% wrong and the passage-removed ones 7.0%.
- **A strict promise needs data the setting may not have.** Science questions
  with a passage: 883 existed that nothing had touched, 529 of them for
  calibration. A 5% certificate could always be issued. A 3% certificate could be
  issued in 8 partitions of 50 and a 2% certificate in none, although someone who
  already knew the wrong answers could have answered 80% of the questions at 2%.
  That gap is not the score's; it is the size of the calibration set. Round 4
  generated 4,000 more and both promises can now always be made. With the same
  529 calibration questions drawn from the new set it is 35 partitions of 50,
  not 8: how a small calibration set fares depends on which questions are in it.
- **Explanation questions are not solved.** Under the grading every other
  number here uses, a 5% promise about "how", "why" and "other" questions can be
  made in 22 partitions of 50 and answers 3.3%. Round 5 measured how much of
  that is the grader: with a rule that accepts an answer found inside a
  clause-long reference, checked by reading before it was used, the promise can
  be made in 49 of 50 and answers 8.2%. Eleven questions in twelve are still
  refused, and the model is wrong on about a third of them however they are
  graded.
  Round 6 read the answer key where the score is most sure, with two readers:
  with the 49 labels they agree on the promise can always be made and answers
  36.3%. That is the certificate no longer being charged for the grader's
  mistakes; the answers are the same answers, the model is still wrong on
  29.3% of them, and nearly two questions in three are still refused.
- **Round 6's two largest gains rest on labels that two readers changed.**
  49 labels for the explanation questions and 49 for the mixed set, each changed
  only where two readings agreed the rule had failed a plainly right answer.
  Both readers are the same language model working to one written standard: I,
  who built the system, and a separate agent shown nothing but the list. For the
  explanation questions there is one test the reading has no hand in, 407
  outside questions with untouched labels, where the certificate answered
  162 and 4 were wrong: that fits a 5% promise and is too few answers to
  prove one. For the mixed set and for quiz questions there is no such test.
  On quiz questions the same reading changed five labels in 2,500, and those
  five decide whether a 3% promise can be made at all (28.7% answered
  with them, a certificate in 22 partitions of 50 without). Every such number
  is printed beside the rule's, and anyone whose grader is the rule should read
  the rule's column.
- **The new grading rule is one reader's.** I read 190 of the answers it newly
  accepts. Its first version failed the test I had set for it and was dropped;
  the second passed with 2 plainly wrong in 90 and 8 arguable. It errs in the
  direction that flatters, so it is optional, it is off by default, no number
  from rounds 1 to 4 was regraded, and each explanation result is given both
  ways.
- **The tripwire is an alarm, not a guarantee.** Its settings were chosen on old
  questions and it was run once on new ones. It stopped a working system in 5
  runs of 50 over 2,812 unchanged questions, and a longer run gives it more
  chances. It reacts to scores that look different, so it trips on harmless
  changes and is blind to a harmful one that leaves the scores alone. The
  answers given before it trips are not protected at all.
- **Looks.** Version 2's 3,000 questions were analysed once without the
  entailment signals before its reported analysis. The fresh test's planned steps
  ran once each, in three sittings rather than the one that was planned (each
  group of steps as soon as its questions existed), and the extra runs that
  separate its causes were added after its results were seen. They are labelled,
  and listed with their dates in the protocol file's last section. Round 4's
  steps ran once each. Two of its parts and one control were added after it had
  begun, each written into its protocol, with what I expected, before it ran;
  and two of its reports had a wrong label corrected in place, which is logged
  there too. Round 5's steps ran once each. Two of its parts were added after it
  had begun, in the same way. The size of one of its question sets was cut for
  heat and restored forty minutes later, both before any answer in the set
  existed ([FAILURES.md](FAILURES.md), 33). And several of the expectations I
  wrote down for it were wrong, in both directions; they are in its protocol
  beside what happened. Round 6's steps ran once each. Four of its parts were
  added after it had begun: three knowing other parts' results, which is
  weaker evidence and is marked wherever it is used, and one (the quiz answer
  key) before any quiz result existed. One analysis was started on the wrong
  processor and stopped before it wrote anything
  ([FAILURES.md](FAILURES.md), 38). Every expectation I wrote for the quiz
  questions was too low. The last two parts, asking both ways, were added after
  the round had been reported once, ran once each for three kinds, and made the
  strictest promises worse; they are reported and not used.
  The very last part reran three analyses with more of the questions
  calibrating; it was thought of after every result was seen, its test splits
  are a fifth and a tenth of each set, and the registered 60% numbers remain
  the ones to quote.
  Its one test on unseen questions confirmed how much a 3% quiz certificate
  answers and did not confirm that it keeps 3% (13 wrong among 321).
- **Cost.** Every answer costs eleven generations, two follow-up passes and a
  second model's opinion. That buys the guarantee; it is not free.

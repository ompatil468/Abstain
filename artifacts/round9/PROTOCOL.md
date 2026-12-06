# Round 9: a stronger model that still fits

Written 2026-10-27, at 08:15, before the model it tests has finished downloading. The plan it
belongs to is `ROADMAP.md` (week 3). The owner agreed at about 08:05 to download
Qwen2.5-3B-Instruct (5.76 GiB, its own licence: Qwen Research, for research use) and to install
`bitsandbytes` for 4-bit weights. One candidate model, not the two or three the roadmap allowed:
the disk has room for one.

## Why

Round 8 found that a general library hands the model the wrong passage for most SQuAD and science
questions, and that the shipped 1.5B model then answers wrongly two times in three. A larger model
may read a passage better and know more without one. On a 4 GB card a 3B model fits only with its
weights stored in 4 bits, and every one of abstain's ten samples then costs more time. Round 9 asks
whether the trade is worth it, on a small pilot first.

## The pilot (registered now, before it runs)

`bench/round9_pilot.py`, once per model. The same 300 training questions, the first 100 of
`squad_open_train` (passage given), `sciq_open_train` (science, passage given) and
`trivia_enwiki_train` (quiz, passage looked up in Wikipedia by part D's way), each handed the
passage it was answered from before. Answered by Qwen2.5-1.5B-Instruct in half precision (as
shipped) and by Qwen2.5-3B-Instruct with 4-bit NF4 weights computed in half precision: the same
prompts, ten samples at temperature 1, both self-checks, activations; one model per process, one
after the other, the GPU's only job, under the strict guard (window 4, pause 75, resume 68,
stop 86) with the watchdog at 84 C. Then `compare`, once.

**Measured, per model:** the share of wrong answers (the same grader), overall and per store;
seconds a question of model time (wall time minus the guard's cooling pauses); the peak GPU
temperature; peak memory; the area under the ROC curve of two signals that need no second model
(the plain self-check and the answer's mean log-probability). As a check, the 1.5B model should give
the stored answer for nearly every question (it is the same model on the same prompts).

**The rule, fixed now.** The 3B model goes on to week 4 only if, on the 300 questions:
1. it is wrong at least 5 points less often than the 1.5B model, with an exact McNemar test on the
   questions only one of them got right at p < 0.05;
2. it takes at most 2.5 times as long a question;
3. its peak temperature under the guard is at most 78 C, and it never ran out of memory.

If it fails 2 or 3 but passes 1, it is noted as a candidate for a second opinion on the questions
the small model refuses, a later step; it does not enter week 4's proof.

**What I expect.** Wrong: 1.5B about 25% on these 300 (passage questions near 15 to 20%, quiz
questions from Wikipedia near 35%); 3B 6 to 10 points lower, more on the quiz kind. Time: 1.8 to
2.5 times as long (twice the parameters, and 4-bit weights are unpacked on every pass). Peak
temperature 76 to 78 C, as with the 1.5B model. So: passes 1, near the edge on 2.

## The pilot: outcome (2026-10-27, 08:59)

Run once (`artifacts/round9/pilot.out`; `pilot_1.5b.json`, `pilot_3b.json`; `compare` ->
`pilot.json`). 300 answers each, none failed, no run out of memory. The check held: the 1.5B model
gave the stored answer for all 300 questions.

| on the same 300 training questions | Qwen2.5-1.5B, half precision | Qwen2.5-3B, 4-bit |
|---|---|---|
| wrong, all | **18.7%** | **19.3%** |
| wrong: SQuAD, passage given / science, passage given / quiz, looked up in Wikipedia | 12 / 8 / 36% | 11 / 10 / 37% |
| model seconds a question (cooling pauses left out) | 0.68 | 1.06 (1.55 times) |
| peak temperature under the guard; cooling pauses | 80 C; 46 | 82 C; 73 |
| weights on the card; peak memory | 2.88 GB; 3.12 GB | 1.87 GB; 2.40 GB |
| ROC area: plain self-check / mean log-probability | 0.803 / 0.701 | 0.806 / 0.727 |

The 26 questions only one model got right split 12 (only the 3B) to 14 (only the 1.5B); exact
McNemar p = 0.85.

**By the rule, the 3B model does not go on to week 4.** It fails condition 1 (it is wrong 0.7
points *more* often, not 5 points less) and condition 3 (peak 82 C against at most 78), and passes
condition 2 (1.55 times as long, against at most 2.5). Because it fails condition 1, it is not kept
as a second opinion either. Week 4 is answered by the shipped 1.5B model.

The disagreements were read for a fault in the 3B run (an answer format the grader cannot read),
and there is none: the answers are as short (16 characters on average, against 15) and the
differences are differences of content ("trams" for "trolley", "maiko" for "geisha", "1st" for
"25th"); the grader's strictness cuts both ways ("gases" counted wrong for "gas", "Fox" right for
"Emilia Fox").

**My expectations.** Wrong on almost every count. The 1.5B model was wrong on 18.7%, not about
25%: passage questions 12% and 8% where I said 15 to 20%; only the quiz questions (36%, I said near
35%) were right. The 3B model was not 6 to 10 points better; on these questions it is no better
at all. It took 1.55 times as long, not 1.8 to 2.5. Both ran hotter than I said (80 and 82 C, not
76 to 78): the guard checks the card every 4 questions, and a 4-question window overshoots by
5 to 7 degrees, so condition 3 as written was one the 1.5B model would have failed too. It is not
the condition that decides, since condition 1 fails on its own.

**What it says.** On questions that come with a passage, the 1.5B model already reads well (8 to
12% wrong), and doubling the parameters at 4 bits buys nothing measurable in 300 questions; on
quiz questions, more than a third are wrong for both, which is where the passage, not the reader,
is the limit (round 8 part E: the text handed over holds an answer for 76.5% of the 1,000 quiz training questions these 100 come from). So the next gain is in what the
model is handed, not in a bigger model that fits this card. The one thing the 3B model does better
is fit: 0.7 GB less on the card, which is no use while it is slower and no more accurate.

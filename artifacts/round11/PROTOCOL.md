# Round 11: a second model, through the door anyone else would use

Written 2026-11-01, at 13:23, before any answer from this model through this path exists. Every
number abstain has published is about one model, Qwen2.5-1.5B, loaded in-process with full access
to its activations. Round 11 asks whether the method holds for a different model reached the way a
stranger would reach theirs: `abstain setup`, over HTTP, with no access to activations. The owner
decided on 2026-11-01 that the repository goes public only after this test.

## What this test can and cannot show

- **The model** is Qwen2.5-3B-Instruct in 4 bits, already on disk. It is a different model of
  the same family, and round 9 found it no more accurate than the 1.5B on 300 questions (19.3% wrong
  against 18.7%). Round 9's pilot also put the first 100 of `squad_open_train` through it; that
  overlaps this round's fitting questions and no question it is checked on.
- **The server** is `bench/serve_openai.py`, our own thin server over the local backend. So this
  drives real generation over real HTTP through the public connector, and says nothing about how
  Ollama, vLLM, LM Studio or a hosted service behave. Claude and other hosted models are not
  tested here: that needs the owner's key and money.
- **A pass** means one more model, on these two kinds of question. It does not prove "any model".
  What it can do is find a failure: a promise that works for the 1.5B and breaks for another.

## The questions

The same questions as the stored 1.5B answers, in the same order, so the two models compare directly.
`abstain setup` picks fitting and calibration questions as it does for anyone (`--questions 2000`).

| kind | fit the score | calibrate | checked on, after the certificate is frozen |
|---|---|---|---|
| passage | `squad_open_train`, first 500 | `squad_open`, first 1,500 | `squad_open_fresh`, first 1,500 |
| memory | `trivia_train`, first 500 | `trivia_fresh`, first 1,500 | `trivia_fresh`, positions 1,500 to 2,499 |

6,500 questions in all. The checking questions share the calibration questions' source and split
(SQuAD validation; TriviaQA validation), so their answer keys match. Round 10 showed a promise does
not transfer to another answer key; that is not retested here. `bench/round11_second_model.py`
refuses to go on if any checking question, by id or normalised text, is also a fitting or
calibration question.

## How the answers are made

`abstain setup --provider openai --base-url http://127.0.0.1:8765/v1 --model Qwen2.5-3B-Instruct`,
for each kind, with defaults apart from one request at a time and a longer timeout. Ten samples at
temperature 1, greedy answer, both self-checks read from the reported probabilities, no activations.
The certificates for promises of 5, 10 and 20% are written **before any checking question is asked**.
Only then does the script generate the checking stores through the same connector.

The server runs under the strict guard (pause 75, resume 68, stop 86) with `bench/gpu_watchdog.py
--limit 84`, as the card's only job, charger in and the laptop kept awake. Entailment judgements run on the
processor on four threads. A stopped run resumes; finished answers are kept.

## The views (`bench/round11_second_model.py analyze`, run once)

| view | what it is |
|---|---|
| `3b_probabilities` | the stores as generated. **The primary view.** |
| `3b_text` | the same answers with every probability removed and each self-check replaced by 3 draws from its reported probabilities (seed fixed): what a text-only model gives, derived rather than asked, as in `check_samples.json` |
| `1.5b_probabilities`, `1.5b_text` | the stored 1.5B answers to the same questions, cut down the same way, for comparison |

Every view: score fitted on the 500 fitting questions and certificate on the 1,500 calibration
questions, through `cli.cmd_certify`, with the same fused score and fallback search.

**Measured on each view and kind.**

1. **The certificate as a person gets it.** `abstain check` on the unseen questions: answered, wrong,
   95% upper bound, exact binomial p, verdict, answer key comparison. A certificate that could not be
   issued is reported as that.
2. **Over 50 partitions** of calibration + unseen questions pooled (60% calibrating, delta 0.05, seed
   0, fallback search; score frozen on the fitting questions), at promises of 2, 3, 5, 10 and 20%: mean
   share answered, share wrong among shown answers, how often a certificate exists, how often refuted.
3. Wrong if everything were answered, and ROC area on the unseen questions.

**Refuted** means what it has always meant: above the promise, with an exact binomial p < 0.05.

**A promise counts as broken** for a view and kind if its certificate is refuted on the unseen
questions, or it is refuted in more than 5 of 50 partitions. Up to 6 certificates are checked once
each at p < 0.05 with no correction, so one refutation among them could be chance; it is still
reported as a failure and looked into, not explained away.

**The test server is also checked with `--no-logprobs`:** 30 training questions through the real
text-only path, and `abstain ask` once through a real certificate. This shows the code runs. It is
not a measurement.

## What I expect

From `check_samples.json` and the earlier exploratory runs (1.5B, more fitting questions), with
fewer questions here. Round 9 says the two models should be about equally accurate.

| | wrong if all | ROC | 5% | 10% | 20% |
|---|---|---|---|---|---|
| passage, `3b_probabilities` | 8 to 12% | 0.78 to 0.88 | 45 to 85% | 90 to 100% | 100% |
| passage, `3b_text` | same | 0.76 to 0.85 | 30 to 75% | 85 to 100% | 100% |
| memory, `3b_probabilities` | 58 to 66% | 0.75 to 0.85 | 0 to 3% | 0 to 8% | 3 to 25% |
| memory, `3b_text` | same | 0.72 to 0.82 | 0% | 0 to 3% | 0 to 15% |

(Shares answered, over 50 partitions.) I expect no promise broken in any view; the text view to answer
less than the probability view at each promise; the 3B and 1.5B within 8 points of each other at each
promise in the same view; and on memory questions no certificate at 5%, and perhaps none at 10%.

**What would count against abstain, written now so it cannot be explained away later:** any promise
broken in `3b_probabilities` or `3b_text`, or a certificate that does not survive being reloaded by
`abstain.load` from its connector record. Answering few questions on memory is not a failure of
the promise, but it will be said plainly: for a weak model on hard questions, the honest result
is mostly refusal.

Whatever comes out is written below this line, and the owner's condition for going public is that
the test has run and been reported, not that it came out well.

## Outcome

Written 2026-11-02 from `report.json` and `reload_check.json`.

**No promise was broken in any of the four views, and every certificate survived reloading.** Nothing written above as counting against abstain happened. All 9 certificates issued for the 3B held on the unseen questions. Across the 50 partitions the most refutations for any promise was 2 (`3b_text`, passage, 5%), against the limit of 5.

| view, kind | wrong if all | ROC | promise | answered (unseen) | wrong among those | 95% upper | partitions: answered, wrong, refuted |
|---|---|---|---|---|---|---|---|
| `3b_probabilities`, passage | 9.0% | 0.825 | 5% | 1168 of 1500 (77.9%) | 48 (4.1%) | 5.2% | 75.6%, 3.8%, 1 |
| | | | 10% | 1441 (96.1%) | 96 (6.7%) | 7.8% | 97.2%, 7.6%, 0 |
| | | | 20% | 1497 (99.8%) | 133 (8.9%) | 10.2% | 99.9%, 9.2%, 0 |
| `3b_probabilities`, memory | 59.5% | 0.893 | 5% | no certificate | | | 0%, certified in 0 of 50 |
| | | | 10% | no certificate | | | 9.4%, 6.4%, 0, certified in 28 of 50 |
| | | | 20% | 280 of 1000 (28.0%) | 33 (11.8%) | 15.4% | 33.1%, 16.0%, 0 |
| `3b_text`, passage | 9.0% | 0.812 | 5% | 1055 (70.3%) | 39 (3.7%) | 4.8% | 73.5%, 3.8%, 2 |
| | | | 10% | 1470 (98.0%) | 116 (7.9%) | 9.2% | 98.5%, 8.4%, 0 |
| | | | 20% | 1497 (99.8%) | 134 (9.0%) | 10.3% | 99.9%, 9.2%, 0 |
| `3b_text`, memory | 59.5% | 0.882 | 5% | no certificate | | | 0%, certified in 0 of 50 |
| | | | 10% | 162 (16.2%) | 8 (4.9%) | 8.7% | 14.0%, 6.6%, 0, certified in 41 of 50 |
| | | | 20% | 265 (26.5%) | 31 (11.7%) | 15.5% | 29.4%, 15.0%, 0 |

On memory questions the 20% certificate of the primary view blocked 94% of wrong answers and kept 61% of right ones. That still means it refused 72% of all questions: for a weak model on hard questions the honest result is mostly refusal.

**Where my expectations were wrong.**

- Held: no promise broken; wrong if all and passage values in range; no memory certificate at 5%.
- Memory ROC came out above my ranges (0.893 against 0.75 to 0.85, 0.882 against 0.72 to 0.82).
- Memory answered more than I expected: 9.4% at 10% and 33.1% at 20% (expected 0 to 8, 3 to 25); text 14.0% and 29.4% (expected 0 to 3, 0 to 15).
- The text view did not always answer less than the probability view: at 10% it answered more, on passage (98.5 against 97.2) and memory (14.0 against 9.4). At 10% on memory, text was certified in 41 of 50 partitions and probabilities in 28.
- The 3B and 1.5B were not within 8 points on memory: 33.1 against 24.6 at 20%; text 29.4 against 14.0 at 20% and 14.0 against 0 at 10%. On passage they were.

**What this does not show.**

- One more model of the same family, on two kinds of short-answer question, behind our own thin server. Not "any model", and nothing about Ollama, vLLM, LM Studio, Claude or any hosted service.
- The text-only numbers are derived from stored answers, as written above. The real text-only path ran on 30 questions and shows only that the code runs; no certificate was issued through it, and the derived text certificates have no connector record, so they were not reload-tested.
- The reload check is 8 questions through the 4 connector certificates: the code path works, and the scores match the certificate's rule. It measures nothing. One answer in it was wrong: the passage does not say who proposed the telescope, and "Edwin Hubble" was shown under the 10% and 20% promises and refused under 5%.
- Nothing about coding or long outputs.

## Log

- **2026-11-01, 13:27, before any answer.** The server listens on port 8791, not 8765 as written above: the office page uses 8765. Nothing else changes.

- **2026-11-01, 13:44, 77 fitting answers in, no calibration or unseen question asked.** One request at a time ran at 0.08 questions a second, about 22 hours for the test. The server now decodes requests that arrive together, up to four questions at a time (the window round 9 and round 10 used on this card), and the connector sends four at a time. Same model, prompts, limits and heat guard. The 77 answers are kept. My earlier estimate to the owner, 9 hours, was taken from the first five questions and was wrong. Ten samples drawn in a shared pass are seeded per question, so a question's samples may differ from what one-at-a-time would have drawn; that makes no difference to what the test measures.

- **2026-11-01, about 16:15, 1,796 answers in, no unseen question asked.** The heat guard paused one batch for its full 10 minutes and the card stayed at 71 C, above the 68 C it waits for, so the server answered 503 and the connector asked again, as designed. No answer was lost or changed, and no question failed. A reading at 16:24 showed a browser on this machine using the card at 7 to 27 percent, with video decoding, while the model was between batches. That is the likely reason it did not cool, but it was not measured during the pause itself.

- **2026-11-01, 18:17, 2,005 answers in, no unseen question asked.** The laptop restarted uncleanly at 17:08 (Kernel-Power 41, bugcheck 0, not during sleep, no power button), ending the server and the run; the last watchdog reading, 17:05, was 68 C, peak 81 C. Cause not established. The system log shows the charger connection changing four times in 11 seconds at 16:27 and no charger at the restart; it was plugged back in at 17:57. The calibration certificates were written at 16:50, before the restart, and are untouched. Stored answers checked: last lines whole, no zeroed files among those changed. Only artifacts/watchdog.status.json was zeroed, which the watchdog rewrites. The run resumes from what is stored, with the same model, settings and guards.

- **2026-11-01, 18:22, no unseen question asked.** The first client after the restart ran about three minutes without the four-thread limit and without hiding the card from the client, by my mistake; it was stopped and started again with both (the entailment judgements were already on the processor). Stored answers were kept. Resuming re-issues the certificates: the three passage certificates were rewritten at 18:20 from the same answers. The 5% one matches the values read before the restart (threshold, bound, 1,161 answered, 42 wrong, scorer hash); the 10% and 20% were not read beforehand, but use the same scorer hash and answers. Checksums are in artifacts/round11/certificates_passage_1826.sha256, so any later rewrite can be compared before the unseen questions are scored.

- **2026-11-01, 19:00, 2,437 answers in, no unseen question asked.** The laptop restarted uncleanly again, booting at 18:52, charger connected throughout this time, so the earlier charger reading does not explain it on its own. Last watchdog reading 18:47: 68 C, peak 77 C since the restart. No crash dump, no hardware or driver error in the system log, no sleep and no button press. Stored answers checked whole. The run resumes with the same model, settings and heat guard. Two changes that do not touch what is measured: the client now uses two threads instead of four, to lower the machine's total heat, and bench/black_box.py records temperature, power, load, memory and charger state to artifacts/black_box.csv every 5 seconds. A further unclean restart stops the run until the owner decides.

- **2026-11-01, about 20:46, 4,000 answers in, no unseen question asked.** With two threads the entailment step for the memory certificates would have run until about 22:35 with the card idle, so the client was stopped just after a save and started again with four threads, the setting the passage certificates used. Stored answers and judgements were kept, and certificates are issued again from them on resuming.

- **2026-11-02, 08:05, all 6,500 answers stored at 00:32, analysis partly done.** bench/black_box.py shows the charger disconnected at 23:51 and not returning, after brief drops at 19:55 and 23:33. The battery fell from 100% to 3% by 00:47 and the laptop lost power during the analysis, booting at 07:58. No answer was affected. The analysis resumes on the processor from the reports already written.

- **2026-11-02, 11:20, final checks.** They started at 08:41. At 08:42:34 free memory read 11 MB as the model loaded, and Claude Code stopped the background shell. I stopped the server, keep-awake, watchdog and reload check by hand (last watchdog status 08:42:39) and told the owner the checks had not run and that only the recorder was left. That was wrong: I had not stopped the script itself, and it carried on without being asked. I found this at 11:16 in final_checks.out. The reload check ended at 08:43:00 with exit 127 and wrote nothing; the cause is not established, and it is still to be done. The text-only check ran 08:43 to 08:50: 30 questions, 0 failed, 121 calls, no probabilities. `abstain setup --provider hf` ran 08:50 to 08:57, exit 0, on 200 questions (50 fitting, 150 calibrating): no certificate at 5%, 86.7% answered at 10%, 100% at 20%. These two steps ran with no watchdog and no keep-awake. The card peaked at 86 C by the guard's log and 85 C in the 5-second recording, with 7 readings at 84 C or above between 08:52:16 and 08:55:29. That is the guard's stop limit, not above it; the watchdog's 84 C rule was not in force. No unclean restart followed. Both results are kept, since each only shows the code path runs and neither is a measurement. In the hf setup the ensemble scorer could not be fitted (CUDA out of memory: the entailment judge shared the 4 GB card with the model), so these certificates use the other scorers. That is a defect for anyone on a small card, and it is to be fixed before publishing.

- **2026-11-02, 12:14, reload check.** The owner asked me to close Opera, which I took as the go-ahead. Run with the watchdog and keep-awake on, card peak 68 C, lowest free memory 962 MB. All 4 connector certificates reloaded through `abstain.load` and asked the real model 8 questions: artifacts/round11/reload_check.json.

- **2026-11-02, about 12:40, two defects found while tracing the hf setup above.** (1) Round 11's own connector path was missing three passage signals. `passage_of` could not read a connector's stored prompt, which is JSON with escaped line breaks, so `grounding`, `grounding_contradicted` and `not_in_passage` were empty and `Fused` left them out without saying so. Every 3B passage certificate has 12 signals where the stored 1.5B answers have 15. The promises are unaffected, since the score is frozen and calibrated as it is, and the Outcome above stands as what the registered test measured. But the 3B and 1.5B passage comparison was not like for like, which nobody could have seen from the protocol: I found it by comparing the weights. (2) In the hf setup the same silent leaving-out dropped entailment signals when the card ran out of memory, because `Fused` only treated Python's `MemoryError` as a shortage, not torch's. Both are fixed: `passage_of` reads the conversation, `Fused` raises on torch's error too, and setup unloads a local model before certifying. `bench/round11_after_fix.py` scores the same stored 3B passage answers with the signals present, into artifacts/round11/after_fix/. Those unseen questions have been looked at once already, so this is a second look, not a registered result.

- **2026-11-02, 12:26, the second look.** With the three passage signals present, on the same stored answers and with no promise broken. `3b_probabilities`, passage: ROC 0.848 (was 0.825); unseen at 5%, 1233 of 1500 answered (82.2%, was 77.9%), 43 wrong (3.5%), upper 4.5%; at 10%, 96.9%, 7.1% wrong; at 20%, 99.9%, 8.9% wrong. Partitions at 5%: 82.3% answered (was 75.6%), 3.7% wrong, none refuted. `3b_text`, passage: ROC 0.842 (was 0.812); unseen at 5%, 1182 answered (78.8%, was 70.3%), 40 wrong (3.4%), upper 4.4%; at 10%, 97.1%, 7.3% wrong; at 20%, 99.6%, 8.8% wrong. Partitions at 5%: 80.9% answered (was 73.5%), 3.8% wrong, none refuted. At 10% the text view answered slightly fewer than before (97.2% against 98.5% over partitions). Refuted at most once in 50 for any promise in these two views. The fix was made because of a parsing defect, not because of these numbers, but anyone quoting them should say they are a second look.

- **2026-11-02, 12:28, repeat checks stopped.** The rerun of the hf setup and connector setup with the fixes, started 12:27:30, was stopped by Claude Code for low memory while the session was idle. I stopped the script first this time, then its helpers, and 20 seconds later only the recorder was running. The 5-second recording shows free memory no lower than 2,609 MB in those minutes and the card at 63 C at most, so what triggered the stop is not established. It got as far as the first scorer of the hf setup, which now holds entailment judgements and uses `semantic_entropy`, with no out-of-memory message. No certificate was written, and the connector setup and both reload checks have not run. Not restarted, until the owner says so.

- **2026-11-02, 12:45 to 12:50, repeat checks, after the owner said go.** Run in the foreground in short parts, with the watchdog, keep-awake and a memory guard (stop the model jobs if free memory stays under 300 MB for two readings 2 s apart; it never fired). Card peak 64 C; free memory fell to 238 MB in the recording and 247 MB at the guard for a moment while the 1.5B loaded, then recovered. From the stored answers, nothing new asked for certificates:
  - `abstain setup --provider hf`, artifacts/round11/after_fix/hf_1.5b: no out-of-memory message, `semantic_entropy` among the signals, no certificate at 5%, 86.7% at 10%, 100% at 20%. Reloaded and asked 4 questions through the 2 certificates. My check script's first try loaded a second copy of the model beside the first and ran out of card memory; it now frees each model before the next.
  - `abstain setup --provider openai` through the 3B server, artifacts/round11/after_fix/connector: the passage signals are in (`not_in_passage` +0.34, `grounding` +0.23). At 5%, 80.6% of calibration questions; at 10%, 96.7%; at 20%, 100%. Each certificate has the same threshold, counts and scorer hash as the second look's, so those numbers are what setup now issues. Reloaded through the connector, 6 questions through 3 certificates; "Who first proposed the telescope?" was refused at 5% and shown at 10% and 20%, as before.

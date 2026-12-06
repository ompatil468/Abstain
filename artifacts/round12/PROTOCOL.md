# Round 12: the same model, through a real Ollama

Written 2026-11-08, at 21:35, before any answer from Ollama exists. Round 11 reached Qwen2.5-3B
through a small server of our own, so every connector abstain ships had been tested only against
that server or against fakes. Most people who run a model on their own machine run it in Ollama.
The owner asked on 2026-11-08 for this test before the repository goes public, and agreed to the
downloads it needs.

## What this test can and cannot show

- **The server** is Ollama 0.40.15, the Windows build from the project's own GitHub release
  (`ollama-windows-amd64.zip`, SHA-256 `9ca74a7a…221c6`, matching the release's `sha256sum.txt`),
  run as `ollama serve` with its defaults apart from two settings: `OLLAMA_NUM_PARALLEL=4`, so four
  requests run side by side as round 11's server did, and `OLLAMA_MODELS`, so the model sits beside
  the server in `C:\OP\tools\ollama`. Ollama chose a context of 4,096 tokens for this 4 GB card; the
  longest prompt in this round is 1,047 tokens (counted with the model's own tokenizer), so nothing
  is cut.
- **The model** is `qwen2.5:3b` as Ollama ships it: Qwen2.5-3B-Instruct, quantised to Q4_K_M and run
  by llama.cpp inside Ollama. Round 11 ran the same weights in 4 bits through bitsandbytes and
  transformers. A different quantisation and a different engine make it a different model as far
  as a certificate is concerned, so it gets its own certificates; its digest is recorded in
  `served.json` when the run starts.
- **The door** is the one a person types: `abstain setup --provider ollama --model qwen2.5:3b`, which
  reaches `http://localhost:11434/v1`. abstain sees what Ollama returns and nothing else. The
  smoke test below records what Ollama honours of what the connector asks (probabilities, the 20
  likeliest alternatives, several replies at once, a seed).
- **A pass** shows that one real server works end to end and that the promise held for this model
  through it. It says nothing about LM Studio, llama.cpp's own server, vLLM, Claude or any hosted
  model, and nothing about another family of models.

## The questions

Round 11's, exactly, in the same order, so the two doors compare question by question.

| kind | fit the score | calibrate | checked on, after the certificate is frozen |
|---|---|---|---|
| passage | `squad_open_train`, first 500 | `squad_open`, first 1,500 | `squad_open_fresh`, first 1,500 |
| memory | `trivia_train`, first 500 | `trivia_fresh`, first 1,500 | `trivia_fresh`, positions 1,500 to 2,499 |

6,500 questions. `bench/round12_ollama.py` uses round 11's own checks, which refuse to go on if any
checking question, by id or normalised text, is also a fitting or calibration question.

## How the answers are made (`bench/round12_ollama.py`)

1. **smoke**: the first 30 fitting questions through the connector, into a separate store that
   nothing else reads. It reports what Ollama honoured, the speed and the heat. Not a measurement.
2. **generate**: `abstain setup --provider ollama --model qwen2.5:3b --kind <kind> --questions 2000
   --concurrency 4 --timeout 900 --device cpu --folder artifacts/round12/ollama`, for each kind.
   The certificates for promises of 5, 10 and 20% are written **before any checking question is
   asked**. Only then are the checking questions asked, through the connector rebuilt from what the
   passage certificate recorded (`from_spec`), which is what `abstain.load` does for a person.
3. **analyze**: round 11's measuring code, unchanged (`round11_second_model.measure`).
4. **reload**: every certificate through `abstain.load`, asking the real model round 11's two
   questions each.

Entailment judgements run on the processor, as in round 11, and start from round 11's stored
judgements (the same model often says the same thing, and a stored judgement is the same judgement).

**Heat.** Ollama has no heat guard. Every request the connector sends waits in the script while the
card is hot: pause at 75 C, resume at 68 C. A reading at 86 C, a cooldown that has not worked in 10
minutes, or a temperature that cannot be read ends the run (exit code 3); it resumes from what is
stored. The request itself is never changed. Beside it: `bench/gpu_watchdog.py --limit 84`, which now
also ends this project's Ollama; `bench/keep_awake.py --port 11434`; `bench/memory_guard.py`
(ends the same jobs if free memory stays under 300 MB for two readings); `bench/black_box.py`. If the
run ends itself for heat, it is started again once after the card has cooled; a second time, it
stays stopped.

## The views

| view | what it is |
|---|---|
| `ollama` | the stores as Ollama gave them. **The primary view.** |
| `ollama_text` | the same answers with every probability removed and each self-check replaced by 3 draws from its reported probabilities (seed fixed), as round 11's `3b_text`. Only if Ollama returns probabilities; otherwise `ollama` already is the text view. |

Measured on each view and kind, exactly as round 11: the certificate checked on the unseen questions
(`abstain check`), 50 partitions of calibration + unseen questions pooled (60% calibrating, delta
0.05, seed 0, fallback search, score frozen on the fitting questions) at promises of 2, 3, 5, 10 and
20%, wrong if everything were answered, and ROC area on the unseen questions.

**Refuted** means above the promise with an exact binomial p < 0.05. **A promise counts as broken**
for a view and kind if its certificate is refuted on the unseen questions, or it is refuted in more
than 5 of 50 partitions. Up to 6 certificates are checked once each with no correction; one
refutation could be chance, and it is still reported as a failure and looked into.

## What I expect

The same weights as round 11, so close to round 11's 3B with the passage signals present (its
second look: passage ROC 0.848, 82.3 / 97.3 / 100.0% answered at 5 / 10 / 20%; memory, registered:
ROC 0.893, 0 / 9.4 / 33.1%). A different quantisation can move accuracy by a point or two.

| | wrong if all | ROC | 5% | 10% | 20% |
|---|---|---|---|---|---|
| passage, `ollama` | 7 to 12% | 0.80 to 0.88 | 65 to 92% | 92 to 100% | 99 to 100% |
| passage, `ollama_text` | same | 0.78 to 0.87 | 60 to 90% | 90 to 100% | 99 to 100% |
| memory, `ollama` | 54 to 66% | 0.84 to 0.92 | 0 to 3% | 0 to 20% | 15 to 45% |
| memory, `ollama_text` | same | 0.82 to 0.91 | 0 to 3% | 0 to 20% | 10 to 40% |

(Shares answered, over 50 partitions.) I expect no promise broken in either view; each view within 10
points of round 11's matching 3B view at each promise; and Ollama to return probabilities, since
recent versions do. If it does not, the connector falls back to text, and that is reported, not
worked around.

**What would count against abstain, written now so it cannot be explained away later:** any promise
broken in `ollama` or `ollama_text`; a certificate that does not survive `abstain.load`; or
`abstain setup --provider ollama` failing with Ollama's defaults. A connector fault found here is
fixed in the open, and anything measured before the fix is reported as it was.

Whatever comes out is written below this line.

## Log

- **2026-11-08, 21:51, smoke test done, no measured answer yet.** Three runs of the first 30 fitting
  questions, into stores nothing else reads (`smoke*.jsonl`). Ollama returns probabilities and the 20
  likeliest alternatives and refused nothing the connector sent. It ignores `n` and gives one reply
  per request, so the connector asks again for each sample: 391 requests for 30 questions. No
  question failed, and Ollama's log shows no prompt cut short (`truncated = 0` throughout). 26 of 30
  right in each run. Distinct samples per question 1 to 3; round 11's server gave 1 to 5 on the same
  questions, which are easy, so both mostly repeat one answer. Speed: 4 requests side by side, 0.12
  questions a second (about 15 hours for 6,500); 8 side by side, 0.23; 12 side by side, 0.29, with
  the card peaking at 71 C. **Changed before any measured answer:** `OLLAMA_NUM_PARALLEL=12`,
  `OLLAMA_CONTEXT_LENGTH=2048`, and the connector sends 12 questions at once (`--concurrency 12`).
  Card memory in use: 2,391 MiB with 4 slots of 4,096 tokens, 2,393 MiB with 12 of 2,048. The longest
  prompt is 1,047 tokens, so 2,048 cuts nothing, and Ollama's log is checked for `truncated = 1` at
  the end. These are server settings, the kind a person with a small card would pick for speed; they
  change no prompt. The run is started by `bench/round12_ollama.py supervise`, which starts it once
  more after a heat stop and never after anything else.

- **2026-11-08, 22:52, the first start was stopped by the memory guard; restarted, no answer lost.**
  The run started at 21:51 (`supervise`). At 21:56:43 `bench/memory_guard.py` read free memory under
  300 MB twice and ended the run and Ollama, as it is meant to; 77 fitting answers were stored. The
  recorder shows free memory falling steadily, about 1,100 MB to 330 MB in four minutes. At about 22:00
  I told the owner the run was going: it had already been stopped, and my background check missed it
  because it looked for any Python process, and the helpers are Python. I found it at 22:37 when the
  owner asked. **Cause:** Ollama runs this model in `llama-server`, which keeps a store of past prompts
  in the laptop's memory with a limit of 8,192 MiB by default (its log: "prompt cache is enabled, size
  limit: 8192 MiB"). It had reached 5.4 GB of private memory four minutes into a second start (22:39),
  which I stopped by hand at 22:43 with 149 answers stored. **Changed, before any calibration or
  checking answer:** `LLAMA_ARG_CACHE_RAM=1024` (llama-server reads it from Ollama's environment; its
  log now says "size limit: 1024 MiB") and `OLLAMA_KEEP_ALIVE=1m`, so the model leaves memory a minute
  after the last request, before the entailment judge needs the room. With the limit, llama-server
  levels off at about 2.3 GB in use and about 1.4 GB stays free (sampled every 15 s for 4 minutes).
  Neither setting changes a prompt or what is computed from it: the store only saves recomputing a
  prompt seen before. The owner closed the browser at 22:38. Ollama was restarted under the running
  client at 22:49; the connector asked again and no question failed. The fitting answers before and
  after these changes come from the same model, prompts and settings that matter to an answer, and
  they are kept.

- **2026-11-09, 00:29, passage certificates issued; memory under way.** The passage fitting and
  calibration answers were all stored by 00:21: 0 failed, 0.32 questions a second, 47 heat pauses of
  about 5 s each (238 s in all), peak 76 C. `abstain setup` wrote the three passage certificates between
  00:23 and 00:27. On the calibration questions they answer 74.2, 96.7 and 100.0% at 5, 10 and 20%;
  that is what calibration chose, not the measurement, which is on the unseen questions. The memory
  answers started at 00:27. **A close call on memory:** at 00:22:36, as the entailment judge loaded
  on the processor while Ollama still held the model for its one-minute keep-alive, free memory fell
  to 373 MB (the recorder reads every 5 s), 73 MB above the guard's floor. It rose to 2.7 GB once Ollama
  let the model go at 00:22:50. The same handover comes once more, after the memory calibration
  answers, so a small helper watches the run's output and, once those answers are stored, asks
  Ollama to unload the model with its documented call (`keep_alive: 0`), once. No request is in
  flight at that moment and the unseen questions load the model again; no answer changes.

- **2026-11-09, 01:25, the memory guard stopped the run a second time; restarted with Ollama's
  prompt store off, no answer lost.** At 01:14:55 the guard read free memory at 65 MB twice and
  ended the run and Ollama, with all 500 memory fitting answers and 480 of the 1,500 memory
  calibration answers stored. The recorder shows free memory steady at 850 to 1,050 MB for ten
  minutes, then falling by about 800 MB in the last 15 seconds (01:14:36 to 01:14:51). Which program
  took it is not known: by the time I looked, the guard had freed the room. The cause of the thin
  margin is known. With nothing of this round running, the laptop has about 4.2 GB free; Ollama took
  about 2.3 GB, of which up to 1 GB was its store of past prompts, and the run about 1.2 GB once it
  had loaded the entailment judge for the passage certificates. **Changed, before any memory
  certificate or checking answer:** Ollama restarted at 01:17 with `LLAMA_ARG_CACHE_RAM=0`, which
  turns that store off (its log: "prompt cache is disabled"); the other settings are as before.
  The run restarted at 01:17 and resumed from the stores. On the way it ran passage setup again on
  the stored answers, and the three passage certificates and their scores came out byte for byte
  the same as those written at 00:23 to 00:27 (SHA-256 compared before and after). It does not load
  the judge again until the memory certificates. After the restart: llama-server 1.27 GB (was 2.29),
  the run 0.23 GB, 3.1 GB free, and the same speed, 0.36 questions a second. The store only saves
  recomputing a prompt seen before; turning it off changes no prompt and no setting that matters to
  an answer, and the answers before and after are kept.

- **2026-11-09, 03:04, every certificate of this round is written; the unseen questions have
  begun.** The memory answers were all stored at 02:05, with none failed, and the helper unloaded
  the model before the judge loaded. Free memory stayed between 3.4 and 4 GB through the handover.
  Grouping the memory answers by meaning took about an hour on the processor. `abstain setup` wrote
  the memory certificates at 03:02. The 5% promise could not be made on these questions, as in
  round 11. At 10% and 20% they answer 12.9 and 29.1% of the calibration questions. So there are
  five certificates, written at 01:17 to 01:18 (passage, remade byte for byte) and at 03:02
  (memory), before the first unseen question was asked, at 03:02. Their SHA-256 fingerprints, with
  their scores', are in `certificates.sha256`, taken at 03:03, and are checked again before the
  analysis.

- **2026-11-10, 13:50, the laptop was shut down mid-run; resumed, no answer lost.** The owner shut the
  laptop down for the night at about 03:55 on 2026-11-09 (the recorder's last line is 03:55:46), with
  960 of the 1,500 unseen passage answers stored and no guard having acted. It came back on
  2026-11-10 at 13:34. The guards, the recorder and Ollama (same settings, prompt store off) were
  started again at 13:41 and the run at 13:42; it resumed at answer 961, at 0.32 questions a second.
  **Changed in the script, and it changes no measurement:** until now a restart ran `abstain setup`
  again and rewrote the certificates from the stored answers. That gave the same bytes at 01:17, but
  a certificate should not be written at all once unseen answers exist. `generate` now checks every
  certificate and score against `certificates.sha256` (taken 2026-11-09 03:03, before the second
  unseen minute) and stops if one differs; it does not run setup again. `analyze` makes the same
  check before it measures. All eleven files matched at 13:42.

- **2026-11-10, 16:28, the laptop slept three times mid-run; nothing failed.** The unseen passage
  answers were complete at about 14:11 (1,500, none failed). During the unseen memory answers the
  recorder has three gaps: 14:23:58 to 14:27:45, 14:27:45 to 15:55:52 and 15:55:58 to 16:24:12, with
  the card cold after each, which is the laptop asleep. The sleep blocker stops idle sleep only; a
  closed lid or choosing Sleep still sleeps, and I could not read which it was. The run, Ollama and
  the guards were suspended with it and carried on when it woke: 264 answers were stored before the
  last wake and 312 two minutes after, none failed. A request cut by sleep is asked again by the
  connector; no stored answer is partial, since an answer is written only when complete.

- **2026-11-10, 17:02, every answer is stored; the analysis has started.** The unseen memory
  answers finished at 16:58: 1,000, none failed. In all 6,500 answers, none failed, and no Ollama
  log of this round has a prompt cut short (`truncated = 1` appears in none of them). The
  certificates' fingerprints still match. The model was unloaded from Ollama and
  `bench/round12_ollama.py analyze` started at 16:59, on the processor.

- **2026-11-10, 18:45, analysis and reload check done; the reload found a waste of memory, fixed.**
  The analysis ended at 17:25 (most judgements were already stored). `certificates.sha256` still
  matches all eleven files. The reload check ran at 18:28 to 18:34: all five certificates loaded
  through `abstain.load` and answered or refused the real model (`reload_check_first.json`). While
  it ran, free memory fell in steps with each certificate, from 3.8 GB to 415 MB (the guard read
  389 MB, 89 MB above its floor). **Cause:** `abstain.load` built a new entailment judge, about
  1 GB, for every certificate, and the earlier ones were not yet freed. **Changed:**
  `abstain.load` now keeps one judge for each judge model and device in a process
  (`src/abstain/api.py`, with a test). The judge keeps nothing between questions, so no judgement
  changes, and nothing measured in this round goes through `abstain.load`. The check run again at
  18:36 to 18:41: the same ten answers and refusals, the judge loaded once, free memory never
  under 2.18 GB (`reload_check.json`). Scores differ in the third decimal between the two runs
  because the model's samples are drawn afresh each time.

## Outcome

Written 2026-11-10 from `report.json`, the `check_*.json` files and `reload_check.json`.

| | wrong if all | ROC | answered at 5 / 10 / 20% | wrong among those answered, unseen | partitions refuted |
|---|---|---|---|---|---|
| passage, `ollama` | 9.1% | 0.799 | 71.9 / 96.9 / 100.0% | 4.2 / 7.9 / 9.1% | 0 of 50 |
| passage, `ollama_text` | 9.1% | 0.786 | 66.8 / 97.0 / 100.0% | 4.0 / 7.9 / 9.1% | 0 of 50 |
| memory, `ollama` | 63.7% | 0.898 | 0 / 5.7 / 29.0% | – / 6.2 / 14.7% | 0 of 50 |
| memory, `ollama_text` | 63.7% | 0.880 | 0 / 2.0 / 28.6% | – / – / 14.7% | 0 of 50 |

(Answered: the mean over 50 partitions. Wrong: each certificate applied once to the unseen
questions. A dash means no certificate could be issued. 6,500 answers, none failed, no prompt cut.)

**What would have counted against abstain:**

- *Any promise broken:* none. Nine certificates could be issued across the two views (five by
  `abstain setup`, four for the text view); all nine held on the unseen questions, and no promise
  was refuted in any of the 50 partitions, at any of the five promises, in either view.
- *A certificate that does not survive `abstain.load`:* none. All five load and serve the real
  model. The check did find that loading several certificates loaded the judge several times
  (log, 18:45); that is fixed and the first run's output is kept.
- *`abstain setup --provider ollama` failing with Ollama's defaults:* **not shown either way, and
  I count it partly against.** Nothing in abstain or Ollama raised an error. But the measured run
  did not use Ollama's defaults: 12 requests side by side and a 2,048-token context, chosen for
  speed, and llama-server's store of past prompts turned off, because with its default (up to
  8 GB) and again at 1 GB this project's memory guard stopped the run on a laptop with about 4 GB
  free. Only the 30-question smoke test ran on the defaults. On a machine this small, a person
  would need `LLAMA_ARG_CACHE_RAM=0`; the README now says so.

**What I expected, and what came:**

- *The table of ranges:* 19 of 20 cells inside. Outside: passage ROC in the `ollama` view, 0.799
  against 0.80 to 0.88.
- *Ollama returns probabilities:* yes, with the 20 likeliest alternatives.
- *No promise broken:* right.
- *Each view within 10 points of round 11's matching 3B view at each promise:* **wrong in three
  cells of twelve.** Against round 11's second look, which like this round has the passage
  signals: passage at 5% answered 71.9% here against 82.3% (10.4 apart), and in the text view
  66.8% against 80.9% (14.1 apart). Against round 11 as registered those two are 3.7 and 6.7
  apart; the second look is the like-for-like comparison, so I count them as misses. Memory, text
  view, at 10%: 2.0% here against 14.0% (12.1 apart, before rounding). The other nine cells are within 4.1 points.
- *"A different quantisation can move accuracy by a point or two":* too small for memory. Through
  Ollama the model is wrong on 63.7% of the unseen memory questions against 59.5% in round 11
  (4.2 points); on passages, 9.1% against 9.0%.

So the same weights behind Ollama are ranked less well on passages than behind round 11's server
(ROC 0.799 against 0.848) and answer about 10 points fewer questions at the strictest promise. I
do not know why. The quantisation, the engine and the sampling all differ, and the smoke test saw
fewer distinct samples per question (1 to 3 against 1 to 5); none of these was isolated. The
promise did not loosen: more was refused.

**What this shows:** one real server, Ollama 0.40.15 with `qwen2.5:3b`, works end to end through
`abstain setup` and `abstain.load`, and every promise made for it held on 2,500 unseen questions.
**What it does not show:** LM Studio, llama.cpp's own server, vLLM, Claude or any hosted model;
another family of models; Ollama's defaults on a small machine; or anything but short answers.

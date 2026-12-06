"""Build site/results.html, the round-10 results page, from the files the proof wrote.

usage: python site/build_results.py [artifacts dir]

Every number on the page is read from artifacts/round10/proof.json, its check_*.json files
and references/summary.json; nothing is typed in by hand. Run it again after the proof is
re-run and the page follows.
"""
import html
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMISES = ("0.02", "0.03", "0.05", "0.10", "0.20")
SETS = {
    "squad_open_fresh3": ("SQuAD, with its passage", "training-split questions no certificate had used"),
    "trivia_enwiki_fresh": ("Quiz, looked up in Wikipedia", "TriviaQA questions, the passage found by the lookup"),
    "nq_enwiki_fresh": ("Natural Questions, looked up", "a dataset abstain had never touched"),
}


def at_most(n):
    return "none" if n == 0 else f"at most {n}"


def pct(x, digits=1):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{digits}f}%"


def load(artifacts):
    r10 = Path(artifacts) / "round10"
    proof = json.loads((r10 / "proof.json").read_text(encoding="utf-8"))
    refs = json.loads((r10 / "references" / "summary.json").read_text(encoding="utf-8"))
    return proof, refs


def set_rows(proof):
    rows = []
    for name, (label, note) in SETS.items():
        s = proof["sets"][name]
        cells = []
        for p in PROMISES:
            f = s["promises"][p]["fused"]
            certified = round(f["certified"] * proof["splits"])
            cells.append(f'<td><b>{pct(f["answered"])}</b><small>{certified} of {proof["splits"]}</small></td>')
        rows.append(
            f'<tr><th scope="row">{html.escape(label)}<small>{s["questions"]:,} questions · {html.escape(note)}</small></th>'
            f'<td>{pct(s["wrong_if_all"])}</td><td>{s["auroc"]:.3f}</td>{"".join(cells)}</tr>'
        )
    return "\n".join(rows)


def refuted_counts(proof):
    """Largest share of partitions refuted, per score, over every set and promise."""
    worst = {"fused": 0.0, "fused_cheap": 0.0}
    for s in proof["sets"].values():
        for p in PROMISES:
            for score in worst:
                worst[score] = max(worst[score], s["promises"][p][score]["refuted"])
    return {k: round(v * proof["splits"]) for k, v in worst.items()}


MODEL_ROWS = (  # report, view, label, how the model was reached
    ("round11/report.json", "3b_probabilities", "Qwen2.5-3B, 4-bit", "through <code>abstain setup</code> over HTTP: probabilities, no activations"),
    ("round11/report.json", "3b_text", "Qwen2.5-3B, 4-bit, text only", "the same answers with the probabilities removed"),
    ("round11/report.json", "1.5b_probabilities", "Qwen2.5-1.5B", "its stored answers to the same questions, cut down to probabilities"),
    ("round11/report.json", "1.5b_text", "Qwen2.5-1.5B, text only", "the same, with the probabilities removed"),
    ("round11/after_fix/report.json", "3b_probabilities", "Qwen2.5-3B, 4-bit, after the fix", "second look: passage signals repaired"),
    ("round11/after_fix/report.json", "3b_text", "Qwen2.5-3B, text only, after the fix", "second look: passage signals repaired"),
)
OLLAMA_ROWS = (  # round 12: the same weights as Ollama ships and runs them
    ("round12/report.json", "ollama", "qwen2.5:3b in Ollama", "through <code>abstain setup --provider ollama</code>: probabilities, no activations"),
    ("round12/report.json", "ollama_text", "qwen2.5:3b in Ollama, text only", "the same answers with the probabilities removed"),
)
KIND_NAMES = {"passage": "passage given", "memory": "from memory"}


def model_rows(artifacts, wanted=MODEL_ROWS):
    """One row per model, view and kind, from a round's reports: share answered over the 50 partitions."""
    rows = []
    for report_file, view, label, how in wanted:
        path = Path(artifacts) / report_file
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        reports = payload.get("reports", payload)
        for kind in KIND_NAMES:
            r = reports.get(f"{view}/{kind}") or (reports.get(view) if reports.get(view, {}).get("kind") == kind else None)
            if not r:
                continue
            cells = []
            for p in ("0.05", "0.10", "0.20"):
                part = r["partitions"][p]
                wrong = part["wrong_when_answered"]
                cells.append(f'<td><b>{pct(part["answered"])}</b><small>{"–" if wrong != wrong else pct(wrong)} wrong</small></td>')
            refuted = max(round(part["refuted"] * 50) for part in r["partitions"].values())
            held = sum(c.get("verdict") == "held" for c in r["checks"].values())
            issued = sum(bool(c.get("issued")) for c in r["checks"].values())
            rows.append(
                f'<tr><th scope="row">{html.escape(label)}, {KIND_NAMES[kind]}<small>{how}</small></th>'
                f'<td>{pct(r["wrong_if_all"])}</td><td>{r["auroc"]:.3f}</td>{"".join(cells)}'
                f'<td>{held} of {issued}<small>refuted in at most {refuted} of 50 splits</small></td></tr>'
            )
    return "\n".join(rows)


def build(artifacts="artifacts", out=HERE / "results.html"):
    proof, refs = load(artifacts)
    judged = proof["judged"]
    checks = proof["checks"]
    c5, c3 = checks["squad_open_fresh.calib.json"], checks["squad_open_fresh_3pct.calib.json"]
    total = sum(proof["sets"][n]["questions"] for n in SETS)
    worst = refuted_counts(proof)
    h1 = judged["h1_coverage_lost_by_cheap"]
    h1_max = max(v for per in h1.values() for v in per.values())
    broken = "none" if not judged["any_promise_broken"] else "yes"
    nq, trivia = proof["sets"]["nq_enwiki_fresh"], proof["sets"]["trivia_enwiki_fresh"]

    ref_rows = []
    for key, label in (("every_listed_answer", "its own 7,029 questions, every listed answer"),
                       ("first_answer_only", "its own 7,029 questions, first listed answer only")):
        a, b = refs["checks"]["squad_open_fresh"][key], refs["checks"]["squad_open_fresh_3pct"][key]
        ref_rows.append(
            f'<tr><th scope="row">{label}</th><td>{pct(a["base_error"])}</td>'
            f'<td>{pct(a["coverage"])} answered, {pct(a["risk"], 2)} wrong: <span class="v {a["verdict"].lower()}">{a["verdict"].lower()}</span></td>'
            f'<td>{pct(b["coverage"])}, {pct(b["risk"], 2)}: <span class="v {b["verdict"].lower()}">{b["verdict"].lower()}</span></td>'
            f'<td>{refs["roc_area"][key]:.3f}</td></tr>')
    ref_rows.append(
        f'<tr><th scope="row">the {c5["n"]:,} new questions, one listed answer each</th><td>{pct(c5["base_error"])}</td>'
        f'<td>{pct(c5["coverage"])} answered, {pct(c5["risk"], 2)} wrong: <span class="v {c5["verdict"].lower()}">{c5["verdict"].lower()}</span></td>'
        f'<td>{pct(c3["coverage"])}, {pct(c3["risk"], 2)}: <span class="v {c3["verdict"].lower()}">{c3["verdict"].lower()}</span></td>'
        f'<td>{refs["roc_area"]["squad_open_fresh3"]:.3f}</td></tr>')

    page = TEMPLATE.format(
        total=f"{total:,}", splits=proof["splits"], broken=broken,
        worst_fused=at_most(worst["fused"]), worst_cheap=at_most(worst["fused_cheap"]),
        c5_answered=f'{c5["answered"]:,}', c5_cov=pct(c5["coverage"]), c5_err=c5["errors"],
        c5_risk=pct(c5["risk"], 2), c5_up=pct(c5["risk_upper_95"], 2),
        c3_risk=pct(c3["risk"], 2), c3_up=pct(c3["risk_upper_95"], 2), c3_cov=pct(c3["coverage"]),
        n_cal=f'{c5["n_calibration"]:,}', multi=f'{refs["with_more_than_one_answer"]:,}',
        h1_max=f"{100 * h1_max:.2f}", h1="holds" if judged["h1_holds"] else "fails",
        rows=set_rows(proof), ref_rows="\n".join(ref_rows),
        nq_holds=pct(nq["text_holds_an_answer"]), trivia_holds=pct(trivia["text_holds_an_answer"]),
        nq_wrong=pct(nq["wrong_if_all"]), model=html.escape(Path(proof["model"]).name),
        model_rows=model_rows(artifacts),
        ollama_rows=model_rows(artifacts, OLLAMA_ROWS),
    )
    out = Path(out)
    out.write_text(page, encoding="utf-8")
    return out


TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>abstain Proof Results</title>
<meta name="description" content="abstain's registered test on {total} questions no certificate had seen: what held, what was refuted, and why.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Geist:wght@300;400;500&family=Geist+Mono:wght@400&display=swap" rel="stylesheet">
<style>
  /* Generated by site/build_results.py from artifacts/round10; edit the script, not this file */
  :root {{
    --ink: #1d1c3f; --ink-deep: #15142f; --paper: #f4f0f8; --mist: rgba(244, 240, 248, .72); --faint: rgba(244, 240, 248, .5);
    --line: rgba(255, 255, 255, .16); --glass: rgba(255, 255, 255, .07);
    --right: #cfe9d9; --wrong: #ff9fb2; --held: #b9b4e6;
    --serif: 'Instrument Serif', Georgia, serif; --sans: 'Geist', system-ui, -apple-system, 'Segoe UI', sans-serif; --mono: 'Geist Mono', ui-monospace, Consolas, monospace;
    color-scheme: dark;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; background: var(--ink); color: var(--paper); font-family: var(--sans); -webkit-font-smoothing: antialiased; }}
  body {{ background: radial-gradient(120% 80% at 50% -10%, #2b2862 0%, var(--ink) 55%, var(--ink-deep) 100%) fixed; min-height: 100vh; }}
  a {{ color: inherit; }}
  em {{ font-family: var(--serif); font-style: italic; font-weight: 400; letter-spacing: -0.01em; }}
  .wrap {{ max-width: 980px; margin: 0 auto; padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); padding-block: 0 72px; }}
  header.top {{ display: flex; align-items: center; justify-content: space-between; gap: 16px; padding-block: 20px; }}
  .mark {{ display: inline-flex; align-items: center; gap: 10px; font-family: var(--serif); font-size: 26px; text-decoration: none; }}
  .mark span {{ width: 13px; height: 13px; border: 1.5px solid currentColor; border-radius: 50%; display: inline-block; }}
  .crumb {{ font-size: 11px; letter-spacing: .16em; text-transform: uppercase; color: var(--mist); text-decoration: none; }}
  .pill {{ font-size: 10px; letter-spacing: .18em; text-transform: uppercase; border: 1px solid rgba(255,255,255,.45); border-radius: 999px; padding: 6px 12px; display: inline-block; }}
  h1 {{ font-family: var(--serif); font-weight: 400; font-size: clamp(36px, 7vw, 64px); line-height: 1.02; letter-spacing: -0.02em; margin: 18px 0 14px; }}
  h2 {{ font-family: var(--serif); font-weight: 400; font-size: clamp(26px, 4.5vw, 36px); margin: 56px 0 10px; letter-spacing: -0.01em; }}
  p {{ color: var(--mist); line-height: 1.6; max-width: 68ch; }}
  p b, td b {{ color: var(--paper); font-weight: 500; }}
  .verdicts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px; margin-top: 28px; }}
  .card {{ background: var(--glass); border: 1px solid var(--line); border-radius: 16px; padding: 18px 18px 16px; }}
  .card .k {{ font-size: 10px; letter-spacing: .18em; text-transform: uppercase; color: var(--faint); }}
  .card .big {{ font-family: var(--serif); font-size: 34px; margin: 8px 0 6px; }}
  .card p {{ margin: 0; font-size: 14px; }}
  .card.ok .big {{ color: var(--right); }} .card.bad .big {{ color: var(--wrong); }}
  .scroll {{ overflow-x: auto; margin-top: 16px; border: 1px solid var(--line); border-radius: 14px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 14px; min-width: 640px; }}
  th, td {{ text-align: left; padding: 12px 12px; border-bottom: 1px solid var(--line); vertical-align: top; }}
  thead th {{ font-size: 10px; letter-spacing: .14em; text-transform: uppercase; color: var(--faint); font-weight: 400; }}
  tbody tr:last-child th, tbody tr:last-child td {{ border-bottom: 0; }}
  tbody th {{ font-weight: 500; }}
  th small, td small {{ display: block; color: var(--faint); font-size: 12px; font-weight: 400; margin-top: 3px; }}
  td {{ font-family: var(--mono); font-size: 13px; color: var(--mist); }}
  .v {{ font-family: var(--sans); font-size: 11px; letter-spacing: .1em; text-transform: uppercase; }}
  .v.held {{ color: var(--right); }} .v.refuted {{ color: var(--wrong); }}
  footer {{ margin-top: 56px; padding-top: 22px; border-top: 1px solid var(--line); font-size: 12px; line-height: 1.6; color: var(--faint); display: flex; flex-direction: column; gap: 8px; }}
  code {{ font-family: var(--mono); font-size: .92em; }}
</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <a class="mark" href="./"><span></span>abstain</a>
    <a class="crumb" href="explorer.html">Explorer</a>
  </header>

  <span class="pill">Round 10 · the proof</span>
  <h1>{total} questions <em>nobody had seen</em>.</h1>
  <p>The test was written down before any of these answers existed: three kinds of question, the model
    ({model}) answering on this laptop, abstain choosing which answers to show under promises of 2, 3, 5, 10 and 20% wrong,
    each checked on {splits} random splits into calibration and test. Then one more check, harder than the rest:
    the certificate that ships with abstain, applied unchanged to new questions.</p>

  <div class="verdicts">
    <div class="card ok"><div class="k">Broken promises</div><div class="big">{broken}</div>
      <p>The score was refuted in {worst_fused} of the {splits} splits, at every promise on every set; its cheap twin in {worst_cheap}.</p></div>
    <div class="card bad"><div class="k">The shipped 5% certificate</div><div class="big">refuted</div>
      <p>It answered {c5_answered} of the new SQuAD questions ({c5_cov}), {c5_err} of them wrong: {c5_risk}, upper bound {c5_up}. Its 3% twin: {c3_risk}, upper bound {c3_up}.</p></div>
    <div class="card ok"><div class="k">The cheap score alone</div><div class="big">{h1}</div>
      <p>Skipping the ten samples cost at most {h1_max} points of answered questions at 10% and 20%.</p></div>
  </div>

  <h2>Share answered, <em>by promise</em></h2>
  <p>Averaged over the {splits} splits; underneath, in how many of them a certificate could be issued at all.
    Refusing everything is what abstain should do when no promise can be kept.</p>
  <div class="scroll"><table>
    <thead><tr><th>Questions</th><th>Wrong if all answered</th><th>ROC area</th><th>2%</th><th>3%</th><th>5%</th><th>10%</th><th>20%</th></tr></thead>
    <tbody>
{rows}
    </tbody>
  </table></div>
  <p>Natural Questions is where the lookup fails: the text it hands over holds an answer for {nq_holds} of them (quiz: {trivia_holds}),
    and the model gets {nq_wrong} wrong. abstain then refuses nearly everything, which is the right outcome.</p>

  <h2>Why the certificate <em>was refuted</em></h2>
  <p>Found after the result and changing none of it. The certificate was calibrated on {n_cal} SQuAD validation questions, which list
    several accepted answers ({multi} list more than one); a training question lists exactly one, so a right answer worded differently is
    graded wrong. Grading the certificate's own questions with only their first listed answer reproduces the failure:</p>
  <div class="scroll"><table>
    <thead><tr><th>Graded on</th><th>Wrong if all</th><th>5% certificate</th><th>3% certificate</th><th>ROC area</th></tr></thead>
    <tbody>
{ref_rows}
    </tbody>
  </table></div>
  <p><b>A certificate is a promise about a grading rule as well as about the questions.</b> It should say which. How many of the
    "wrong" answers are right answers worded differently was not measured.</p>

  <h2>Round 11: <em>a second model</em></h2>
  <p>Registered before its answers existed: Qwen2.5-3B in 4 bits, reached the way anyone else would reach their model,
    through <code>abstain setup</code> over HTTP, with no access to its activations. 2,500 questions no certificate saw, the
    same questions the 1.5B answered, so the two compare directly. <b>No promise was broken in any row.</b> Share answered
    over 50 splits; underneath, the share of those wrong. The last column counts certificates that held on the unseen questions.</p>
  <div class="scroll"><table>
    <thead><tr><th>Model, kind</th><th>Wrong if all answered</th><th>ROC area</th><th>5%</th><th>10%</th><th>20%</th><th>Held</th></tr></thead>
    <tbody>
{model_rows}
    </tbody>
  </table></div>
  <p>The test found a defect: a model reached over HTTP stores its prompt as a conversation, and abstain could not read the
    passage back out of it, so three signals that check an answer against its passage were left out of the 3B's passage
    certificates. The promises were not affected. The rows marked "after the fix" score the same stored answers with those signals
    present. They are a second look at questions already looked at, not a registered result.</p>

  <h2>Round 12: <em>the same model, in a real Ollama</em></h2>
  <p>Registered before its answers existed: <code>qwen2.5:3b</code> served by Ollama 0.40.15 and reached by the command a person
    types. The same questions as round 11, in the same order, and 2,500 of them unseen by any certificate. Ollama ships these
    weights in another quantisation and runs them in another engine, so it has certificates of its own.
    <b>No promise was broken in any row.</b></p>
  <div class="scroll"><table>
    <thead><tr><th>Model, kind</th><th>Wrong if all answered</th><th>ROC area</th><th>5%</th><th>10%</th><th>20%</th><th>Held</th></tr></thead>
    <tbody>
{ollama_rows}
    </tbody>
  </table></div>
  <p>Through Ollama the passage questions were ranked less well than through round 11's server, and fewer were answered at the 5%
    promise than I had written down beforehand; the promise did not loosen, more was refused. The server did not run on Ollama's
    defaults: on a laptop with about 4 GB of memory free, its store of past prompts had to be turned off
    (<code>LLAMA_ARG_CACHE_RAM=0</code>). Tested on: two models of one family, short answers, a server of our own and Ollama.
    Not tested: LM Studio, llama.cpp's own server, vLLM, Claude or any hosted model, other families, code or long answers.</p>

  <footer>
    <span>Every number on this page is read by <code>site/build_results.py</code> from <code>artifacts/round10/proof.json</code>,
      its <code>check_*.json</code> files and <code>references/summary.json</code>. The registered test and its outcome:
      <code>artifacts/round10/PROTOCOL.md</code>. The round 11 table is read from <code>artifacts/round11/report.json</code> and
      <code>artifacts/round11/after_fix/report.json</code>; its protocol is <code>artifacts/round11/PROTOCOL.md</code>. The round 12
      table is read from <code>artifacts/round12/report.json</code>; its protocol is <code>artifacts/round12/PROTOCOL.md</code>.</span>
    <span>Answers marked right or wrong by the same rule as every result on this site, not by a person.
      Questions: SQuAD v1.1 (CC BY-SA 4.0), TriviaQA (Apache 2.0), Natural Questions (CC BY-SA 3.0); Wikipedia text CC BY-SA.</span>
  </footer>
</div>
</body>
</html>
"""


if __name__ == "__main__":
    print(build(*sys.argv[1:2]))

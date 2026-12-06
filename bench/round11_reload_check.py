"""Reload every certificate round 11's connector path issued, and ask the real model through each.

    python bench/round11_reload_check.py            # needs bench/serve_openai.py running
    python bench/round11_reload_check.py FOLDER     # the certificates in another folder

The protocol counts a certificate that does not survive `abstain.load` against abstain.
Writes artifacts/round11/reload_check.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, "src")

import abstain  # noqa: E402

FOLDER = Path("artifacts/round11/qwen3b")
PASSAGE = Path("bench/demo_passage.txt").read_text(encoding="utf-8")
QUESTIONS = {"passage": [("In what year was the telescope launched?", PASSAGE), ("Who first proposed the telescope?", PASSAGE)],
             "memory": [("What is the capital of France?", ""), ("Who won the 1987 Tour de Suisse?", "")]}


def main() -> None:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else FOLDER
    results = []
    for path in sorted(folder.glob("*.calib.json")):
        kind = path.name.split("-")[0]
        ai = abstain.load(path)
        for question, context in QUESTIONS[kind]:
            answer = ai.ask(question, context=context)
            row = {"certificate": path.name, "question": question, "status": answer.status, "text": answer.text,
                   "score": float(answer.score), "threshold": float(answer.threshold)}
            results.append(row)
            print(row, flush=True)
        if hasattr(ai.backend, "unload"):  # a model loaded here: one at a time on a small card
            ai.backend.unload()
    target = Path("artifacts/round11/reload_check.json") if folder == FOLDER else folder / "reload_check.json"
    target.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(results)} questions through {len(list(folder.glob('*.calib.json')))} reloaded certificates", flush=True)


if __name__ == "__main__":
    main()

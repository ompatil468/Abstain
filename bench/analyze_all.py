"""Every analysis the README reports, in one run, from the stored generations.

    python bench/analyze_all.py --method fallback

Nothing here generates text: it replays `artifacts/*.jsonl`. The entailment model
is the only thing loaded, and only for judgements that are not cached yet.

Each step is one `abstain` command. A step that fails is reported and the rest
still run, and everything printed is also written to artifacts/analysis.log.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

from abstain import cli

ARTIFACTS = Path("artifacts")


class Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)


def steps(method: str, scorer: str, device: str | None) -> list[tuple[str, list[str]]]:
    def store(name):
        return str(ARTIFACTS / f"{name}.jsonl")

    common = ["--method", method] + (["--device", device] if device else [])
    plan: list[tuple[str, list[str]]] = []

    # passage questions: the headline setting, at three targets
    for alpha in ("0.05", "0.03", "0.075"):
        plan.append((
            f"squad_open at {alpha}",
            ["analyze", "--store", store("squad_open"), "--train", store("squad_open_train"),
             "--alpha", alpha, "--sweep-scorer", scorer, *common],
        ))
    # the other settings, each with a scorer fitted on its own training split
    for name, train, alpha in (
        ("sciq_open", "sciq_open_train", "0.05"),
        ("sciq", "sciq_train", "0.20"),
        ("sciq", "sciq_train", "0.40"),
    ):
        plan.append((
            f"{name} at {alpha}",
            ["analyze", "--store", store(name), "--train", store(train), "--alpha", alpha,
             "--sweep-scorer", scorer, *common],
        ))
    # no training split was generated for this one: the scorers that learn are
    # fitted on a fifth of it, as in the first version
    plan.append((
        "squad_closed at 0.40",
        ["analyze", "--store", store("squad_closed"), "--alpha", "0.40",
         "--sweep-scorer", scorer, *common],
    ))
    plan.append((
        "groups",
        ["groups", "--store", store("squad_open"), "--train", store("squad_open_train"),
         "--scorer", scorer, "--alpha", "0.05", *common],
    ))
    plan.append((
        "drift to science questions",
        ["drift", "--store", store("squad_open"), "--train", store("squad_open_train"),
         "--deploy-store", store("sciq"), "--scorer", scorer, "--alpha", "0.05", *common],
    ))
    plan.append((
        "certificate",
        ["certify", "--store", store("squad_open"), "--train", store("squad_open_train"),
         "--scorer", scorer, "--alpha", "0.05", *common],
    ))
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--method", default=cli.DEFAULT_METHOD)
    parser.add_argument("--scorer", default="fused")
    parser.add_argument("--device", default=None, help="where the entailment model runs")
    parser.add_argument("--only", nargs="*", help="run only steps whose name contains one of these")
    args = parser.parse_args()

    log = (ARTIFACTS / "analysis.log").open("a", encoding="utf-8")
    outcome = {}
    with contextlib.redirect_stdout(Tee(sys.stdout, log)):
        for name, argv in steps(args.method, args.scorer, args.device):
            if args.only and not any(piece in name for piece in args.only):
                continue
            missing = [a for a in argv if a.endswith(".jsonl") and not Path(a).exists()]
            if missing:
                print(f"\n######## {name}: skipped, missing {missing}", flush=True)
                outcome[name] = "skipped"
                continue
            print(f"\n######## {name}: abstain {' '.join(argv)}", flush=True)
            started = time.time()
            try:
                cli.main(argv)
                outcome[name] = "ok"
            except (Exception, SystemExit) as exc:  # noqa: BLE001 - reported; the rest still run
                print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)
                outcome[name] = f"failed: {exc}"
            print(f"  ({time.time() - started:.0f}s)", flush=True)
        print("\n" + json.dumps(outcome, indent=2), flush=True)


if __name__ == "__main__":
    main()

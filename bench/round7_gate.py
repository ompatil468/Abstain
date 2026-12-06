"""Judge round 7's results against the gate PROTOCOL.md fixed before they existed.

    python bench/round7_gate.py cascade            # part B: artifacts/round7/cascade_<set>.json
    python bench/round7_gate.py guarded            # part C: artifacts/round7/guarded_<set>.json

A promise counts where the full score certifies in at least 45 of 50 partitions. There a
candidate passes if it answers no more than 1.0 point less than the full score and is
refuted in at most one partition more. Prints one line per set and promise, and a verdict.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROUND7 = Path("artifacts/round7")
SETS = ("squad_open_fresh", "sciq_open_fresh", "squad_lookup_fresh", "sciq_lookup_fresh", "trivia_lookup_fresh")
MIN_CERTIFIED = 0.90
MAX_LOSS = 0.010
MAX_EXTRA_REFUTED = 1 / 50


def judge(prefix: str, candidates: tuple[str, ...]) -> dict:
    verdicts = {}
    for name in SETS:
        report = json.loads((ROUND7 / f"{prefix}_{name}.json").read_text(encoding="utf-8"))
        for candidate in candidates:
            failures, checked = [], []
            for promise, row in report["promises"].items():
                full = row["fused"]
                if full["certified_rate"] < MIN_CERTIFIED or candidate not in row:
                    continue
                other = row[candidate]
                loss = full["expected_coverage"] - other["expected_coverage"]
                extra = other["refuted_rate"] - full["refuted_rate"]
                ok = loss <= MAX_LOSS + 1e-9 and extra <= MAX_EXTRA_REFUTED + 1e-9
                checked.append(promise)
                print(f"{name:<22} {candidate:<12} promise {float(promise):>4.0%}: full {full['expected_coverage']:6.2%} "
                      f"{candidate} {other['expected_coverage']:6.2%} (loss {loss:+.2%}), refuted {full['refuted_rate']:.0%} vs "
                      f"{other['refuted_rate']:.0%}  {'ok' if ok else 'FAIL'}")
                if not ok:
                    failures.append(promise)
            verdicts.setdefault(candidate, {})[name] = {"checked": checked, "failed": failures}
    for candidate, by_set in verdicts.items():
        passed = [n for n, v in by_set.items() if not v["failed"]]
        print(f"\n{candidate}: passes the gate on {len(passed)} of {len(by_set)} sets: {', '.join(passed) or 'none'}")
    return verdicts


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "cascade"
    candidates = {"cascade": ("cascade", "fused_cheap"), "guarded": ("guarded", "fused_cheap")}[which]
    result = judge(which, candidates)
    (ROUND7 / f"gate_{which}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

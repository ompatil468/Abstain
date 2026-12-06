"""Version 2's own runs again, for the two figures its reports did not carry.

    python bench/v2_both_sides.py

"Wrong answers blocked" and "right answers kept" were added to the reports after
version 2 was measured. This replays version 2's settings on version 2's data
(same stores, same training split, same splits, entailment judgements read from
the cache in artifacts/ablation) so the two figures exist for the old numbers as
well. Everything else in these reports repeats what artifacts/*_report.json says.
Runs on the CPU at low priority, so it can overlap a generation run.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
if os.name == "nt":
    import ctypes

    kernel32 = ctypes.windll.kernel32
    kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000)  # below normal

from abstain import cli  # noqa: E402

OUT = Path("artifacts/ablation")
RUNS = [
    ("squad_open", "squad_open_train", "0.05", None),
    ("sciq_open", "sciq_open_train", "0.05", None),
    ("sciq", "sciq_train", "0.20", "0.10,0.15,0.20,0.25,0.30,0.40,0.50"),
    ("squad_closed", None, "0.40", "0.20,0.30,0.40,0.50,0.60"),
]


def main() -> None:
    cli.ARTIFACTS = OUT
    for name, train, alpha, sweep in RUNS:
        argv = ["analyze", "--store", f"artifacts/{name}.jsonl", "--alpha", alpha, "--sweep-scorer", "fused",
                "--tag", "bothsides", "--no-plots", "--device", "cpu", "--method", "fallback"]
        if train:
            argv += ["--train", f"artifacts/{train}.jsonl"]
        if sweep:
            argv += ["--sweep", sweep]
        print(f"\n######## {name}: abstain {' '.join(argv)}", flush=True)
        cli.main(argv)


if __name__ == "__main__":
    main()

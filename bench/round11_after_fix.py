"""Round 11's passage questions again, after the connector's passage signals were repaired.

    python -u bench/round11_after_fix.py     # -> artifacts/round11/after_fix/

Round 11 found that `passage_of` could not read a connector's stored prompt, so the three signals
that read the passage were missing from every connector certificate. This scores the same stored
answers with them present. Nothing is asked of a model, and the registered results stay as they are.
These unseen questions have been looked at once already, so this is a second look at them, reported
as that.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round11_second_model as round11  # noqa: E402

AFTER = Path("artifacts/round11/after_fix")
VIEWS = ("3b_probabilities", "3b_text")
PASSAGE_SIGNALS = {"grounding", "grounding_contradicted", "not_in_passage"}


def main() -> None:
    AFTER.mkdir(parents=True, exist_ok=True)
    round11.OUT, round11.VIEWS = AFTER, AFTER / "views"
    original_prepare = round11.prepare

    def prepare(view: str, kind: str, parts: dict) -> Path:
        if view != "3b_probabilities":
            return original_prepare(view, kind, parts)
        folder = round11.VIEWS / view  # the stored answers, certified afresh beside the originals
        folder.mkdir(parents=True, exist_ok=True)
        for part in parts:
            if not (folder / f"{kind}.{part}.jsonl").exists():
                shutil.copyfile(round11.THREE / f"{kind}.{part}.jsonl", folder / f"{kind}.{part}.jsonl")
        return folder

    round11.prepare = prepare
    for view in VIEWS:
        report = round11.measure(view, "passage")
        missing = PASSAGE_SIGNALS - set(report["weights"])
        if missing:
            raise SystemExit(f"{view}: still without {sorted(missing)}")
    summary = {view: json.loads((AFTER / f"report_{view}_passage.json").read_text(encoding="utf-8")) for view in VIEWS}
    (AFTER / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

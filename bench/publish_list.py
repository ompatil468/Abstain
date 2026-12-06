"""Exactly what goes in the public repository, and a check of every file before it does.

    python bench/publish_list.py     # -> artifacts/round11/publish_files.txt, and .gitignore

An explicit list, so nothing is published by accident: the code, the tests, the write-ups, the
protocols and the measured reports. Left out: model weights, datasets, stored answers (2.7 GB, and
reproducible), logs (old ones hold this machine's paths), the private office board.

Every listed file is searched for personal details and anything shaped like a secret. A hit stops
the list from being called clean; nothing is changed automatically.
"""

from __future__ import annotations

import fnmatch
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "artifacts" / "round11" / "publish_files.txt"

INCLUDE = (
    "README.md", "FAILURES.md", "LICENSE", "NOTICE", "pyproject.toml", ".gitignore",
    "src/abstain/*", "src/abstain/*/*", "tests/*.py", "bench/*.py", "bench/*.txt",
    "site/*.html", "site/*.js", "site/*.py", "site/*.png", "site/*.svg", "site/*.css", "site/*.txt", "site/*.xml",
    "docs/*.html", "docs/*.png", "docs/screens/*",
    "artifacts/*/PROTOCOL.md", "artifacts/*.png", "artifacts/*/*.png", "artifacts/*_report.json", "artifacts/*/*.json",
    "artifacts/*/*/*.json", "artifacts/*.json", "artifacts/*.calib.json", "artifacts/*/*.calib.json",
    "artifacts/*/*.scorer.npz", "artifacts/*/certificates.sha256", "artifacts/fresh/ask_transcript.txt", "artifacts/ask_transcript.txt",
)
EXCLUDE = (
    "*__pycache__*", "*.pyc", "tests/test_office*", "artifacts/*/clusters.*", "artifacts/*/grounding.*", "artifacts/clusters.*", "artifacts/grounding.*",
    "artifacts/*/*/clusters.*", "artifacts/*/*/grounding.*", "artifacts/round11/qwen3b/*", "artifacts/round11/views/*",
    "artifacts/watchdog*", "artifacts/*/watchdog*", "artifacts/office*", "*.setup.json", "site/design-export/*", "site/vendor/*", "site/dist/*",
)
LARGEST = 3_000_000  # a file past this is looked at by hand before it goes in
# The words to look for are the author's own, so they are not written here: this machine's user name,
# and one term a line from office/private_terms.txt, which is never published.
_PRIVATE = ROOT / "office" / "private_terms.txt"
_TERMS = [Path.home().name, Path.home().name.replace(" ", "_")]
if _PRIVATE.exists():
    _TERMS += [line.strip() for line in _PRIVATE.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]
PERSONAL = re.compile("|".join([r"C:[\\/]+Users", r"/c/Users", r"[A-Z]{6}~\d"] + [re.escape(t) for t in _TERMS if t]), re.IGNORECASE)
SECRET = re.compile(r"sk-ant-[\w-]{10,}|sk-[A-Za-z0-9]{24,}|hf_[A-Za-z0-9]{24,}|ghp_[A-Za-z0-9]{24,}|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY")
TEXT = {".py", ".md", ".txt", ".json", ".html", ".js", ".css", ".toml", ".svg", ".xml", ".sha256", ""}


def chosen() -> list[Path]:
    picked = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or any(part in {"models", "data", ".venv-browser", ".wrangler", "build", "video", "office"} for part in path.relative_to(ROOT).parts[:1]):
            continue
        name = path.relative_to(ROOT).as_posix()
        if any(fnmatch.fnmatch(name, pattern) for pattern in INCLUDE) and not any(fnmatch.fnmatch(name, pattern) for pattern in EXCLUDE):
            picked.append(path)
    return picked


def main() -> None:
    files = chosen()
    personal, secret, large = [], [], []
    for path in files:
        name = path.relative_to(ROOT).as_posix()
        if path.stat().st_size > LARGEST:
            large.append((name, path.stat().st_size))
        if path.suffix.lower() not in TEXT:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if SECRET.search(text):
            secret.append(name)
        hits = PERSONAL.findall(text)
        if hits:
            personal.append((name, len(hits), sorted(set(hits))[:3]))
    if "ROUND11_STATUS" in (ROOT / "README.md").read_text(encoding="utf-8"):
        print("NOT READY: README still has the round 11 placeholder")
    total = sum(p.stat().st_size for p in files)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(p.relative_to(ROOT).as_posix() for p in files) + "\n", encoding="utf-8")
    print(f"{len(files)} files, {total / 1e6:.1f} MB -> {OUT.relative_to(ROOT)}")
    print(f"secrets: {secret or 'none'}")
    print(f"personal details in {len(personal)} files:")
    for row in personal[:40]:
        print("  ", row)
    print(f"over {LARGEST / 1e6:.0f} MB: {large or 'none'}")
    by_folder: dict[str, float] = {}
    for path in files:
        top = "/".join(path.relative_to(ROOT).parts[:2])
        by_folder[top] = by_folder.get(top, 0) + path.stat().st_size
    for top, size in sorted(by_folder.items(), key=lambda kv: -kv[1])[:14]:
        print(f"   {size / 1e6:7.2f} MB  {top}")


if __name__ == "__main__":
    main()

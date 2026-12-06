"""The round-10 results page is built from the proof's files, and shows their numbers."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROOF = ROOT / "artifacts" / "round10" / "proof.json"


def _builder():
    spec = importlib.util.spec_from_file_location("build_results", ROOT / "site" / "build_results.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pct_formats_and_handles_missing():
    pct = _builder().pct
    assert pct(0.0760) == "7.6%"
    assert pct(0.0760, 2) == "7.60%"
    assert pct(float("nan")) == "–"


@pytest.mark.skipif(not PROOF.exists(), reason="round 10 proof not run here")
def test_page_carries_the_checked_numbers(tmp_path):
    import json

    out = _builder().build(ROOT / "artifacts", tmp_path / "results.html")
    page = out.read_text(encoding="utf-8")
    check = json.loads((ROOT / "artifacts" / "round10" / "check_squad_open_fresh_on_squad_open_fresh3.json").read_text())
    assert f'{100 * check["risk"]:.2f}%' in page
    assert f'{check["answered"]:,}' in page
    assert check["verdict"].lower() in page
    assert "{" not in page.split("<body>")[1]  # every placeholder filled


ROUND12 = ROOT / "artifacts" / "round12" / "report.json"


@pytest.mark.skipif(not (PROOF.exists() and ROUND12.exists()), reason="round 12 not run here")
def test_page_carries_round_12_from_its_report(tmp_path):
    import json

    builder = _builder()
    page = builder.build(ROOT / "artifacts", tmp_path / "results.html").read_text(encoding="utf-8")
    reports = json.loads(ROUND12.read_text(encoding="utf-8"))["reports"]
    for view, label in (("ollama", "qwen2.5:3b in Ollama"), ("ollama_text", "qwen2.5:3b in Ollama, text only")):
        for kind, name in builder.KIND_NAMES.items():
            report = reports[f"{view}/{kind}"]
            assert f"{label}, {name}<small>" in page
            assert f'<td>{report["auroc"]:.3f}</td>' in page
            assert f'<b>{builder.pct(report["partitions"]["0.20"]["answered"])}</b>' in page

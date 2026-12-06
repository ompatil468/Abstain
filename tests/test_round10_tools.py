"""Round 9's pilot test and round 10's proof: the parts that decide, on numbers written here.

No model and no store: the McNemar test, and how bench/round10_proof.py reads a broken promise
and hypothesis H1 off the partitions' results.
"""

import json

import pytest

from test_round4_tools import load_script


def row(full, cheap, refuted=0.0):
    return {"fused": {"answered": full, "refuted": refuted}, "fused_cheap": {"answered": cheap, "refuted": 0.0}}


def report(rows):
    return {"promises": {f"{a:.2f}": r for a, r in rows.items()}}


def test_mcnemar_exact_matches_the_binomial_tail():
    pilot = load_script("round9_pilot")
    assert pilot.mcnemar_exact(0, 0) == 1.0
    # 8 against 1: two-sided tail of Binomial(9, 1/2) at 1 is 2 * 10/512
    assert pilot.mcnemar_exact(8, 1) == pytest.approx(20 / 512)
    assert pilot.mcnemar_exact(1, 8) == pilot.mcnemar_exact(8, 1)
    assert pilot.mcnemar_exact(5, 5) == 1.0


def test_a_promise_counts_as_broken_only_past_five_partitions_in_fifty():
    proof = load_script("round10_proof")
    sets = {
        "kept": report({0.05: row(0.5, 0.5, refuted=5 / 50), 0.10: row(0.8, 0.8), 0.20: row(0.9, 0.9)}),
        "broken": report({0.05: row(0.5, 0.5, refuted=6 / 50), 0.10: row(0.8, 0.8), 0.20: row(0.9, 0.9)}),
    }
    judged = proof.judge(sets, None, 50)
    assert judged["broken_promises"] == {"kept": [], "broken": ["0.05"]}
    assert judged["any_promise_broken"]
    # with five partitions (the dry run) the limit scales to half a partition, so one refuted is too many
    dry = report({0.05: row(0.5, 0.5, refuted=1 / 5), 0.10: row(0.8, 0.8), 0.20: row(0.9, 0.9)})
    assert proof.judge({"dry": dry}, None, 5)["broken_promises"] == {"dry": ["0.05"]}


def test_h1_holds_only_within_one_point_on_every_set_at_both_promises():
    proof = load_script("round10_proof")
    close = report({0.10: row(0.600, 0.590), 0.20: row(0.800, 0.795)})
    far = report({0.10: row(0.600, 0.585), 0.20: row(0.800, 0.800)})
    assert proof.judge({"a": close}, None, 50)["h1_holds"]
    judged = proof.judge({"a": close, "b": far}, None, 50)
    assert not judged["h1_holds"]
    assert judged["h1_coverage_lost_by_cheap"]["b"][0.10] == pytest.approx(0.015)


def test_the_proof_reads_round_nines_verdict(tmp_path, monkeypatch):
    proof = load_script("round10_proof")
    monkeypatch.setattr(proof, "ARTIFACTS", tmp_path)
    with pytest.raises(SystemExit, match="round 9 has not decided"):
        proof.stores_folder()
    (tmp_path / "round9").mkdir()
    verdict = tmp_path / "round9" / "pilot.json"
    verdict.write_text(json.dumps({"verdict": {"qualifies": False}}), encoding="utf-8")
    assert proof.stores_folder() == (tmp_path, "models/Qwen2.5-1.5B-Instruct")
    verdict.write_text(json.dumps({"verdict": {"qualifies": True}}), encoding="utf-8")
    folder, model = proof.stores_folder()
    assert folder.name == "3b" and "3B" in model

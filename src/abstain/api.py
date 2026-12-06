"""The few lines most uses need: load a certificate, then ask.

    import abstain

    ai = abstain.load("squad-passage-5")            # the model, the score and the threshold it certifies
    answer = ai.ask("Who designed the main facade?", context=passage)
    print(answer)                                    # the answer, or a refusal
    print(ai.guarantee)                              # what was promised, and on what

A certificate holds for one kind of question and one score. `load` rebuilds that score from the
file saved beside the certificate, refusing a file whose digest is not the one certified, and
refuses a lookup for a certificate calibrated on passages handed over (or the reverse) before any
model is loaded. `abstain ask` on the command line is built on the same function.

`load` takes a file or the name of a certificate shipped with the package (`SHIPPED`). A shipped
certificate that has been measured failing says so in `ai.guarantee` and in a warning.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

__all__ = ["CertificateError", "SHIPPED", "certificate_path", "load", "scorer_for_certificate"]

# Written by bench/package_certificates.py, from the certificates of the fresh test.
SHIPPED = ("squad-passage-5", "squad-passage-3")


class CertificateError(ValueError):
    """A certificate that cannot be served as asked."""


_JUDGES: dict[tuple, object] = {}


def _shared_judge(name: str, device: str):
    """One entailment judge for each model and device in this process, however many certificates use it.

    Loading several certificates used to load the judge once for each, about 1 GB apiece. The judge
    keeps nothing between questions, so one serves them all and gives the same judgements.
    """
    from abstain.entailment import NLIEntailment

    key = (NLIEntailment, name, device)
    if key not in _JUDGES:
        _JUDGES[key] = NLIEntailment(name, device=device)
    return _JUDGES[key]


def certificate_path(certificate: str | Path) -> Path:
    """The file of a certificate given by path or by the name it ships under."""
    if str(certificate) in SHIPPED:
        return Path(__file__).resolve().parent / "certificates" / f"{certificate}.calib.json"
    return Path(certificate).expanduser()


def scorer_for_certificate(certificate: dict, folder: Path, reader):
    """Rebuild the scorer a certificate was issued for, and its digest if it has one.

    A threshold is only meaningful for the score it was calibrated on, so the scorer is read
    from the certificate instead of assumed. A fitted scorer is loaded from the file saved
    beside the certificate; a fixed one is rebuilt from its name. The entailment model is only
    constructed if the scorer uses it.
    """
    from abstain.scorers import Fused, file_digest, fixed_scorer
    from abstain.scorers.cascade import EarlyDecisions, is_early_decisions

    name = certificate.get("scorer", "semantic_entropy")
    if name == "verbalized_confidence":
        raise CertificateError("`ask` does not collect self-ratings; certify another scorer")
    scorer_file = certificate.get("scorer_file")
    if scorer_file:
        path = Path(folder) / scorer_file
        if not path.exists():
            raise CertificateError(f"the certificate needs its fitted scorer, {path}, which is missing")
        digest = file_digest(path)
        if digest != certificate.get("scorer_sha256"):
            raise CertificateError(f"{path} is not the scorer this certificate was issued for")
        try:
            if is_early_decisions(path):  # a rule naming two saved scores, each checked in turn
                return EarlyDecisions.load(path, lambda member: fixed_scorer(member, reader)), digest
        except ValueError as exc:
            raise CertificateError(str(exc)) from exc
        return Fused.load(path, lambda member: fixed_scorer(member, reader)), digest
    try:
        return fixed_scorer(name, reader), None
    except KeyError as exc:
        raise CertificateError(f"certificate is for scorer {name!r}, which `ask` cannot rebuild: {exc}") from exc


def load(certificate: str | Path, *, lookup=None, model: str | None = None, device: str | None = None,
         nli_model: str | None = None, nli_device: str = "cpu", k: int = 10):
    """An `Abstainer` ready to answer or refuse under a saved certificate.

    `lookup` is needed exactly when the certificate was calibrated on looked-up passages: the
    name of the corpus it was calibrated over ("squad", "sciq", "trivia") or any object with a
    `find(question)` that returns a `retrieval.Lookup`. `model` defaults to the one the
    certificate names: one from `abstain setup` also says how to reach it, and every shipped
    certificate was issued for one model. The entailment judge runs on the processor by default:
    one question needs a few dozen judgements, and on a small card the language model has
    already taken the memory a second model would need.
    """
    from abstain.abstainer import LOOKED_UP, Abstainer, _model_id
    from abstain.cli import DEFAULT_MODEL, DEFAULT_NLI
    from abstain.generators import HFBackend
    from abstain.generators.hf import CLOSED_EXAMPLES
    from abstain.generators.remote import from_spec
    from abstain.scorers import SecondReader

    path = certificate_path(certificate)
    payload = json.loads(path.read_text(encoding="utf-8"))
    looked_up = payload.get("passage") == LOOKED_UP
    if looked_up and lookup is None:
        raise CertificateError(
            "this certificate was calibrated on questions whose passage was looked up; pass "
            "lookup='squad' (or 'sciq', or 'trivia': the corpus it was calibrated over)"
        )
    if lookup is not None and not looked_up:
        raise CertificateError(
            "this certificate was calibrated on questions that came with their passage; "
            "it promises nothing about passages that are looked up"
        )
    if isinstance(lookup, str):
        from abstain.retrieval import CORPORA

        lookup = CORPORA[lookup]()
    reader = SecondReader(lambda: _shared_judge(nli_model or DEFAULT_NLI, nli_device))
    scorer, digest = scorer_for_certificate(payload, path.parent, reader)
    connector = payload.get("connector") or {}
    if connector.get("provider", "hf") != "hf":
        if model and _model_id(model) != _model_id(connector["model"]):
            raise CertificateError(
                f"this certificate was issued for {connector['model']}; it says nothing about {model}"
            )
        backend = from_spec(connector)
    else:
        # the same prompts the calibration records were generated with
        backend = HFBackend(model or connector.get("model") or DEFAULT_MODEL, device=device,
                            closed_examples=CLOSED_EXAMPLES)
    ai = Abstainer(backend, scorer, k=payload.get("k", k), scorer_digest=digest, lookup=lookup)
    ai.load_calibration(path)
    if ai.note:
        warnings.warn(ai.note, stacklevel=2)
    return ai

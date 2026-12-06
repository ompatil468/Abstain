"""Integration tests that need the real local model.

Skipped automatically when the model is not present or no graphics card is
visible, so the fast suite stays model-free. Run them after changing anything in `generators/hf.py`:

    pytest tests/test_backend_integration.py -v
"""

from pathlib import Path

import numpy as np
import pytest

MODEL = Path("models/Qwen2.5-1.5B-Instruct")
pytestmark = pytest.mark.skipif(
    not (MODEL / "model.safetensors").exists(),
    reason="local model not downloaded",
)


@pytest.fixture(scope="module", autouse=True)
def a_graphics_card():
    """These tests are for the card. On the processor the model takes over 6 GB, more than a small machine has free."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("the real-model tests need a graphics card: on the processor the model takes over 6 GB")


@pytest.fixture(scope="module")
def backend():
    from abstain.generators import HFBackend

    return HFBackend(str(MODEL), max_new_tokens=16, sample_batch_size=3)


QUESTION = "What is the capital of France?"


class TestTokenLogprobs:
    @pytest.mark.parametrize("sample", [False, True], ids=["greedy", "sampled-T1.3"])
    def test_recorder_matches_the_library_scores(self, backend, sample):
        """`_ChosenLogprobs` exists only to avoid retaining vocabulary-wide logits.

        It must return the same numbers as transformers' own
        `compute_transition_scores` over the raw logits. The sampled case runs at
        temperature 1.3 on purpose: if the recorder were reading scores after the
        temperature warper, the two would disagree here and nowhere else.
        """
        import torch

        from abstain.generators.hf import _ChosenLogprobs

        inputs = backend._encode(backend.build_prompt("Name any city in Europe."))
        recorder = _ChosenLogprobs(torch)
        torch.manual_seed(11)
        with torch.inference_mode():
            out = backend.model.generate(
                **inputs,
                do_sample=sample,
                temperature=1.3 if sample else None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                num_return_sequences=4 if sample else 1,
                max_new_tokens=12,
                return_dict_in_generate=True,
                output_logits=True,
                logits_processor=[recorder],
                pad_token_id=backend.tokenizer.eos_token_id,
            )
            reference = backend.model.compute_transition_scores(
                out.sequences, out.logits, normalize_logits=True
            )
            mine = recorder.finish(out.sequences[:, -1], out.sequences.shape[0])

        assert mine.shape == reference.shape
        finite = torch.isfinite(reference)
        assert finite.any()
        assert torch.allclose(
            mine[finite].float(), reference[finite].float(), atol=2e-3
        ), (mine[finite][:5], reference[finite][:5])

    def test_logprobs_are_valid_log_probabilities(self, backend):
        gen = backend.greedy(backend.build_prompt(QUESTION), with_hidden_state=False)
        assert gen.token_logprobs
        assert all(lp <= 1e-6 for lp in gen.token_logprobs)
        assert np.isfinite(gen.mean_logprob)

    def test_one_logprob_per_kept_token(self, backend):
        samples = backend.generate(
            backend.build_prompt("Name any city in Europe."), n=5, temperature=1.0, seed=2
        )
        for g in samples:
            ids = backend.tokenizer(g.raw_text, add_special_tokens=False)["input_ids"]
            # decoding then re-encoding can merge a token or two; the counts must
            # still be close, which catches an off-by-one-step recorder outright
            assert abs(len(ids) - g.n_tokens) <= 2, (g.raw_text, len(ids), g.n_tokens)

    def test_raw_text_is_kept_alongside_the_trimmed_answer(self, backend):
        gen = backend.greedy(backend.build_prompt(QUESTION), with_hidden_state=False)
        assert gen.raw_text is not None
        assert gen.text in gen.raw_text or gen.text == gen.raw_text


class TestDecodingIsUndistorted:
    def test_greedy_follows_the_raw_distribution_on_a_passage(self, backend):
        """The checkpoint's default repetition penalty must not be in effect.

        That penalty down-weights tokens already present in the prompt, which on a
        passage-based question means the answer itself. With it neutralised, the
        first greedy token is simply the argmax of the model's own next-token
        logits.
        """
        import torch

        passage = (
            "The Amazon River in South America is the largest river by discharge "
            "volume of water in the world. Its source is in the Andes of Peru."
        )
        prompt = backend.build_prompt("In which mountain range is the source?", passage)
        inputs = backend._encode(prompt)
        with torch.inference_mode():
            raw = backend.model(**inputs).logits[0, -1, :]
            out = backend.model.generate(
                **inputs,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                max_new_tokens=1,
                pad_token_id=backend.tokenizer.eos_token_id,
            )
        assert out[0, -1].item() == raw.argmax().item()

        ours = backend.greedy(prompt, with_hidden_state=False)
        first = backend.tokenizer.decode([raw.argmax().item()]).strip()
        assert ours.text.startswith(first), (ours.text, first)

    def test_default_checkpoint_config_would_have_distorted_it(self, backend):
        # documents why the override exists; if a future checkpoint drops the
        # penalty this simply stops being interesting
        penalty = getattr(backend.model.generation_config, "repetition_penalty", 1.0)
        assert penalty is None or penalty >= 1.0


class TestChunkedSampling:
    def test_returns_exactly_k_samples_across_chunks(self, backend):
        # sample_batch_size=3 with n=10 exercises uneven chunking (3+3+3+1)
        samples = backend.generate(
            backend.build_prompt(QUESTION), n=10, temperature=1.0, seed=0
        )
        assert len(samples) == 10
        assert all(s.token_logprobs for s in samples)

    def test_chunks_are_not_identical(self, backend):
        """The seed must advance per chunk, or every chunk repeats the first.

        That failure mode is invisible -- it just makes the model look far more
        certain than it is, which is exactly the bias this project exists to remove.
        """
        hot = backend.generate(
            backend.build_prompt("Name any city in Europe."),
            n=9,
            temperature=1.5,
            seed=123,
        )
        first_chunk = {g.text for g in hot[:3]}
        later = {g.text for g in hot[3:]}
        assert len(first_chunk | later) > len(first_chunk), (
            f"all chunks collapsed to the same answers: {[g.text for g in hot]}"
        )

    def test_seeding_is_reproducible(self, backend):
        prompt = backend.build_prompt("Name any city in Europe.")
        a = [g.text for g in backend.generate(prompt, n=6, temperature=1.2, seed=7)]
        b = [g.text for g in backend.generate(prompt, n=6, temperature=1.2, seed=7)]
        assert a == b

    def test_greedy_is_deterministic_and_unchunked(self, backend):
        prompt = backend.build_prompt(QUESTION)
        a = backend.greedy(prompt, with_hidden_state=False)
        b = backend.greedy(prompt, with_hidden_state=False)
        assert a.text == b.text


class TestMemoryPlanning:
    def test_headroom_is_measured_at_load(self, backend):
        assert backend.headroom_bytes is not None and backend.headroom_bytes > 0

    def test_longer_prompts_get_smaller_chunks(self, backend):
        short = backend._chunk_size(60, 32)
        long = backend._chunk_size(900, 32)
        assert 1 <= long <= short <= backend.sample_batch_size

    def test_a_long_passage_still_returns_every_sample(self, backend):
        passage = " ".join(["The river Seine flows through Paris, the capital of France."] * 45)
        prompt = backend.build_prompt(QUESTION, passage)
        samples = backend.generate(prompt, n=6, temperature=1.0, seed=3)
        assert len(samples) == 6


class TestHiddenState:
    def test_shape_matches_model_width(self, backend):
        gen = backend.greedy(backend.build_prompt(QUESTION), with_hidden_state=True)
        assert gen.hidden_state is not None
        assert gen.hidden_state.shape == (backend.model.config.hidden_size,)
        assert np.all(np.isfinite(gen.hidden_state))

    def test_early_exit_hook_matches_the_full_forward_pass(self, backend):
        """The hook path stops halfway up the network to save memory.

        It must return the same vector as asking the model for all hidden states
        and indexing the layer, or the probe is trained on something else.
        """
        import torch

        prompt = backend.build_prompt(QUESTION)
        via_hook = backend._hidden_state(prompt, "Paris")
        full = backend._encode(prompt + "Paris")
        with torch.inference_mode():
            out = backend.model.model(**full, output_hidden_states=True)
        reference = out.hidden_states[backend.hidden_layer][0, -1, :].float().cpu().numpy()
        assert np.allclose(via_hook, reference, atol=1e-4)

    def test_hook_is_removed_after_use(self, backend):
        backend._hidden_state(backend.build_prompt(QUESTION), "Paris")
        layer = backend.model.model.layers[backend.hidden_layer]
        assert len(layer._forward_pre_hooks) == 0

    def test_layer_is_mid_stack_by_default(self, backend):
        assert backend.hidden_layer == backend.model.config.num_hidden_layers // 2

    def test_different_questions_give_different_states(self, backend):
        a = backend.greedy(backend.build_prompt(QUESTION), with_hidden_state=True)
        b = backend.greedy(
            backend.build_prompt("What is the boiling point of water?"),
            with_hidden_state=True,
        )
        assert not np.allclose(a.hidden_state, b.hidden_state)


class TestLookedUpPassage:
    """The live path with a lookup: the real model reads a paragraph nobody handed it."""

    PARAGRAPHS = [
        "The Hubble Space Telescope was launched into low Earth orbit in 1990 aboard the Space Shuttle Discovery.",
        "The Denver Broncos defeated the Carolina Panthers to win Super Bowl 50 in Santa Clara.",
        "Genghis Khan founded the Mongol Empire, which became the largest contiguous empire in history.",
    ]

    def test_a_question_asked_alone_is_answered_from_the_paragraph_found_for_it(self, backend):
        from abstain.abstainer import Abstainer
        from abstain.retrieval import Paragraphs
        from abstain.scorers import LexicalDiversity
        from conftest import make_record

        graded = []
        for i in range(300):  # disagreeing samples are the wrong answers
            wrong = i % 4 == 0
            texts = ("a", "b", "c", "d") if wrong else ("a", "a", "a", "a")
            graded.append(make_record(qid=f"q{i}", correct=not wrong, sample_texts=texts))
        ab = Abstainer(backend, LexicalDiversity(), k=4, lookup=Paragraphs(self.PARAGRAPHS))
        ab.calibrate(graded, alpha=0.10, delta=0.10)

        answer = ab.ask("In what year was the Hubble Space Telescope launched?")
        assert answer.lookup.index == 0 and answer.lookup.score > answer.lookup.runner_up
        assert answer.answered and "1990" in answer.text
        assert len(answer.samples) == 4 and all("1990" in s for s in answer.samples)


class TestSamplesDrawnLater:
    """The lazy live path draws the samples after the answer; they must be the joint loop's."""

    PROMPTS = ["Name any city in Europe.", "Name a colour of the rainbow.", "Name a planet."]

    def test_samples_without_the_answer_match_the_joint_loop(self, backend):
        prompts = [backend.build_prompt(p) for p in self.PROMPTS]
        seeds = [101, 202, 303]
        joint = backend.answer_and_sample_many(prompts, n=6, seeds=seeds, with_hidden_state=False)
        later = backend.sample_many(prompts, n=6, seeds=seeds)
        same = sum(a.text == b.text for (_, together), alone in zip(joint, later) for a, b in zip(together, alone))
        # the same seeded draws; a differently shaped batch may round a near-tie the other way
        assert same >= 16, [([s.text for s in t], [s.text for s in a]) for (_, t), a in zip(joint, later)]
        assert all(len(alone) == 6 for alone in later)

    def test_the_answer_alone_is_the_joint_loops_answer(self, backend):
        prompts = [backend.build_prompt(p) for p in self.PROMPTS]
        alone = backend.answer_and_sample_many(prompts, n=0, seeds=[1, 2, 3])
        joint = backend.answer_and_sample_many(prompts, n=6, seeds=[1, 2, 3])
        assert [g.text for g, s in alone] == [g.text for g, _ in joint]
        assert all(s == [] and g.hidden_state is not None for g, s in alone)

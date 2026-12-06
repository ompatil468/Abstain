"""The shared decode loop, checked on a toy model that runs on the CPU in seconds.

The real model needs the GPU; these tests need only its tokenizer. A four-layer
network with random weights and the same architecture (grouped-query attention,
rotary positions, the same chat template) is built once, and the batched generator
is held to the plain one: same greedy tokens, same log-probabilities, same
activations, whatever shared the batch.

    pytest tests/test_generator_cpu.py -v
"""

from pathlib import Path

import numpy as np
import pytest

TOKENIZER = Path("models/Qwen2.5-1.5B-Instruct")
pytestmark = pytest.mark.skipif(
    not (TOKENIZER / "tokenizer.json").exists(), reason="local tokenizer not downloaded"
)

PASSAGES = [
    "The treaty was signed in Vienna in 1815.",
    "Honey bees communicate through a movement known as the waggle dance, which Karl von "
    "Frisch decoded. " * 3,
    "",
    "The city's tram network closed in 1961 because of falling passenger numbers, and most "
    "of its routes were replaced by diesel buses. " * 6,
    "Mount Kosciuszko is the highest mountain on the Australian mainland.",
]
QUESTIONS = [
    "Where was the treaty signed?",
    "Who decoded the waggle dance?",
    "What is the capital of France?",
    "Why did the tram network close?",
    "What is the highest mountain in Australia?",
]


@pytest.fixture(scope="module")
def backend(tmp_path_factory):
    import torch
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    from abstain.generators import HFBackend

    folder = tmp_path_factory.mktemp("toy-qwen")
    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER))
    tokenizer.save_pretrained(folder)
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=len(tokenizer), hidden_size=48, intermediate_size=96, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
        # wide enough that the most likely token wins by a margin float noise cannot close
        initializer_range=0.1, tie_word_embeddings=True,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )
    Qwen2ForCausalLM(config).save_pretrained(folder)
    return HFBackend(str(folder), device="cpu", max_new_tokens=6, sample_max_new_tokens=4)


@pytest.fixture(scope="module")
def prompts(backend):
    return [backend.build_prompt(q, p) for q, p in zip(QUESTIONS, PASSAGES)]


def texts(generations):
    return [g.raw_text for g in generations]


class TestGreedyAnswer:
    def test_matches_the_plain_generator_token_for_token(self, backend, prompts):
        """Left padding, the shared prompt cache and the position ids all have to be
        right for a batch of unequal prompts to decode exactly as each would alone."""
        batched = backend.answer_and_sample_many(prompts, n=3, seeds=[1, 2, 3, 4, 5])
        for prompt, (greedy, _) in zip(prompts, batched):
            reference = backend.generate(prompt, n=1, temperature=0.0)[0]
            assert greedy.raw_text == reference.raw_text
            assert greedy.token_logprobs == pytest.approx(reference.token_logprobs, abs=1e-3)

    def test_greedy_many_matches_it_too(self, backend, prompts):
        alone = [backend.generate(p, n=1, temperature=0.0, max_new_tokens=5)[0] for p in prompts]
        together = backend.greedy_many(prompts, max_new_tokens=5)
        assert texts(together) == texts(alone)

    def test_results_come_back_in_the_order_asked(self, backend, prompts):
        # batches are packed shortest prompt first; the caller must not see that
        forward = backend.answer_and_sample_many(prompts, n=2, seeds=[1, 2, 3, 4, 5])
        backward = backend.answer_and_sample_many(prompts[::-1], n=2, seeds=[5, 4, 3, 2, 1])
        assert [g.raw_text for g, _ in forward] == [g.raw_text for g, _ in backward][::-1]


class TestSamples:
    def test_a_question_draws_the_same_samples_whoever_shares_its_batch(self, backend, prompts):
        alone = backend.answer_and_sample(prompts[0], n=5, seed=11)
        in_company = backend.answer_and_sample_many(prompts[:4], n=5, seeds=[11, 12, 13, 14])[0]
        other_company = backend.answer_and_sample_many(
            [prompts[4], prompts[0]], n=5, seeds=[99, 11]
        )[1]
        assert texts(alone[1]) == texts(in_company[1]) == texts(other_company[1])

    def test_the_seed_decides_the_samples(self, backend, prompts):
        a = backend.answer_and_sample(prompts[0], n=6, seed=1)[1]
        b = backend.answer_and_sample(prompts[0], n=6, seed=1)[1]
        c = backend.answer_and_sample(prompts[0], n=6, seed=2)[1]
        assert texts(a) == texts(b)
        assert texts(a) != texts(c)

    def test_samples_are_shorter_than_answers_and_carry_true_logprobs(self, backend, prompts):
        greedy, samples = backend.answer_and_sample(prompts[1], n=8, seed=3)
        assert len(samples) == 8
        assert greedy.n_tokens <= 6 and all(s.n_tokens <= 4 for s in samples)
        # log-probabilities are of the model's own distribution: never positive, and
        # the greedy path is at least as likely per step as any sampled first token
        assert all(lp <= 0 for s in samples for lp in s.token_logprobs)
        assert all(s.token_logprobs[0] <= greedy.token_logprobs[0] + 1e-6 for s in samples)

    def test_temperature_changes_what_is_drawn_not_what_is_recorded(self, backend, prompts):
        """Uncertainty must not become a function of the sampling settings."""
        cold = backend.answer_and_sample(prompts[0], n=6, seed=5, temperature=1e-4)[1]
        greedy = backend.generate(prompts[0], n=1, temperature=0.0, max_new_tokens=4)[0]
        # a near-zero temperature reproduces the greedy path, with the same raw numbers
        for sample in cold:
            assert sample.raw_text == greedy.raw_text
            assert sample.token_logprobs == pytest.approx(greedy.token_logprobs, abs=1e-3)


class TestActivations:
    def reference(self, backend, prompt, limit=6):
        """Greedy decoding the slow, obvious way: no cache, no batch, one token at a time.

        Returns the answer's token ids and the residual stream at the probe layers
        after the answer -- or, for an answer that ran into the length limit, before
        its final token, since no pass is run for a token nothing will follow.
        """
        import torch

        ids = backend._encode(prompt)["input_ids"]
        answer, stopped = [], False
        with torch.inference_mode():
            for _ in range(limit):
                token = int(backend.model(ids).logits[0, -1].argmax())
                if token in backend._eos_ids:
                    stopped = True
                    break
                answer.append(token)
                ids = torch.cat([ids, torch.tensor([[token]])], dim=1)
            read_at = ids if stopped else ids[:, :-1]
            out = backend.model.model(read_at, output_hidden_states=True)
        state = np.concatenate([out.hidden_states[layer][0, -1].numpy() for layer in backend.probe_layers])
        return answer, state

    def test_the_stored_state_is_the_state_after_the_answer(self, backend, prompts):
        results = backend.answer_and_sample_many(prompts, n=2, seeds=[1, 2, 3, 4, 5])
        for prompt, (greedy, _) in zip(prompts, results):
            answer, expected = self.reference(backend, prompt)
            assert greedy.raw_text == backend.tokenizer.decode(answer, skip_special_tokens=True).strip()
            assert greedy.hidden_state.shape == (2 * 48,)
            assert np.allclose(greedy.hidden_state, expected, atol=2e-3)

    def test_two_layers_are_read_and_they_differ(self, backend, prompts):
        greedy, _ = backend.answer_and_sample(prompts[0], n=1, seed=0)
        assert backend.probe_layers == (2, 3)
        assert not np.allclose(greedy.hidden_state[:48], greedy.hidden_state[48:])

    def test_activations_can_be_skipped(self, backend, prompts):
        greedy, _ = backend.answer_and_sample(prompts[0], n=1, seed=0, with_hidden_state=False)
        assert greedy.hidden_state is None


class TestYesNo:
    def test_batched_equals_single(self, backend, prompts):
        together = backend.yes_no_many(prompts)
        for prompt, (log_yes, log_no, hidden) in zip(prompts, together):
            single_yes, single_no, single_hidden = backend.yes_no(prompt)
            assert log_yes == pytest.approx(single_yes, abs=1e-3)
            assert log_no == pytest.approx(single_no, abs=1e-3)
            assert np.allclose(hidden, single_hidden, atol=2e-3)

    def test_reads_the_next_token_distribution(self, backend, prompts):
        import torch

        log_yes, log_no, hidden = backend.yes_no(prompts[0])
        with torch.inference_mode():
            logits = backend.model(**backend._encode(prompts[0])).logits[0, -1]
        logp = torch.log_softmax(logits.float(), dim=-1)
        yes_ids = backend._option_ids(("Yes", "yes", "YES", " Yes"))
        assert log_yes == pytest.approx(float(torch.logsumexp(logp[yes_ids], dim=-1)), abs=1e-3)
        assert log_yes < 0 and log_no < 0
        assert np.exp(log_yes) + np.exp(log_no) <= 1.0 + 1e-6
        assert hidden.shape == (48,)

    def test_every_single_token_spelling_is_counted(self, backend):
        ids = backend._option_ids(("Yes", "yes", "YES", " Yes"))
        decoded = {backend.tokenizer.decode([i]) for i in ids}
        assert {"Yes", "yes", " Yes"} <= decoded

    def test_words_that_are_not_single_tokens_are_refused(self, backend):
        with pytest.raises(ValueError, match="single token"):
            backend._option_ids(("antidisestablishmentarianism",))


class TestMemoryFallbacks:
    """When a batch does not fit, the work is split -- never dropped, never reordered."""

    def test_an_out_of_memory_batch_is_split_into_smaller_ones(self, backend, prompts, monkeypatch):
        import torch

        expected = backend.answer_and_sample_many(prompts[:4], n=4, seeds=[1, 2, 3, 4])
        real, sizes = backend._decode_shared, []

        def cramped(batch, n_samples, *args, **kw):
            sizes.append((len(batch), n_samples))
            if len(batch) > 1:
                raise torch.OutOfMemoryError("too many questions at once")
            return real(batch, n_samples, *args, **kw)

        monkeypatch.setattr(backend, "_decode_shared", cramped)
        before = backend.oom_retries
        got = backend.answer_and_sample_many(prompts[:4], n=4, seeds=[1, 2, 3, 4])
        assert backend.oom_retries > before
        assert max(size for size, _ in sizes) == 4 and (1, 4) in sizes
        for (g_expected, s_expected), (g_got, s_got) in zip(expected, got):
            assert g_got.raw_text == g_expected.raw_text
            assert texts(s_got) == texts(s_expected)

    def test_a_single_question_falls_back_to_fewer_samples_per_pass(self, backend, prompts, monkeypatch):
        import torch

        real, sizes = backend._decode_shared, []

        def cramped(batch, n_samples, include_greedy, *args, **kw):
            sizes.append((n_samples, include_greedy))
            if n_samples > 3:
                raise torch.OutOfMemoryError("too many samples at once")
            return real(batch, n_samples, include_greedy, *args, **kw)

        monkeypatch.setattr(backend, "_decode_shared", cramped)
        greedy, samples = backend.answer_and_sample(prompts[0], n=6, seed=7)
        assert len(samples) == 6
        assert greedy.raw_text == backend.generate(prompts[0], n=1, temperature=0.0)[0].raw_text
        # the answer is decoded once; the second half of the samples goes without it
        assert sizes == [(6, True), (3, True), (3, False)]
        # and the two halves are different draws, not the same three twice
        assert texts(samples[:3]) != texts(samples[3:])

    def test_one_sequence_that_cannot_fit_is_an_error(self, backend, prompts, monkeypatch):
        import torch

        def never(*args, **kw):
            raise torch.OutOfMemoryError("nothing fits")

        monkeypatch.setattr(backend, "_decode_shared", never)
        with pytest.raises(torch.OutOfMemoryError, match="single sequence"):
            backend.answer_and_sample(prompts[0], n=1, seed=0)

    def test_cleanup_happens_and_the_budget_shrinks(self, backend, monkeypatch):
        import torch

        def explode():
            raise torch.OutOfMemoryError("boom")

        monkeypatch.setattr(backend, "_budget_bytes", 1000)
        before = backend.oom_retries
        assert backend._run_or_none(explode) is None
        assert backend.oom_retries == before + 1
        assert backend._budget_bytes == 800
        assert backend._run_or_none(lambda: "fine") == "fine"

    def test_other_errors_are_not_swallowed(self, backend):
        with pytest.raises(KeyError):
            backend._run_or_none(lambda: {}["missing"])


class TestBatchPacking:
    def test_without_a_budget_batches_are_filled_shortest_first(self, backend):
        batches = backend._pack([50, 10, 40, 20, 30], cost=None, limit=2)
        assert batches == [[1, 3], [4, 2], [0]]

    def test_a_budget_limits_a_batch_by_its_longest_prompt(self, backend, monkeypatch):
        monkeypatch.setattr(backend, "_budget_bytes", 100)
        cost = lambda longest, size: longest * size  # noqa: E731
        # 10+20 -> 20*2 = 40 fits; adding 30 -> 30*3 = 90 fits; adding 40 -> 160 does not
        assert backend._pack([40, 10, 30, 20, 50], cost, limit=8) == [[1, 3, 2], [0, 4]]

    def test_a_prompt_too_long_for_the_budget_still_gets_a_batch(self, backend, monkeypatch):
        monkeypatch.setattr(backend, "_budget_bytes", 100)
        assert backend._pack([500, 20], lambda longest, size: longest * size, limit=8) == [[1], [0]]


class TestPrompts:
    def test_a_passage_question_is_shown_worked_examples_first(self, backend):
        prompt = backend.build_prompt("Where was it signed?", "The treaty was signed in Vienna.")
        assert prompt.count("<|im_start|>user") == 4 and prompt.count("<|im_start|>assistant") == 4
        assert "You answer questions about a passage." in prompt
        assert prompt.rstrip().endswith("<|im_start|>assistant")
        last = prompt.rsplit("<|im_start|>user\n", 1)[1]
        assert last.startswith("The treaty was signed in Vienna.\n\nQuestion: Where was it signed?")

    def test_a_bare_question_gets_no_examples_unless_asked(self, backend):
        from abstain.generators.hf import CLOSED_EXAMPLES

        plain = backend.build_prompt("What is the capital of France?")
        assert plain.count("<|im_start|>user") == 1
        backend.closed_examples = CLOSED_EXAMPLES
        try:
            shown = backend.build_prompt("What is the capital of France?")
        finally:
            backend.closed_examples = ()
        assert shown.count("<|im_start|>user") == 4 and "carbon dioxide" in shown

    def test_an_explicit_instruction_replaces_the_examples(self, backend):
        prompt = backend.build_prompt("Where?", "A passage.", system="Answer in French.")
        assert "Answer in French." in prompt and prompt.count("<|im_start|>user") == 1

    def test_the_passage_can_be_recovered_from_the_prompt(self, backend):
        from abstain.records import Generation, QueryRecord
        from abstain.scorers.signals import passage_of

        passage = "The treaty was signed in Vienna.\n\nIt ended a long war."
        record = QueryRecord(
            qid="q", question="Where was it signed?", gold=[], greedy=Generation(text="Vienna"),
            prompt=backend.build_prompt("Where was it signed?", passage),
        )
        assert passage_of(record) == passage

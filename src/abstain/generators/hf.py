"""Local HuggingFace backend: text, true token logprobs, and hidden states."""

from __future__ import annotations

import numpy as np

from abstain.records import Generation
from abstain.text import ANSWER_MAX_WORDS, SAMPLE_MAX_WORDS, extract_short_answer

__all__ = [
    "HFBackend", "SHORT_ANSWER_SYSTEM", "PASSAGE_SYSTEM", "PASSAGE_EXAMPLES", "CLOSED_EXAMPLES",
    "GENERAL_EXAMPLES",
]

# Deliberately gives the model no way out. Inviting it to say "unknown" would put
# its own refusal in competition with the wrapper's, and every abstention would
# then be ambiguous about which mechanism produced it. Self-reported uncertainty is
# measured separately, as the VerbalizedConfidence baseline.
SHORT_ANSWER_SYSTEM = (
    "You answer factual questions. Reply with the answer only - no explanation, "
    "no punctuation, no full sentence. Always give your best guess."
)

# For questions that come with a passage. Chosen on 500 held-out questions against
# four alternatives: with the worked examples below it answered 90.8% correctly
# where the prompt above scored 89.2%, and long restated-question answers fell from
# 11.6% to 7.4%. Telling the model to quote "the shortest phrase" did the opposite
# (85.8%): it clipped answers below what the question asked for.
PASSAGE_SYSTEM = (
    "You answer questions about a passage. Reply with the answer only, in the "
    "passage's own words - no explanation, no full sentence. Always give your best guess."
)

# Three worked examples shown before the real question: a date, a name, a reason.
# They are about nothing in any dataset used here.
PASSAGE_EXAMPLES = (
    (
        "The Amazon River in South America is the largest river by discharge volume of "
        "water in the world. It was first explored by Europeans in 1542, when Francisco "
        "de Orellana travelled its length.",
        "When did Europeans first explore the Amazon?",
        "1542",
    ),
    (
        "Honey bees communicate the location of food through a movement known as the "
        "waggle dance. Karl von Frisch decoded its meaning and shared the 1973 Nobel "
        "Prize for the work.",
        "How do honey bees tell each other where food is?",
        "the waggle dance",
    ),
    (
        "The city's tram network was closed in 1961 because of falling passenger "
        "numbers, and most of its routes were replaced by diesel buses.",
        "Why was the tram network closed?",
        "falling passenger numbers",
    ),
)
CLOSED_EXAMPLES = (
    ("What gas do plants absorb from the air for photosynthesis?", "carbon dioxide"),
    ("What is the largest planet in the solar system?", "Jupiter"),
    ("What force pulls objects toward the centre of the Earth?", "gravity"),
)

# The three above are all science questions, which suits a science quiz and nothing
# else. These are for general knowledge. They were fixed before any general-knowledge
# question had been through the model and were not compared with alternatives
# (artifacts/round4/PROTOCOL.md, part E); the science sets keep the three above, so
# that their numbers stay comparable with earlier rounds.
GENERAL_EXAMPLES = (
    ("Who wrote the play Romeo and Juliet?", "William Shakespeare"),
    ("What is the capital of Australia?", "Canberra"),
    ("In which year did the Second World War end?", "1945"),
)


# Vocabulary-wide rows alive per sequence during one decode step, in units of the
# model's own dtype: float32 logits (2), their softmax (2), saved log-probs (2), and
# one transient (2).
_WORKING_ROWS = 8


def question_messages(
    question: str, context: str = "", *, system: str | None = None,
    short_answer_system: str = SHORT_ANSWER_SYSTEM, passage_system: str = PASSAGE_SYSTEM,
    passage_examples: tuple = PASSAGE_EXAMPLES, closed_examples: tuple = (),
) -> list[dict]:
    """The conversation every backend puts to its model, with or without a passage."""
    ask = lambda passage, q: f"{passage.strip()}\n\nQuestion: {q.strip()}"  # noqa: E731
    messages = []
    if context:
        messages.append({"role": "system", "content": system or passage_system})
        for passage, example_question, answer in () if system else passage_examples:
            messages.append({"role": "user", "content": ask(passage, example_question)})
            messages.append({"role": "assistant", "content": answer})
        messages.append({"role": "user", "content": ask(context, question)})
    else:
        messages.append({"role": "system", "content": system or short_answer_system})
        for example_question, answer in () if system else closed_examples:
            messages.append({"role": "user", "content": example_question})
            messages.append({"role": "assistant", "content": answer})
        messages.append({"role": "user", "content": question.strip()})
    return messages


class _StopForward(Exception):
    """Raised inside a hook to end a forward pass once the needed layer is reached."""


def _pack_onto_device(model, device, dtype) -> None:
    """Move a model's weights to the GPU as one allocation instead of hundreds.

    `model.to("cuda")` allocates each weight tensor separately, and PyTorch's
    allocator rounds every large request up to a 2 MB boundary. Across the ~200
    large tensors of this model the rounding strands about 200 MB in slivers too
    small to hold an activation tensor: reserved, unusable, and on a 4 GB card
    two thirds of the working memory. Copying every weight into a single slab and
    pointing the parameters at views of it leaves that memory free.
    """
    import torch

    parameters, seen = [], set()
    for parameter in model.parameters():
        if id(parameter) not in seen:  # tied weights are one tensor, moved once
            seen.add(id(parameter))
            parameters.append(parameter)
    slab = torch.empty(sum(p.numel() for p in parameters), dtype=dtype, device=device)
    offset = 0
    for parameter in parameters:
        parameter.requires_grad_(False)
        view = slab[offset : offset + parameter.numel()].view(parameter.shape)
        view.copy_(parameter.data)
        parameter.data = view
        offset += parameter.numel()
    # buffers and anything else still on the CPU; the parameters are already there
    model.to(device)


_SHARED_PREFIX_LAYER = None


def _shared_prefix_cache(prefix, question_of_row):
    """A KV cache in which sequences answering the same question share its prompt.

    Sampling ten answers to one question means eleven sequences with an identical
    prompt. The stock cache repeats the prompt's keys and values once per sequence,
    which on a 600-token passage is ~190 MB -- more than this card has free, and
    the reason sampling used to be split into several calls. Here each prompt is
    held once and each sequence keeps only its own continuation; the two are
    joined one layer at a time, for as long as that layer's attention needs them.
    Peak memory no longer scales with prompt length times batch size, so the
    greedy answer and every sample for several questions decode together.

    `prefix` holds, per layer, keys and values of shape (questions, heads, prompt
    length, dim), left-padded to a common length. `question_of_row` says which
    prompt each decoded sequence continues.
    """
    global _SHARED_PREFIX_LAYER
    import torch
    from transformers.cache_utils import DynamicCache, DynamicLayer

    if _SHARED_PREFIX_LAYER is None:

        class SharedPrefixLayer(DynamicLayer):
            def __init__(self, prefix_keys, prefix_values, rows):
                super().__init__()
                self.prefix_keys, self.prefix_values, self.rows = prefix_keys, prefix_values, rows
                self.dtype, self.device = prefix_keys.dtype, prefix_keys.device
                self.is_initialized = True

            def _spread(self, shared):
                if shared.shape[0] == 1:
                    return shared.expand(self.rows.shape[0], -1, -1, -1)
                return shared.index_select(0, self.rows)

            def update(self, key_states, value_states, *args, **kwargs):
                if self.keys is None:
                    self.keys, self.values = key_states, value_states
                else:
                    self.keys = torch.cat([self.keys, key_states], dim=-2)
                    self.values = torch.cat([self.values, value_states], dim=-2)
                return (
                    torch.cat([self._spread(self.prefix_keys), self.keys], dim=-2),
                    torch.cat([self._spread(self.prefix_values), self.values], dim=-2),
                )

            def get_seq_length(self) -> int:
                own = 0 if self.keys is None else self.keys.shape[-2]
                return self.prefix_keys.shape[-2] + own

        _SHARED_PREFIX_LAYER = SharedPrefixLayer

    cache = DynamicCache()
    cache.layers = [_SHARED_PREFIX_LAYER(keys, values, question_of_row) for keys, values in prefix]
    cache.layer_class_to_replicate = None
    return cache


class _ChosenLogprobs:
    """Records log p(token | prefix) for each generated token, one step at a time.

    The obvious way to get token logprobs out of `generate` is `output_logits`,
    which keeps a vocabulary-wide row per sequence for every step. With a 152k
    vocabulary that is 0.3 MB per sequence-step: 10 samples of 16 tokens is ~50 MB
    retained, on a card with ~150 MB to spare, and it is what forced sampling into
    several smaller calls.

    This is a logits processor that keeps only the previous step. When it is called
    for step t, the token chosen at step t-1 has just been appended to `input_ids`,
    so it looks that token up in the distribution it saved and then replaces the
    saved distribution with the current one. Memory is one row per sequence instead
    of one per sequence-step, and the numbers are identical.

    It must see the model's raw logits. `generate` runs caller-supplied processors
    before the temperature, top-k and top-p warpers, so it does -- provided no
    penalty-style processor is active ahead of it, which is why the backend forces
    repetition_penalty to 1.0. Reading the warped scores instead would make the
    recorded "uncertainty" a function of the sampling settings.
    """

    def __init__(self, torch):
        self._torch = torch
        self._previous = None
        self._rows: list = []

    def __call__(self, input_ids, scores):
        if self._previous is not None:
            chosen = input_ids[:, -1]
            self._rows.append(self._previous.gather(-1, chosen[:, None]).squeeze(-1))
        self._previous = self._torch.log_softmax(scores.float(), dim=-1)
        return scores

    def finish(self, last_tokens, n_sequences: int):
        """Resolve the final step, whose token is only known once generation ends."""
        torch = self._torch
        if self._previous is not None:
            self._rows.append(self._previous.gather(-1, last_tokens[:, None]).squeeze(-1))
            self._previous = None
        if not self._rows:
            return torch.zeros((n_sequences, 0))
        return torch.stack(self._rows, dim=1)


class HFBackend:
    """A local causal LM, instrumented for uncertainty work.

    Three details here are easy to get wrong, and each silently corrupts every
    downstream entropy number without raising anything:

    1. Logprobs are read from the model's raw next-token distribution, not from the
       scores transformers reports *after* temperature and top-p warping. Scoring
       the warped distribution would make uncertainty a function of the sampling
       config -- top-p truncation zeroes the tail, so the same model looks more
       confident at p=0.9 than at p=1.0.

    2. Sampling uses no top-p or top-k. Semantic entropy estimates the model's
       distribution over meanings; truncating the tail before sampling estimates a
       different, artificially confident distribution.

    3. The checkpoint's own decoding defaults are overridden. `generate` applies
       whatever `generation_config.json` ships with, and Qwen's includes a
       repetition penalty that down-weights tokens already in the prompt -- on a
       passage-based question, the answer.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        *,
        device: str | None = None,
        dtype=None,
        max_new_tokens: int = 32,
        sample_max_new_tokens: int = 12,
        hidden_layer: int | str = "middle",
        probe_layers: tuple[int, ...] | None = None,
        system_prompt: str = SHORT_ANSWER_SYSTEM,
        passage_system_prompt: str = PASSAGE_SYSTEM,
        passage_examples: tuple = PASSAGE_EXAMPLES,
        closed_examples: tuple = (),
        trim_answers: bool = True,
        sample_batch_size: int = 10,
        sample_memory_fraction: float = 0.7,
        pack_weights: bool = True,
        questions_per_pass: int = 6,
        quantize: str | None = None,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.name = model_name
        self.returns_logprobs = True
        self.returns_hidden_states = True
        self.max_new_tokens = max_new_tokens
        # Samples are read for agreement, not shown to anyone, and are trimmed to a
        # dozen words before they are compared. Letting one rambling sample run to
        # the full limit would hold the other ten sequences in the loop with it.
        self.sample_max_new_tokens = min(sample_max_new_tokens, max_new_tokens)
        self.system_prompt = system_prompt
        self.passage_system_prompt = passage_system_prompt
        self.passage_examples = tuple(passage_examples)
        self.closed_examples = tuple(closed_examples)
        self.trim_answers = trim_answers
        self.sample_batch_size = max(1, sample_batch_size)
        self.sample_memory_fraction = sample_memory_fraction
        # an upper limit; the memory estimate usually decides on fewer
        self.questions_per_pass = max(1, questions_per_pass)
        self.oom_retries = 0

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if dtype is None:
            dtype = torch.float16 if self.device.startswith("cuda") else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # batches are padded on the left so every prompt ends in the last column
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.quantize = quantize
        if quantize == "4bit":
            # Weights stored in 4 bits (NF4) and multiplied in half precision: how a 3B
            # model fits beside its samples on a 4 GB card. Quantized weights are placed
            # by the loader; they cannot be packed or moved afterwards.
            if not self.device.startswith("cuda"):
                raise ValueError("4-bit weights need the GPU")
            from transformers import BitsAndBytesConfig

            config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                        bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, dtype=dtype, quantization_config=config, device_map={"": self.device})
        elif quantize is not None:
            raise ValueError(f"unknown quantization {quantize!r}; the one supported is '4bit'")
        else:
            self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
            if self.device.startswith("cuda") and pack_weights:
                _pack_onto_device(self.model, self.device, dtype)
            else:
                self.model.to(self.device)
        self.model.eval()
        self._plan_memory()

        n_layers = self.model.config.num_hidden_layers
        if hidden_layer == "middle":
            # mid-stack activations carry the most linearly-readable signal about
            # whether the model is about to be wrong; the last layer is already
            # specialised for predicting the next token
            self.hidden_layer = n_layers // 2
        elif hidden_layer == "last":
            self.hidden_layer = n_layers
        else:
            self.hidden_layer = int(hidden_layer)
        if not 0 <= self.hidden_layer <= n_layers:
            raise ValueError(f"hidden_layer {self.hidden_layer} outside 0..{n_layers}")

        # Layers read by `answer_and_sample`, after the answer's last token. Two
        # depths rather than one: the upper layers turned out to say more about
        # whether the answer is right than the middle of the stack does.
        if probe_layers is None:
            probe_layers = tuple(sorted({round(n_layers * 4 / 7), round(n_layers * 6 / 7)}))
        self.probe_layers = tuple(int(layer) for layer in probe_layers)
        if any(not 0 < layer < n_layers for layer in self.probe_layers):
            raise ValueError(f"probe_layers {self.probe_layers} must lie strictly inside 1..{n_layers - 1}")
        self.check_layer = self.probe_layers[-1]
        self._eos_ids = sorted({self.tokenizer.eos_token_id, self.tokenizer.pad_token_id} - {None})
        self._option_ids_cache: dict[tuple[str, ...], list[int]] = {}

    def _plan_memory(self) -> None:
        """Measure VRAM headroom once the weights are loaded, and budget against it.

        On a small card the model is most of the memory, and what is left decides
        how many sequences can be sampled at once. Two things are set here.

        A budget for sampling, as a fraction of the free memory actually observed,
        with the per-sequence cost derived from the model's own shape -- so the
        batch size adapts to the prompt length instead of being a constant that
        only fits short prompts.

        A hard cap on this process's allocations at what is physically free. On
        Windows the driver does not raise out-of-memory when VRAM runs out: it
        spills into system RAM, and generation keeps "working" at a tenth of the
        speed with nothing in the logs. Capping turns that silent crawl into an
        exception the sampler can catch and retry smaller.
        """
        torch = self._torch
        self._budget_bytes: int | None = None
        self.headroom_bytes: int | None = None
        if not self.device.startswith("cuda"):
            return

        cfg = self.model.config
        dtype_bytes = next(self.model.parameters()).element_size()
        heads = cfg.num_attention_heads
        kv_heads = getattr(cfg, "num_key_value_heads", None) or heads
        head_dim = cfg.hidden_size // heads
        self._kv_bytes_per_token = cfg.num_hidden_layers * 2 * kv_heads * head_dim * dtype_bytes
        self._logit_row_bytes = cfg.vocab_size * dtype_bytes
        # Costs of the shared decode loop, per sequence and per token of context.
        # Attention repeats the grouped keys and values out to every head, for keys
        # and for values, and the cache layer joins prompt and continuation just
        # before that (two more copies at the stored width).
        one_layer_kv = kv_heads * head_dim * dtype_bytes
        self._decode_bytes_per_token = 2 * heads * head_dim * dtype_bytes + 4 * one_layer_kv
        # Per sequence and step: the head's output, its float32 copy, the
        # log-probabilities, and the noise the sampler adds to them.
        self._decode_bytes_per_row = cfg.vocab_size * (dtype_bytes + 4 + 4 + 4)
        # Encoding a prompt: the MLP's widened activations dominate, plus the
        # attention matrix, which grows with the square of the length.
        self._prompt_bytes_per_token = 3 * cfg.intermediate_size * dtype_bytes
        self._prompt_bytes_per_token_sq = 2 * heads * dtype_bytes

        free, total = torch.cuda.mem_get_info()
        self.headroom_bytes = int(free)
        self._budget_bytes = int(free * self.sample_memory_fraction)
        cap = torch.cuda.memory_reserved() + free - 16 * 1024 * 1024
        torch.cuda.set_per_process_memory_fraction(float(min(1.0, max(0.05, cap / total))))

    def _chunk_size(self, prompt_len: int, max_new: int) -> int:
        """How many sequences fit in the sampling budget for a prompt this long.

        Each sampled sequence holds a KV cache over the prompt plus its own
        continuation, and a few vocabulary-wide rows while a step is in flight: the
        float32 logits, their softmax, and the previous step's log-probabilities
        kept by `_ChosenLogprobs`. Nothing vocabulary-sized is kept per step.
        """
        if self._budget_bytes is None:
            return self.sample_batch_size
        per_sequence = (
            (prompt_len + max_new) * self._kv_bytes_per_token
            + _WORKING_ROWS * self._logit_row_bytes
        )
        return int(max(1, min(self.sample_batch_size, self._budget_bytes // per_sequence)))

    def _prompt_pass_bytes(self, prompt_len: int) -> int:
        return (
            prompt_len * (self._prompt_bytes_per_token + self._kv_bytes_per_token)
            + prompt_len * prompt_len * self._prompt_bytes_per_token_sq
        )

    def _pack(self, lengths: list[int], cost, limit: int) -> list[list[int]]:
        """Group prompt indices into batches that fit the memory budget.

        Prompts are taken shortest first so that a batch pads little, and a batch
        grows until `cost(longest prompt in it, size)` would exceed the budget. A
        prompt too long for the budget on its own still gets a batch to itself:
        the out-of-memory retry is the backstop, not this estimate.
        """
        order = sorted(range(len(lengths)), key=lengths.__getitem__)
        if self._budget_bytes is None:
            return [order[i : i + limit] for i in range(0, len(order), limit)]
        batches, current = [], []
        for index in order:
            size = len(current) + 1
            if current and (size > limit or cost(lengths[index], size) > self._budget_bytes):
                batches.append(current)
                current = []
            current.append(index)
        if current:
            batches.append(current)
        return batches

    def _run_or_none(self, fn):
        """Call `fn`; on out-of-memory clean up and return None.

        The clean-up has to happen after the `except` block has exited. While the
        handler is running the exception still holds the failed call's stack
        frames, and with them every tensor that call had allocated, so a retry
        made from inside the handler starts with the memory still full and fails
        on its first two-megabyte request.
        """
        import gc

        torch = self._torch
        try:
            return fn()
        except torch.OutOfMemoryError:
            pass
        gc.collect()
        self.free_cache()
        self.oom_retries += 1
        if self._budget_bytes is not None:
            # plan later batches against what actually fit
            self._budget_bytes = int(self._budget_bytes * 0.8)
        return None

    def memory_plan(self) -> str:
        """One line describing the memory budget, for the run log."""
        if self._budget_bytes is None:
            return f"memory: {self.device}, no VRAM budget applied"
        mb = 1024 * 1024
        return (
            f"memory: {self.headroom_bytes / mb:.0f}MB free after load, sampling budget "
            f"{self._budget_bytes / mb:.0f}MB -> {self._chunk_size(64, self.max_new_tokens)} "
            f"sequences per call on a short prompt, "
            f"{self._chunk_size(600, self.max_new_tokens)} on a 600-token passage"
        )

    def free_cache(self) -> None:
        """Hand cached blocks back to the driver.

        PyTorch keeps freed blocks for reuse, and with prompts of varying length the
        pool it holds grows past what is in use. When headroom is ~100MB that growth
        is the difference between fitting and not, so long runs call this between
        questions.
        """
        if self.device.startswith("cuda"):
            self._torch.cuda.empty_cache()

    def build_prompt(self, question: str, context: str = "", system: str | None = None) -> str:
        """The exact string the model sees for a question, with or without a passage.

        A passage question gets its own instruction and a few worked examples as
        earlier turns of the conversation; a bare question gets the short-answer
        instruction. Passing `system` overrides the instruction and drops the
        examples, for callers that want full control of the prompt.
        """
        messages = question_messages(
            question, context, system=system, short_answer_system=self.system_prompt,
            passage_system=self.passage_system_prompt, passage_examples=self.passage_examples,
            closed_examples=self.closed_examples,
        )
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def build_raw_prompt(self, user_content: str, system: str | None = None) -> str:
        """Chat-template a user message verbatim, with no question formatting.

        Needed for prompts that are not a question -- the self-rating pass asks the
        model to score an answer it already gave, and routing that through
        `build_prompt` would bury it under a second "Question:" label.
        """
        return self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system or self.system_prompt},
                {"role": "user", "content": user_content},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )

    def _encode(self, prompt: str):
        # the chat template already inserted its own special tokens
        return self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(
            self.device
        )

    def _postprocess(self, text: str, trim: bool | None = None, *, answer: bool = False) -> str:
        should_trim = self.trim_answers if trim is None else trim
        if not should_trim:
            return text.strip()
        return extract_short_answer(text, ANSWER_MAX_WORDS if answer else SAMPLE_MAX_WORDS)

    def generate(
        self,
        prompt: str,
        *,
        n: int = 1,
        temperature: float = 1.0,
        max_new_tokens: int | None = None,
        seed: int | None = None,
        with_hidden_state: bool = False,
        trim: bool | None = None,
    ) -> list[Generation]:
        """Sample n continuations, in chunks sized to the memory actually free.

        Peak VRAM for one call scales with the number of sequences and with the
        prompt length, so a fixed batch that fits a short question spills on a long
        passage. The chunk is therefore planned per prompt, and if the plan is still
        wrong the out-of-memory error is caught and the chunk retried one sequence
        at a time rather than losing the question.
        """
        torch = self._torch
        greedy = temperature <= 0.0
        max_new = max_new_tokens or self.max_new_tokens
        inputs = self._encode(prompt)
        prompt_len = inputs["input_ids"].shape[1]
        wanted = 1 if greedy else n
        chunk = 1 if greedy else self._chunk_size(prompt_len, max_new)

        generations: list[Generation] = []
        index = 0
        while len(generations) < wanted:
            size = min(chunk, wanted - len(generations))
            # a fresh offset per chunk: reusing one seed would make every chunk
            # identical and collapse the measured disagreement
            chunk_seed = None if seed is None else seed + 1_000_003 * index
            try:
                generations.extend(
                    self._generate_once(
                        inputs, prompt_len, size, temperature, max_new, chunk_seed, trim
                    )
                )
            except torch.OutOfMemoryError:
                self.free_cache()
                if size == 1:
                    raise
                self.oom_retries += 1
                # The plan was too optimistic for this card -- it models the KV
                # cache and retained logits but not fragmentation or the copies
                # made while the cache grows. Shrink the budget so later prompts
                # are planned against what actually fit, instead of failing the
                # same way on every question.
                if self._budget_bytes is not None:
                    self._budget_bytes = int(self._budget_bytes * 0.7)
                chunk = max(1, size // 2)
                continue
            index += 1

        if with_hidden_state and generations:
            generations[0].hidden_state = self._hidden_state(prompt, generations[0].text)
        return generations

    def _generate_once(
        self,
        inputs,
        prompt_len: int,
        n: int,
        temperature: float,
        max_new: int,
        seed: int | None,
        trim: bool | None,
    ) -> list[Generation]:
        torch = self._torch
        greedy = temperature <= 0.0
        if seed is not None:
            torch.manual_seed(seed)

        recorder = _ChosenLogprobs(torch)
        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                do_sample=not greedy,
                temperature=None if greedy else temperature,
                top_p=None,
                top_k=None,
                # Checkpoints ship their own decoding defaults and `generate` applies
                # them silently. Qwen's include repetition_penalty=1.1, which
                # down-weights every token already in the prompt -- so on a
                # passage-based question it penalises quoting the answer, and the
                # samples no longer come from the model's own distribution.
                repetition_penalty=1.0,
                num_return_sequences=n,
                max_new_tokens=max_new,
                return_dict_in_generate=True,
                logits_processor=[recorder],
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
            transition = recorder.finish(out.sequences[:, -1], out.sequences.shape[0])

        new_tokens = out.sequences[:, prompt_len:]
        eos_ids = {self.tokenizer.eos_token_id, self.tokenizer.pad_token_id} - {None}

        generations: list[Generation] = []
        for row in range(new_tokens.shape[0]):
            ids = new_tokens[row].tolist()
            scores = transition[row].tolist()
            kept = [
                (tid, lp)
                for tid, lp in zip(ids, scores)
                if tid not in eos_ids and np.isfinite(lp)
            ]
            token_ids = [t for t, _ in kept]
            logprobs = [float(lp) for _, lp in kept]
            text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
            generations.append(
                Generation(
                    text=self._postprocess(text, trim),
                    token_logprobs=logprobs,
                    finish_reason="length" if len(token_ids) == max_new else "stop",
                    raw_text=text.strip(),
                )
            )
        return generations

    # -- one decode loop for the answers and their samples ----------------------

    def _encode_batch(self, prompts: list[str]):
        """Tokenise several prompts into one left-padded batch.

        Padding goes on the left so that every prompt ends at the same position:
        the last column is then each prompt's final token, which is where the next
        token is predicted and where the activations are read.
        """
        return self.tokenizer(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(self.device)

    def _capture_last_position(self, layers):
        """Context manager: record the last-position residual stream at `layers`.

        Yields a dict that each forward pass overwrites with a (batch, hidden)
        tensor per layer. Reading activations with hooks instead of
        `output_hidden_states` keeps one vector per sequence and layer rather than
        every layer for every position, which on this card is the difference
        between fitting and not.
        """
        from contextlib import contextmanager

        trunk = self.model.model

        @contextmanager
        def capturing():
            captured: dict[int, object] = {}

            def make(layer):
                def grab(_module, args, kwargs):
                    stream = args[0] if args else kwargs["hidden_states"]
                    captured[layer] = stream[:, -1, :].detach().clone()

                return grab

            handles = [
                trunk.layers[layer].register_forward_pre_hook(make(layer), with_kwargs=True)
                for layer in layers
            ]
            try:
                yield captured
            finally:
                for handle in handles:
                    handle.remove()

        return capturing()

    def answer_and_sample(
        self,
        prompt: str,
        *,
        n: int = 10,
        temperature: float = 1.0,
        seed: int | None = None,
        **kw,
    ) -> tuple[Generation, list[Generation]]:
        """The greedy answer and n sampled answers to one prompt."""
        return self.answer_and_sample_many(
            [prompt], n=n, temperature=temperature, seeds=[seed], **kw
        )[0]

    def answer_and_sample_many(
        self,
        prompts: list[str],
        *,
        n: int = 10,
        temperature: float = 1.0,
        seeds: list[int | None] | None = None,
        max_new_tokens: int | None = None,
        sample_max_new_tokens: int | None = None,
        with_hidden_state: bool = True,
        trim: bool | None = None,
        include_greedy: bool = True,
    ) -> list[tuple[Generation | None, list[Generation]]]:
        """Greedy answer plus n samples for each prompt, from a single decode loop.

        The prompts are encoded together, once. Every question then gets 1 + n
        rows: the first takes the most likely token at each step and the rest
        sample, all in the same forward passes, over a cache that stores each
        prompt once (see `_shared_prefix_cache`). On this laptop a forward pass
        costs about a tenth of a second almost regardless of its size, so the cost
        of a batch is roughly the token length of its longest answer -- shared
        between all its questions, instead of each question paying for a loop for
        the answer, two or three for the samples and another pass for activations.

        Log-probabilities are read from the model's raw distribution at every step,
        exactly as in `generate`; the temperature only affects which token is
        drawn. Each question draws from its own seeded generator, so its samples do
        not depend on which other questions shared the batch.
        """
        torch = self._torch
        prompts = list(prompts)
        seeds = list(seeds) if seeds is not None else [None] * len(prompts)
        max_greedy = max_new_tokens or self.max_new_tokens
        max_sample = min(sample_max_new_tokens or self.sample_max_new_tokens, max_greedy)
        layers = self.probe_layers if with_hidden_state else ()
        rows_each = n + (1 if include_greedy else 0)

        def decode(batch, batch_seeds, n_samples, include_greedy):
            done = self._run_or_none(
                lambda: self._decode_shared(
                    batch, n_samples, include_greedy, temperature, max_greedy, max_sample,
                    batch_seeds, layers if include_greedy else (), trim,
                )
            )
            if done is not None:
                return done
            if len(batch) > 1:  # fewer questions per pass
                mid = len(batch) // 2
                return decode(batch[:mid], batch_seeds[:mid], n_samples, include_greedy) + decode(
                    batch[mid:], batch_seeds[mid:], n_samples, include_greedy
                )
            if n_samples > 1:  # one question: fewer samples per pass
                half = n_samples // 2
                later = [None if seed is None else seed + 1_000_003 for seed in batch_seeds]
                ((greedy, first),) = decode(batch, batch_seeds, half, include_greedy)
                ((_, second),) = decode(batch, later, n_samples - half, False)
                return [(greedy, first + second)]
            raise torch.OutOfMemoryError(
                "a single sequence does not fit in the memory left beside the model"
            )

        def cost(longest: int, questions: int) -> int:
            rows = questions * rows_each
            return (
                rows * (longest + max_greedy) * self._decode_bytes_per_token
                + rows * self._decode_bytes_per_row
                + questions * self._prompt_pass_bytes(longest)
            )

        lengths = [len(ids) for ids in self.tokenizer(prompts, add_special_tokens=False)["input_ids"]]
        results: list = [None] * len(prompts)
        for batch in self._pack(lengths, cost, self.questions_per_pass):
            decoded = decode([prompts[i] for i in batch], [seeds[i] for i in batch], n, include_greedy)
            for index, result in zip(batch, decoded):
                results[index] = result
        return results

    def sample_many(
        self,
        prompts: list[str],
        *,
        n: int = 10,
        temperature: float = 1.0,
        seeds: list[int | None] | None = None,
        trim: bool | None = None,
    ) -> list[list[Generation]]:
        """The n samples of `answer_and_sample_many` without the greedy answer.

        For a question whose cheap score left it undecided: the answer already exists, so
        only the samples are drawn. Each question's generator is seeded and consumed the
        same way as in the joint loop, so the draws are those the joint loop would have
        made, up to the rounding of a differently shaped batch.
        """
        return [
            samples
            for _, samples in self.answer_and_sample_many(
                prompts, n=n, temperature=temperature, seeds=seeds, with_hidden_state=False,
                trim=trim, include_greedy=False,
            )
        ]

    def greedy_many(
        self, prompts: list[str], *, max_new_tokens: int | None = None, trim: bool | None = None
    ) -> list[Generation]:
        """Greedy completions for several prompts in shared decode loops, no samples."""
        prompts = list(prompts)
        limit = max_new_tokens or self.max_new_tokens

        def decode(batch):
            done = self._run_or_none(
                lambda: self._decode_shared(
                    batch, 0, True, 1.0, limit, limit, [None] * len(batch), (), trim
                )
            )
            if done is not None:
                return [greedy for greedy, _ in done]
            if len(batch) == 1:
                raise self._torch.OutOfMemoryError("one prompt does not fit beside the model")
            mid = len(batch) // 2
            return decode(batch[:mid]) + decode(batch[mid:])

        def cost(longest: int, questions: int) -> int:
            return questions * (
                self._prompt_pass_bytes(longest)
                + (longest + limit) * self._decode_bytes_per_token
                + self._decode_bytes_per_row
            )

        lengths = [len(ids) for ids in self.tokenizer(prompts, add_special_tokens=False)["input_ids"]]
        results: list = [None] * len(prompts)
        for batch in self._pack(lengths, cost, 2 * self.questions_per_pass):
            for index, result in zip(batch, decode([prompts[i] for i in batch])):
                results[index] = result
        return results

    def _decode_shared(
        self, prompts, n_samples, include_greedy, temperature, max_greedy, max_sample, seeds,
        layers, trim,
    ):
        torch = self._torch
        trunk, head = self.model.model, self.model.lm_head
        n_questions = len(prompts)
        per = n_samples + (1 if include_greedy else 0)
        rows = n_questions * per
        inputs = self._encode_batch(prompts)
        device = inputs["input_ids"].device

        question_of_row = torch.arange(n_questions, device=device).repeat_interleave(per)
        greedy_rows = torch.arange(0, rows, per, device=device) if include_greedy else None
        is_sample = torch.ones(rows, dtype=torch.bool, device=device)
        if include_greedy:
            is_sample[greedy_rows] = False
        limit_t = torch.where(is_sample, max_sample, max_greedy)
        max_steps = int(limit_t.max())
        eos = torch.tensor(self._eos_ids, device=device)
        scale = 1.0 / max(float(temperature), 1e-6)
        generators = []
        for seed in seeds if n_samples else ():
            generator = torch.Generator(device=device)
            generator.manual_seed(int(seed) % (2**63) if seed is not None else int(torch.seed()) % (2**63))
            generators.append(generator)

        tokens, chosen_logps = [], []
        with self._capture_last_position(layers) as captured, torch.inference_mode():
            out = trunk(**inputs, use_cache=True)
            cache = _shared_prefix_cache(
                [(layer.keys, layer.values) for layer in out.past_key_values.layers],
                question_of_row,
            )
            logits = head(out.last_hidden_state[:, -1, :]).float()[question_of_row]
            del out
            mask = inputs["attention_mask"][question_of_row]
            state = [captured[layer] for layer in layers]  # (questions, hidden) each
            alive = torch.ones(rows, dtype=torch.bool, device=device)
            for step in range(max_steps):
                logp = torch.log_softmax(logits, dim=-1)
                choice = logp.argmax(dim=-1)
                for q, generator in enumerate(generators):
                    first = q * per + (1 if include_greedy else 0)
                    block = slice(first, first + n_samples)
                    # Gumbel-max: argmax(logits / T + G) is a draw from softmax(logits / T)
                    uniform = torch.rand(
                        (n_samples, logp.shape[-1]), generator=generator, device=device
                    ).clamp_(min=1e-12)
                    choice[block] = (logp[block] * scale - torch.log(-torch.log(uniform))).argmax(-1)
                tokens.append(choice)
                chosen_logps.append(logp.gather(-1, choice[:, None]).squeeze(-1))
                is_answer_token = alive & ~torch.isin(choice, eos)
                alive = is_answer_token & (step + 1 < limit_t)
                if not bool(alive.any()):
                    break
                mask = torch.cat([mask, mask.new_ones((rows, 1))], dim=1)
                out = trunk(
                    input_ids=choice[:, None], attention_mask=mask, past_key_values=cache,
                    use_cache=True,
                )
                logits = head(out.last_hidden_state[:, -1, :]).float()
                del out
                # The pass that just ran consumed each greedy row's latest token.
                # While that token was part of the answer, this is the state "after
                # the answer so far"; the last such state is the one kept.
                if layers:
                    took_answer_token = is_answer_token[greedy_rows][:, None]
                    state = [
                        torch.where(took_answer_token, captured[layer][greedy_rows], kept)
                        for layer, kept in zip(layers, state)
                    ]
            token_rows = torch.stack(tokens, dim=1).tolist()
            logp_rows = torch.stack(chosen_logps, dim=1).tolist()
            limits = limit_t.tolist()
            hidden = (
                torch.cat(state, dim=-1).to(torch.float32).cpu().numpy() if layers else None
            )

        eos_set = set(self._eos_ids)
        results = []
        for q in range(n_questions):
            generations: list[Generation] = []
            for row in range(q * per, (q + 1) * per):
                ids, logprobs, reason = [], [], "length"
                for token, lp in zip(token_rows[row][: limits[row]], logp_rows[row]):
                    if token in eos_set:
                        reason = "stop"
                        break
                    ids.append(token)
                    logprobs.append(float(lp))
                text = self.tokenizer.decode(ids, skip_special_tokens=True)
                is_greedy = include_greedy and row == q * per
                generations.append(
                    Generation(
                        text=self._postprocess(text, trim, answer=is_greedy),
                        token_logprobs=logprobs,
                        finish_reason=reason,
                        raw_text=text.strip(),
                    )
                )
            if include_greedy:
                if hidden is not None:
                    generations[0].hidden_state = hidden[q]
                results.append((generations[0], generations[1:]))
            else:
                results.append((None, generations))
        return results

    def _option_ids(self, words: tuple[str, ...]) -> list[int]:
        """Token ids of every single-token spelling among `words`."""
        if words not in self._option_ids_cache:
            ids = set()
            for word in words:
                encoded = self.tokenizer.encode(word, add_special_tokens=False)
                if len(encoded) == 1:
                    ids.add(encoded[0])
            if not ids:
                raise ValueError(f"none of {words} is a single token for {self.name}")
            self._option_ids_cache[words] = sorted(ids)
        return self._option_ids_cache[words]

    def yes_no(self, prompt: str, *, with_hidden_state: bool = True):
        """`yes_no_many` for a single prompt."""
        return self.yes_no_many([prompt], with_hidden_state=with_hidden_state)[0]

    def yes_no_many(self, prompts: list[str], *, with_hidden_state: bool = True):
        """For each prompt: log p(next token is "Yes"), log p("No"), and an activation.

        One forward pass and no decoding: the answer to a yes/no question is read
        off the next-token distribution, which gives a continuous number where
        asking for a written percentage gives "100" nearly every time. The
        activation is the state in which the model is about to pass judgement.
        """
        torch = self._torch
        prompts = list(prompts)
        yes = self._option_ids(("Yes", "yes", "YES", " Yes"))
        no = self._option_ids(("No", "no", "NO", " No"))
        layers = (self.check_layer,) if with_hidden_state else ()

        def forward(batch):
            with self._capture_last_position(layers) as captured, torch.inference_mode():
                out = self.model.model(**self._encode_batch(batch), use_cache=False)
                logp = torch.log_softmax(
                    self.model.lm_head(out.last_hidden_state[:, -1, :]).float(), dim=-1
                )
                log_yes = torch.logsumexp(logp[:, yes], dim=-1).tolist()
                log_no = torch.logsumexp(logp[:, no], dim=-1).tolist()
                hidden = (
                    captured[self.check_layer].to(torch.float32).cpu().numpy() if layers else None
                )
            return [
                (log_yes[i], log_no[i], None if hidden is None else hidden[i])
                for i in range(len(batch))
            ]

        def run(batch):
            done = self._run_or_none(lambda: forward(batch))
            if done is not None:
                return done
            if len(batch) == 1:
                raise torch.OutOfMemoryError("one prompt does not fit beside the model")
            mid = len(batch) // 2
            return run(batch[:mid]) + run(batch[mid:])

        lengths = [len(ids) for ids in self.tokenizer(prompts, add_special_tokens=False)["input_ids"]]
        results: list = [None] * len(prompts)
        cost = lambda longest, size: size * self._prompt_pass_bytes(longest)  # noqa: E731
        for batch in self._pack(lengths, cost, 2 * self.questions_per_pass):
            for index, result in zip(batch, run([prompts[i] for i in batch])):
                results[index] = result
        return results

    def greedy(self, prompt: str, *, with_hidden_state: bool = True, **kw) -> Generation:
        return self.generate(
            prompt, n=1, temperature=0.0, with_hidden_state=with_hidden_state, **kw
        )[0]

    def _hidden_state(self, prompt: str, answer: str) -> np.ndarray:
        """Activations at the last answer token, from a mid-stack layer.

        Read after the answer rather than before it: the question alone says how
        hard the question is, while the state after committing to an answer also
        carries whether *this* answer is one the model stands behind.
        """
        torch = self._torch
        full = self._encode(prompt + answer)
        # Call the base transformer, not the causal-LM wrapper: the wrapper runs the
        # output head over every prompt position, and a 152k-wide projection across a
        # 250-token passage is ~76MB of logits that are thrown away immediately.
        trunk = getattr(self.model, "model", self.model)
        layers = getattr(trunk, "layers", None)
        n_layers = self.model.config.num_hidden_layers

        if layers is None or not 0 < self.hidden_layer < n_layers:
            with torch.inference_mode():
                out = trunk(**full, output_hidden_states=True)
            vector = out.hidden_states[self.hidden_layer][0, -1, :]
            return vector.to(torch.float32).cpu().numpy()

        # hidden_states[i] is the residual stream entering block i, so a pre-hook on
        # that block sees exactly the tensor wanted. Capturing it there and stopping
        # the forward pass avoids keeping all 29 layers of activations for the whole
        # prompt (~50MB on a long passage) and skips the half of the network above.
        captured: list = []

        def grab(_module, args, kwargs):
            stream = args[0] if args else kwargs["hidden_states"]
            captured.append(stream[0, -1, :].to(torch.float32).cpu())
            raise _StopForward

        handle = layers[self.hidden_layer].register_forward_pre_hook(grab, with_kwargs=True)
        try:
            with torch.inference_mode():
                trunk(**full)
        except _StopForward:
            pass
        finally:
            handle.remove()
        return captured[0].numpy()

    def unload(self) -> None:
        """Free VRAM so a second model can be loaded in the same process."""
        del self.model
        self.model = None
        if self.device.startswith("cuda"):
            self._torch.cuda.empty_cache()

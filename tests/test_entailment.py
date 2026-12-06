import numpy as np
import pytest

from abstain.entailment import DictEntailment, cluster_by_meaning


def judge(*pairs, reflexive=True):
    return DictEntailment(set(pairs), reflexive=reflexive)


Q = "What is the capital of France?"


class TestClustering:
    def test_empty_and_single(self):
        assert cluster_by_meaning(Q, [], judge()).n_clusters == 0
        r = cluster_by_meaning(Q, ["Paris"], judge())
        assert r.labels == [0] and r.n_clusters == 1 and r.comparisons == 0

    def test_identical_strings_collapse(self):
        r = cluster_by_meaning(Q, ["Paris"] * 5, judge())
        assert r.labels == [0] * 5
        assert r.n_clusters == 1

    def test_paraphrases_collapse_when_mutually_entailing(self):
        a, b = f"{Q} Paris", f"{Q} It is Paris."
        r = cluster_by_meaning(Q, ["Paris", "It is Paris."], judge((a, b), (b, a)))
        assert r.n_clusters == 1

    def test_one_directional_entailment_is_not_equivalence(self):
        # "a French city" is entailed by "Paris" but does not entail it back
        a, b = f"{Q} Paris", f"{Q} a French city"
        r = cluster_by_meaning(Q, ["Paris", "a French city"], judge((a, b)))
        assert r.n_clusters == 2

    def test_loose_mode_merges_one_directional(self):
        a, b = f"{Q} Paris", f"{Q} a French city"
        r = cluster_by_meaning(Q, ["Paris", "a French city"], judge((a, b)), strict=False)
        assert r.n_clusters == 1

    def test_distinct_answers_stay_apart(self):
        r = cluster_by_meaning(Q, ["Paris", "Lyon", "Nice"], judge())
        assert r.n_clusters == 3
        assert r.labels == [0, 1, 2]

    def test_question_is_spliced_into_both_sides(self):
        # the judge only knows the question-prefixed forms, so clustering must
        # be asking about propositions rather than bare answer strings
        a, b = f"{Q} Paris", f"{Q} the French capital"
        r = cluster_by_meaning(Q, ["Paris", "the French capital"], judge((a, b), (b, a)))
        assert r.n_clusters == 1
        bare = cluster_by_meaning("", ["Paris", "the French capital"], judge((a, b), (b, a)))
        assert bare.n_clusters == 2

    def test_mixed_case_three_clusters_with_a_paraphrase(self):
        answers = ["Paris", "Lyon", "It is Paris.", "Marseille", "paris"]
        p, ip, lp = f"{Q} Paris", f"{Q} It is Paris.", f"{Q} paris"
        r = cluster_by_meaning(
            Q, answers, judge((p, ip), (ip, p), (p, lp), (lp, p))
        )
        assert r.n_clusters == 3
        assert r.labels == [0, 1, 0, 2, 0]
        assert r.sizes() == [3, 1, 1]

    def test_repeated_answers_never_reach_the_judge(self):
        """A confident model repeats itself; that must cost nothing to cluster."""
        j = judge()
        r = cluster_by_meaning(Q, ["Paris"] * 10, j)
        assert r.labels == [0] * 10
        assert r.comparisons == 0
        assert j.calls == 0

    def test_case_and_punctuation_variants_count_as_repeats(self):
        j = judge(reflexive=False)  # a judge that would refuse to match anything
        r = cluster_by_meaning(Q, ["Paris", "paris", "Paris.", "The Paris"], j)
        assert r.n_clusters == 1
        assert j.calls == 0

    def test_each_distinct_answer_is_judged_once(self):
        # X Y X Y X: only the first Y is ever compared, against the one representative
        j = judge()
        r = cluster_by_meaning(Q, ["Paris", "Lyon", "Paris", "Lyon", "Paris"], j)
        assert r.labels == [0, 1, 0, 1, 0]
        assert r.comparisons == 2

    def test_distinct_answers_are_the_quadratic_worst_case(self):
        distinct = cluster_by_meaning(Q, [f"city{i}" for i in range(10)], judge())
        assert distinct.comparisons == 2 * sum(range(1, 10))

    def test_loose_mode_halves_the_judgement_budget(self):
        answers = [f"city{i}" for i in range(6)]
        strict = cluster_by_meaning(Q, answers, judge())
        loose = cluster_by_meaning(Q, answers, judge(), strict=False)
        assert strict.comparisons > 0
        assert loose.comparisons * 2 == strict.comparisons

    def test_lock_step_matches_clustering_one_question_at_a_time(self):
        from abstain.entailment import cluster_many_by_meaning

        p, ip = f"{Q} Paris", f"{Q} It is Paris."
        j = judge((p, ip), (ip, p))
        batches = [
            ["Paris", "Lyon", "It is Paris.", "Nice"],
            ["Lyon", "Lyon"],
            ["Nice"],
            [],
            ["It is Paris.", "Paris", "Paris", "Rome", "Lyon", "Rome"],
        ]
        together = cluster_many_by_meaning([Q] * len(batches), batches, j)
        apart = [cluster_by_meaning(Q, b, j) for b in batches]
        assert [t.labels for t in together] == [a.labels for a in apart]


class TestClusterCache:
    QUESTIONS = [Q, "Who wrote Dune?"]
    SAMPLES = [["Paris", "Lyon", "Paris"], ["Frank Herbert", "Frank Herbert"]]

    @staticmethod
    def make(tmp_path, counter, name="judge-a"):
        from abstain.entailment import ClusterCache

        def factory():
            counter["built"] += 1
            return judge()

        return ClusterCache(
            tmp_path / "clusters.json", factory, judge_name=name, verbose=False
        )

    def test_computes_once_then_serves_from_memory(self, tmp_path):
        counter = {"built": 0}
        cache = self.make(tmp_path, counter)
        first = cache.clusters_for(self.QUESTIONS, self.SAMPLES)
        second = cache.clusters_for(self.QUESTIONS, self.SAMPLES)
        assert [c.labels for c in first] == [[0, 1, 0], [0, 0]]
        assert [c.labels for c in second] == [c.labels for c in first]
        assert [c.n_clusters for c in first] == [2, 1]
        assert cache.computed == 2
        assert counter["built"] == 1

    def test_a_cached_analysis_never_builds_the_judge(self, tmp_path):
        """The point of the cache: re-running analysis needs no entailment model."""
        self.make(tmp_path, {"built": 0}).clusters_for(self.QUESTIONS, self.SAMPLES)

        counter = {"built": 0}
        reloaded = self.make(tmp_path, counter)
        out = reloaded.clusters_for(self.QUESTIONS, self.SAMPLES)
        assert [c.labels for c in out] == [[0, 1, 0], [0, 0]]
        assert counter["built"] == 0
        assert reloaded.computed == 0

    def test_only_the_missing_questions_are_clustered(self, tmp_path):
        counter = {"built": 0}
        cache = self.make(tmp_path, counter)
        cache.clusters_for(self.QUESTIONS[:1], self.SAMPLES[:1])
        cache.clusters_for(self.QUESTIONS, self.SAMPLES)
        assert cache.computed == 2

    def test_changed_samples_miss_the_cache(self, tmp_path):
        cache = self.make(tmp_path, {"built": 0})
        cache.clusters_for([Q], [["Paris", "Lyon"]])
        out = cache.clusters_for([Q], [["Paris", "Paris"]])
        assert out[0].labels == [0, 0]
        assert cache.computed == 2

    def test_a_different_judge_does_not_reuse_the_file(self, tmp_path):
        self.make(tmp_path, {"built": 0}, name="judge-a").clusters_for(
            self.QUESTIONS, self.SAMPLES
        )
        counter = {"built": 0}
        other = self.make(tmp_path, counter, name="judge-b")
        other.clusters_for(self.QUESTIONS, self.SAMPLES)
        assert counter["built"] == 1

    def test_a_corrupt_cache_file_is_ignored(self, tmp_path):
        (tmp_path / "clusters.json").write_text("{not json", encoding="utf-8")
        cache = self.make(tmp_path, {"built": 0})
        assert cache.clusters_for([Q], [["Paris"]])[0].labels == [0]

    def test_the_same_question_twice_in_one_call(self, tmp_path):
        cache = self.make(tmp_path, {"built": 0})
        out = cache.clusters_for([Q, Q], [["Paris", "Lyon"], ["Paris", "Lyon"]])
        assert [c.labels for c in out] == [[0, 1], [0, 1]]
        assert cache.computed == 1

    def test_semantic_scorers_share_one_clustering(self, tmp_path):
        from abstain.scorers import SemanticClusterCount, SemanticEntropy
        from conftest import make_record

        counter = {"built": 0}
        cache = self.make(tmp_path, counter)
        records = [
            make_record(qid="a", sample_texts=("Paris", "Paris", "Paris", "Paris")),
            make_record(qid="b", sample_texts=("Paris", "Lyon", "Nice", "Rome")),
        ]
        entropy = SemanticEntropy(cache).score_many(records)
        count = SemanticClusterCount(cache).score_many(records)
        assert entropy[0] == 0.0 and entropy[1] == pytest.approx(np.log(4))
        assert count.tolist() == [1.0, 4.0]
        assert cache.computed == 2  # clustered once, read twice


class TestProbabilities:
    def test_frequency_probabilities(self):
        r = cluster_by_meaning(Q, ["a", "b", "a", "a"], judge())
        # distinct strings under a reflexive-only judge: a,b,a,a -> a joins cluster 0
        p = r.probabilities()
        assert p.sum() == pytest.approx(1.0)
        assert p[0] == pytest.approx(0.75)

    def test_weighted_probabilities_follow_mass_not_counts(self):
        r = cluster_by_meaning(Q, ["a", "b", "a"], judge())
        p = r.probabilities(weights=[0.1, 0.8, 0.1])
        assert p[0] == pytest.approx(0.2)
        assert p[1] == pytest.approx(0.8)

    def test_zero_total_weight_falls_back_to_counts(self):
        r = cluster_by_meaning(Q, ["a", "b", "a"], judge())
        assert np.allclose(r.probabilities(weights=[0, 0, 0]), r.probabilities())

    def test_rejects_bad_weights(self):
        r = cluster_by_meaning(Q, ["a", "b"], judge())
        with pytest.raises(ValueError, match="weights"):
            r.probabilities(weights=[1.0])
        with pytest.raises(ValueError, match="non-negative"):
            r.probabilities(weights=[-1.0, 2.0])


class TestBetweenBatchesHook:
    """The judge gives a thermal guard its chance after every forward pass."""

    def judge(self, hook):
        torch = pytest.importorskip("torch")
        from types import SimpleNamespace

        from abstain.entailment import NLIEntailment

        class Batch(dict):
            def to(self, device):
                return self

        judge = object.__new__(NLIEntailment)  # no checkpoint: only the loops are under test
        judge._torch = torch
        judge.tokenizer = lambda premises, hypotheses, **kw: Batch(n=len(premises))
        judge.model = lambda n: SimpleNamespace(logits=torch.zeros(n, 3))
        judge.batch_size, judge.max_length, judge.device = 4, 256, "cpu"
        judge.entail_index, judge.contradiction_index, judge.n_calls = 0, 2, 0
        judge.between_batches = hook
        return judge

    def test_called_once_per_batch_when_judging_pairs(self):
        calls = []
        judge = self.judge(lambda: calls.append(1))
        assert len(judge.entails(["p"] * 10, ["h"] * 10)) == 10
        assert len(calls) == 3  # batches of 4, 4 and 2

    def test_called_once_per_batch_when_reading_passages(self):
        calls = []
        judge = self.judge(lambda: calls.append(1))
        assert judge.probabilities(["p"] * 40, ["h"] * 40).shape == (40, 2)
        assert len(calls) == 3  # batches of 16, 16 and 8

    def test_no_hook_is_fine(self):
        judge = self.judge(None)
        assert judge.entails(["p"] * 5, ["h"] * 5) == [True] * 5


class TestShortestFirst:
    """Pairs are judged shortest first, and every answer still goes back to its own pair."""

    def judge(self):
        torch = pytest.importorskip("torch")
        from types import SimpleNamespace

        from abstain.entailment import NLIEntailment

        class Batch(dict):
            def to(self, device):
                return self

        def tokenizer(premises, hypotheses, **kw):
            seen.append([len(p) + len(h) for p, h in zip(premises, hypotheses)])
            return Batch(entailed=torch.tensor(["yes" in h for h in hypotheses]))

        def model(entailed):  # class 0 is "entailed" exactly when the hypothesis says yes
            logits = torch.zeros(len(entailed), 3)
            logits[:, 0], logits[:, 2] = entailed.float(), 0.5
            return SimpleNamespace(logits=logits)

        seen = []
        judge = object.__new__(NLIEntailment)
        judge._torch, judge.tokenizer, judge.model = torch, tokenizer, model
        judge.batch_size, judge.max_length, judge.device = 2, 256, "cpu"
        judge.entail_index, judge.contradiction_index, judge.n_calls = 0, 2, 0
        judge.between_batches = None
        return judge, seen

    def test_labels_come_back_in_the_order_asked(self):
        judge, seen = self.judge()
        hypotheses = ["a long no " * 5, "yes", "no", "a long yes " * 4, "yes yes"]
        assert judge.entails(["p"] * 5, hypotheses) == [False, True, False, True, True]
        lengths = [n for batch in seen for n in batch]
        assert lengths == sorted(lengths)

    def test_probabilities_come_back_in_the_order_asked(self):
        judge, seen = self.judge()
        hypotheses = ["a long yes " * 5, "no", "yes"]
        rows = judge.probabilities(["p"] * 3, hypotheses)
        assert rows[0, 0] > rows[1, 0] and rows[2, 0] > rows[1, 0]
        assert rows[0, 0] == pytest.approx(rows[2, 0])
        assert [n for batch in seen for n in batch] == sorted(len("p") + len(h) for h in hypotheses)

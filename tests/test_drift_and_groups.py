import numpy as np
import pytest

from abstain.conformal.drift import AdaptiveThreshold, Tripwire, score_drift
from abstain.conformal.grouped import calibrate_by_group
from abstain.conformal.selective import calibrate


def heterogeneous(seed=5, n=3000):
    """Three groups of very different difficulty, with an informative score."""
    rng = np.random.default_rng(seed)
    groups = rng.choice(["easy", "medium", "hard"], size=n, p=[0.4, 0.4, 0.2])
    base = {"easy": 0.10, "medium": 0.35, "hard": 0.65}
    difficulty = np.array([np.clip(rng.normal(base[g], 0.15), 0.01, 0.99) for g in groups])
    losses = (rng.random(n) < difficulty).astype(float)
    scores = np.clip(difficulty + rng.normal(0, 0.10, n), 0, 1)
    return scores, losses, groups


class TestDriftDetection:
    def test_quiet_on_the_same_distribution(self):
        rng = np.random.default_rng(6)
        report = score_drift(rng.normal(0.3, 0.1, 500), rng.normal(0.3, 0.1, 300))
        assert not report.drifted
        assert "stable" in report.summary()

    def test_fires_on_a_shifted_distribution(self):
        rng = np.random.default_rng(6)
        report = score_drift(rng.normal(0.3, 0.1, 500), rng.normal(0.6, 0.1, 300))
        assert report.drifted
        assert report.statistic > 0.5
        assert "DRIFTED" in report.summary()

    def test_needs_enough_points_to_say_anything(self):
        with pytest.raises(ValueError, match="at least 2"):
            score_drift([0.1], [0.2, 0.3])


class TestTripwire:
    """Stops answering when a block of incoming scores stops looking like calibration."""

    def reference(self, seed=0):
        return np.random.default_rng(seed).normal(0.3, 0.1, 4000)

    def test_stays_quiet_on_unchanged_traffic(self):
        # 100 blocks at an alarm level of 1 in 10,000: a trip here would be a false alarm
        wire = Tripwire(self.reference(), block=100, p_alarm=1e-4)
        assert wire.watch(np.random.default_rng(1).normal(0.3, 0.1, 10_000)) is None
        assert not wire.tripped and wire.seen == 10_000

    def test_trips_within_two_blocks_of_a_change_and_stays_tripped(self):
        rng = np.random.default_rng(2)
        wire = Tripwire(self.reference(), block=100, p_alarm=1e-4)
        before = rng.normal(0.3, 0.1, 1_030)   # the change arrives part-way through a block
        after = rng.normal(0.5, 0.1, 2_000)
        tripped_at = wire.watch(np.concatenate([before, after]))
        assert 1_030 < tripped_at <= 1_030 + 200
        assert tripped_at % 100 == 0           # it can only decide when a block is complete
        assert wire.last.drifted and wire.last.n_recent == 100
        # nothing after that changes its mind, and nothing more is counted
        assert wire.observe(0.3) is True and wire.seen == tripped_at

    def test_the_question_that_completes_the_block_was_answered_before_the_trip(self):
        wire = Tripwire(self.reference(), block=50, p_alarm=1e-3)
        said = [wire.observe(score) for score in np.full(50, 0.9)]
        assert said[:-1] == [False] * 49 and said[-1] is True

    def test_does_not_decide_on_part_of_a_block(self):
        wire = Tripwire(self.reference(), block=100, p_alarm=1e-3)
        assert wire.watch(np.full(99, 0.9)) is None and wire.last is None

    def test_reset_starts_again(self):
        wire = Tripwire(self.reference(), block=50, p_alarm=1e-3)
        assert wire.watch(np.full(50, 0.9)) == 50
        wire.reset()
        assert not wire.tripped and wire.seen == 0 and wire.last is None

    def test_a_change_that_leaves_the_scores_alone_is_not_seen(self):
        # the documented blind spot: same scores, different meaning
        wire = Tripwire(self.reference(), block=100, p_alarm=1e-4)
        assert wire.watch(np.random.default_rng(3).normal(0.3, 0.1, 3_000)) is None

    @pytest.mark.parametrize("bad", [{"block": 1}, {"p_alarm": 0.0}, {"p_alarm": 1.0}])
    def test_rejects_settings_that_cannot_work(self, bad):
        with pytest.raises(ValueError):
            Tripwire(self.reference(), **bad)

    def test_needs_reference_scores(self):
        with pytest.raises(ValueError):
            Tripwire([0.1])


class TestAdaptiveThreshold:
    def test_rejects_thresholds_without_hysteresis(self):
        with pytest.raises(ValueError, match="alpha"):
            AdaptiveThreshold(alpha=1.5)
        with pytest.raises(ValueError, match="level"):
            AdaptiveThreshold(alpha=0.1, level=0.0)

    def test_errors_tighten_and_successes_loosen(self):
        at = AdaptiveThreshold(alpha=0.10, level=0.5, lr=0.05, initial_scores=np.linspace(0, 1, 100))
        before = at.level
        at.observe(0.1, 1.0)  # answered and wrong
        assert at.level < before
        tightened = at.level
        for _ in range(5):
            at.observe(0.1, 0.0)  # answered and right
        assert at.level > tightened

    def test_refusals_update_the_window_but_not_the_level(self):
        at = AdaptiveThreshold(alpha=0.10, level=0.5, initial_scores=[0.1, 0.5, 0.9])
        level = at.level
        at.observe(0.42)
        assert at.level == level

    def test_rejects_non_binary_loss(self):
        at = AdaptiveThreshold(alpha=0.1, initial_scores=[0.1, 0.2])
        with pytest.raises(ValueError, match="loss"):
            at.observe(0.1, 0.5)

    def test_tracks_the_target_through_a_shift(self):
        """The guarantee the frozen threshold cannot offer: survive a moving input."""
        rng = np.random.default_rng(7)
        at = AdaptiveThreshold(alpha=0.10, level=0.4, lr=0.05, initial_scores=rng.random(200))
        for t in range(6000):
            difficulty = float(np.clip(rng.random() + (0.0 if t < 3000 else 0.3), 0, 1))
            if at.admits(difficulty):
                at.observe(difficulty, 1.0 if rng.random() < difficulty else 0.0)
            else:
                at.observe(difficulty)
        assert abs(at.realised_risk - 0.10) < 0.06, at.realised_risk

    def test_empty_window_refuses_everything(self):
        at = AdaptiveThreshold(alpha=0.1)
        assert at.threshold == -np.inf
        assert not at.admits(0.0)


class TestGroupConditional:
    def test_marginal_control_can_hide_a_violated_subgroup(self):
        """The result that motivates group-conditional calibration."""
        scores, losses, groups = heterogeneous()
        alpha = 0.15
        cal = calibrate(scores, losses, alpha=alpha, delta=0.05)
        assert cal.feasible
        admitted = scores <= cal.threshold
        # the overall promise is kept
        assert losses[admitted].mean() <= alpha
        # yet at least one subgroup is served worse than promised
        per_group = {
            g: losses[admitted & (groups == g)].mean()
            for g in set(groups)
            if (admitted & (groups == g)).sum() > 0
        }
        assert any(r > alpha for r in per_group.values()), per_group

    def test_group_conditional_never_violates_a_certified_group(self):
        scores, losses, groups = heterogeneous()
        alpha = 0.15
        grouped = calibrate_by_group(scores, losses, groups, alpha=alpha, delta=0.05)
        for g in grouped.certified_groups:
            mask = (groups == g) & (scores <= grouped.threshold_for(g))
            if mask.sum():
                assert losses[mask].mean() <= alpha + 0.02, (g, losses[mask].mean())

    def test_unseen_groups_refuse_rather_than_guess(self):
        scores, losses, groups = heterogeneous()
        grouped = calibrate_by_group(scores, losses, groups, alpha=0.15, delta=0.05)
        assert grouped.threshold_for("never-seen") == -np.inf
        assert not grouped.admits(-1e9, "never-seen")

    def test_small_groups_are_not_certified(self):
        scores, losses, groups = heterogeneous()
        groups = groups.copy()
        groups[:10] = "tiny"
        grouped = calibrate_by_group(
            scores, losses, groups, alpha=0.15, delta=0.05, min_group_size=50
        )
        assert "tiny" in grouped.unseen_groups
        assert grouped.threshold_for("tiny") == -np.inf

    def test_budget_is_split_across_certified_groups(self):
        scores, losses, groups = heterogeneous()
        grouped = calibrate_by_group(scores, losses, groups, alpha=0.15, delta=0.06)
        n_groups = len(grouped.per_group)
        for cal in grouped.per_group.values():
            assert cal.delta == pytest.approx(0.06 / n_groups)

    def test_raises_when_no_group_is_large_enough(self):
        scores, losses, groups = heterogeneous(n=60)
        with pytest.raises(ValueError, match="min_group_size"):
            calibrate_by_group(scores, losses, groups, alpha=0.15, min_group_size=500)

    def test_rejects_misaligned_inputs(self):
        with pytest.raises(ValueError, match="align"):
            calibrate_by_group([0.1, 0.2], [0.0, 1.0], ["a"], alpha=0.1)

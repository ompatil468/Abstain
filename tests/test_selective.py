import numpy as np
import pytest
from scipy.stats import binom

from abstain.conformal import binomial_risk_ucb, calibrate, candidate_grid
from abstain.conformal.selective import certificate_floor


class TestRiskBound:
    def test_zero_errors_matches_closed_form(self):
        # CP upper bound with k=0 reduces to 1 - delta**(1/n)
        assert binomial_risk_ucb(0, 10, 0.05) == pytest.approx(1 - 0.05 ** (1 / 10))

    def test_degenerate_inputs_are_vacuous_not_optimistic(self):
        assert binomial_risk_ucb(0, 0, 0.05) == 1.0
        assert binomial_risk_ucb(5, 5, 0.05) == 1.0

    def test_bound_tightens_with_more_data(self):
        wide = binomial_risk_ucb(5, 50, 0.05)
        tight = binomial_risk_ucb(50, 500, 0.05)
        assert 0.1 < tight < wide

    def test_monotone_in_errors_and_confidence(self):
        assert binomial_risk_ucb(1, 100, 0.05) < binomial_risk_ucb(10, 100, 0.05)
        assert binomial_risk_ucb(5, 100, 0.10) < binomial_risk_ucb(5, 100, 0.01)

    @pytest.mark.parametrize("k,n", [(0, 20), (3, 50), (17, 200), (99, 100)])
    def test_equivalent_to_exact_binomial_test(self, k, n):
        # ucb <= alpha must hold exactly when the one-sided binomial p-value <= delta
        delta = 0.05
        ucb = binomial_risk_ucb(k, n, delta)
        for alpha in np.linspace(0.01, 0.99, 50):
            assert (ucb <= alpha) == (binom.cdf(k, n, alpha) <= delta)


class TestCertificateFloor:
    def test_known_values(self):
        assert certificate_floor(0.01, 0.05) == 299
        assert certificate_floor(0.05, 0.05) == 59
        assert certificate_floor(0.10, 0.05) == 29

    @pytest.mark.parametrize("alpha", [0.01, 0.05, 0.10, 0.25])
    @pytest.mark.parametrize("delta", [0.01, 0.05, 0.10])
    def test_is_the_exact_tipping_point(self, alpha, delta):
        n = certificate_floor(alpha, delta)
        assert binomial_risk_ucb(0, n, delta) <= alpha
        assert binomial_risk_ucb(0, n - 1, delta) > alpha

    def test_stricter_targets_cost_more_data(self):
        floors = [certificate_floor(a, 0.05) for a in (0.20, 0.10, 0.05, 0.01)]
        assert floors == sorted(floors)

    def test_calibration_below_the_floor_cannot_certify(self):
        # 20 points can never certify 5% risk at 95% confidence, however clean
        cal = calibrate(np.linspace(0, 1, 20), np.zeros(20), alpha=0.05, delta=0.05)
        assert not cal.feasible


class TestGrid:
    def test_ascending_and_deduplicated(self):
        grid = candidate_grid([0.5, 0.1, 0.5, 0.9, 0.3])
        assert np.all(np.diff(grid) > 0)
        assert grid.size == 4

    def test_respects_budget_on_large_input(self):
        grid = candidate_grid(np.random.default_rng(0).normal(size=10_000), n_grid=32)
        assert grid.size <= 32

    def test_ignores_losses_entirely(self):
        # the grid is a function of scores alone; this is what buys FWER control
        scores = np.linspace(0, 1, 100)
        assert np.array_equal(candidate_grid(scores), candidate_grid(scores[::-1]))


class TestCalibrate:
    def test_perfect_score_answers_nearly_everything(self):
        rng = np.random.default_rng(0)
        losses = (rng.random(2000) < 0.3).astype(float)
        cal = calibrate(losses, losses, alpha=0.05, delta=0.05)
        assert cal.feasible
        # a score equal to the loss separates perfectly, so we should recover
        # close to the full correct subset (70% of the data)
        assert cal.coverage == pytest.approx(0.70, abs=0.02)
        assert cal.errors == 0

    def test_useless_score_cannot_beat_the_base_rate(self):
        rng = np.random.default_rng(1)
        n = 2000
        cal = calibrate(
            rng.random(n), (rng.random(n) < 0.40).astype(float), alpha=0.10, delta=0.05
        )
        # no threshold can certify 10% risk when every subset averages 40%
        assert not cal.feasible
        assert cal.threshold == -np.inf

    def test_infeasible_calibration_refuses_everything(self):
        cal = calibrate(
            np.linspace(0, 1, 100), np.ones(100), alpha=0.05, delta=0.05
        )
        assert not cal.feasible
        assert not cal.admits(-1e9)
        assert "infeasible" in cal.summary()

    def test_coverage_grows_with_the_risk_budget(self):
        rng = np.random.default_rng(2)
        n = 6000
        d = rng.random(n)
        scores, losses = d, (rng.random(n) < d).astype(float)
        cals = [calibrate(scores, losses, alpha=a, delta=0.05) for a in (0.10, 0.20, 0.35)]
        assert all(c.feasible for c in cals)
        coverages = [c.coverage for c in cals]
        assert coverages[0] < coverages[1] < coverages[2]

    def test_rejects_malformed_input(self):
        with pytest.raises(ValueError, match="binary"):
            calibrate([0.1, 0.2], [0.5, 1.0], alpha=0.1)
        with pytest.raises(ValueError, match="align"):
            calibrate([0.1, 0.2], [1.0], alpha=0.1)
        with pytest.raises(ValueError, match="alpha"):
            calibrate([0.1, 0.2], [1.0, 0.0], alpha=1.5)
        with pytest.raises(ValueError, match="empty"):
            calibrate([], [], alpha=0.1)

    def test_both_methods_certify_but_bonferroni_pays_for_the_grid(self):
        rng = np.random.default_rng(3)
        d = rng.random(3000)
        scores, losses = d, (rng.random(3000) < d).astype(float)
        fs = calibrate(scores, losses, alpha=0.10, delta=0.05, method="fixed_sequence")
        bf = calibrate(scores, losses, alpha=0.10, delta=0.05, method="bonferroni")
        assert fs.feasible and bf.feasible
        assert fs.risk_ucb <= fs.alpha and bf.risk_ucb <= bf.alpha


class TestGuaranteeHolds:
    """The claim the whole project rests on, checked against analytic truth.

    With difficulty d ~ U(0,1), loss | d ~ Bernoulli(d), and score = d, the true
    selective risk is exactly R(L) = E[d | d <= L] = L/2. So we can compute the
    real risk of a calibrated threshold in closed form instead of estimating it
    from a finite test set, and check the violation rate directly.
    """

    @staticmethod
    def _trial(alpha, delta, n_cal, runs, method="fixed_sequence", seed=0):
        rng = np.random.default_rng(seed)
        violations = feasible = 0
        coverages = []
        for _ in range(runs):
            d = rng.random(n_cal)
            losses = (rng.random(n_cal) < d).astype(float)
            cal = calibrate(d, losses, alpha=alpha, delta=delta, method=method)
            if not cal.feasible:
                continue
            feasible += 1
            coverages.append(cal.coverage)
            if cal.threshold / 2.0 > alpha:
                violations += 1
        return violations / runs, feasible / runs, float(np.mean(coverages or [np.nan]))

    @pytest.mark.parametrize("method", ["fixed_sequence", "multi_start", "fallback", "bonferroni"])
    @pytest.mark.parametrize(
        "alpha,delta,n_cal", [(0.10, 0.10, 3000), (0.20, 0.05, 1500), (0.05, 0.20, 8000)]
    )
    def test_violation_rate_stays_under_delta(self, method, alpha, delta, n_cal):
        runs = 300
        rate, feas, cov = self._trial(
            alpha, delta, n_cal, runs, method, seed=abs(hash((alpha, delta, method))) % 2**31
        )
        slack = 3 * np.sqrt(delta * (1 - delta) / runs)
        assert rate <= delta + slack, f"violated {rate:.3f} > {delta} + {slack:.3f}"
        # a method that certifies nothing has no violations either; that is not a pass
        assert feas >= 0.5, f"only {feas:.0%} of runs certified anything (cov {cov:.3f})"

    def test_fixed_sequence_yields_more_coverage_than_bonferroni(self):
        """Measured, not assumed: the multiplicity correction is the expensive part."""
        kw = dict(alpha=0.10, delta=0.10, n_cal=3000, runs=200, seed=99)
        _, _, cov_fs = self._trial(method="fixed_sequence", **kw)
        _, _, cov_bf = self._trial(method="bonferroni", **kw)
        assert cov_fs > cov_bf * 1.2

    def test_guarantee_survives_a_weak_score(self):
        # score only loosely related to difficulty: coverage should fall, not validity
        rng = np.random.default_rng(11)
        runs, alpha, delta = 300, 0.15, 0.10
        violations = 0
        feasible = 0
        for _ in range(runs):
            d = rng.random(800)
            losses = (rng.random(800) < d).astype(float)
            noisy = np.clip(d + rng.normal(0, 0.25, size=d.size), 0, 1)
            cal = calibrate(noisy, losses, alpha=alpha, delta=delta)
            if not cal.feasible:
                continue
            feasible += 1
            # true risk of the selected region, by conditioning on the noisy score
            admitted = noisy <= cal.threshold
            if d[admitted].mean() > alpha + 0.05:
                violations += 1
        assert feasible > 0
        assert violations / runs <= delta + 0.05


class TestMultiStart:
    """Several fixed sequences sharing the error budget."""

    @staticmethod
    def one_early_error(n=600, seed=0):
        # a strong continuous score, except that the single most confident answer
        # is wrong -- a mislabelled gold answer, say
        rng = np.random.default_rng(seed)
        d = np.sort(rng.random(n))
        losses = (rng.random(n) < d * 0.25).astype(float)
        losses[0] = 1.0
        losses[1:80] = 0.0
        return d, losses

    def test_survives_an_error_among_the_most_confident_answers(self):
        """The failure a single fixed sequence cannot recover from."""
        scores, losses = self.one_early_error()
        single = calibrate(scores, losses, alpha=0.10, delta=0.05, method="fixed_sequence")
        multi = calibrate(scores, losses, alpha=0.10, delta=0.05, method="multi_start")
        assert not single.feasible
        assert multi.feasible
        assert multi.risk_ucb <= 0.10
        assert multi.coverage > 0.2

    def test_one_start_is_an_ordinary_fixed_sequence(self):
        rng = np.random.default_rng(4)
        d = rng.random(3000)
        losses = (rng.random(3000) < d).astype(float)
        a = calibrate(d, losses, alpha=0.15, delta=0.05, method="fixed_sequence")
        b = calibrate(d, losses, alpha=0.15, delta=0.05, method="multi_start", n_starts=1)
        assert a.threshold == b.threshold
        assert a.risk_ucb == pytest.approx(b.risk_ucb)

    def test_each_start_is_tested_at_a_share_of_the_budget(self):
        rng = np.random.default_rng(5)
        d = rng.random(3000)
        losses = (rng.random(3000) < d).astype(float)
        cal = calibrate(d, losses, alpha=0.15, delta=0.06, method="multi_start", n_starts=3)
        assert cal.feasible and cal.delta == 0.06
        expected = binomial_risk_ucb(cal.errors, cal.answered, 0.06 / 3)
        assert cal.risk_ucb == pytest.approx(expected)

    def test_infeasible_data_still_refuses_everything(self):
        cal = calibrate(
            np.linspace(0, 1, 400), np.ones(400), alpha=0.05, delta=0.05, method="multi_start"
        )
        assert not cal.feasible and cal.threshold == -np.inf

    def test_rejects_a_nonsensical_number_of_starts(self):
        with pytest.raises(ValueError, match="n_starts"):
            calibrate([0.1, 0.2], [0.0, 1.0], alpha=0.1, method="multi_start", n_starts=0)


class TestFallback:
    """One sequence with several entry points: a failure pauses the search, not ends it."""

    @staticmethod
    def linear(n=3000, seed=4):
        rng = np.random.default_rng(seed)
        d = rng.random(n)
        return d, (rng.random(n) < d).astype(float)

    @staticmethod
    def pocket_of_errors(n=1800, seed=0):
        # a good score with a cluster of wrong answers just past the most confident
        # ones: the shape a consistently-wrong model leaves behind
        rng = np.random.default_rng(seed)
        u = np.sort(rng.random(n))
        p = np.where((u > 0.05) & (u < 0.09), 0.5, 0.004 + 0.2 * u**3)
        return u, (rng.random(n) < p).astype(float)

    def test_survives_an_error_among_the_most_confident_answers(self):
        scores, losses = TestMultiStart.one_early_error()
        single = calibrate(scores, losses, alpha=0.10, delta=0.05, method="fixed_sequence")
        fallback = calibrate(scores, losses, alpha=0.10, delta=0.05, method="fallback")
        assert not single.feasible
        assert fallback.feasible
        assert fallback.risk_ucb <= 0.10
        assert fallback.coverage > 0.2

    def test_resumes_past_a_pocket_of_errors(self):
        """Where a fixed sequence stops for good, this picks up at the next entry point."""
        certified = {"fixed_sequence": 0, "fallback": 0}
        for seed in range(30):
            scores, losses = self.pocket_of_errors(seed=seed)
            for method in certified:
                cal = calibrate(scores, losses, alpha=0.075, delta=0.05, method=method)
                certified[method] += cal.feasible and cal.coverage > 0.3
        assert certified["fallback"] >= 15
        assert certified["fallback"] > 3 * max(certified["fixed_sequence"], 1)

    def test_one_entry_point_is_an_ordinary_fixed_sequence(self):
        scores, losses = self.linear()
        a = calibrate(scores, losses, alpha=0.15, delta=0.05, method="fixed_sequence")
        b = calibrate(scores, losses, alpha=0.15, delta=0.05, method="fallback", n_starts=1)
        assert a.threshold == b.threshold
        assert a.risk_ucb == pytest.approx(b.risk_ucb)

    def test_passes_hand_their_level_on_and_failures_drop_it(self):
        scores, losses = self.pocket_of_errors()
        delta = 0.06
        cal = calibrate(scores, losses, alpha=0.075, delta=delta, method="fallback", n_starts=3)
        levels = [row["level"] for row in cal.trace]
        share = delta / 3
        # every test is run at a whole number of shares, never more than the budget
        assert all(level <= delta + 1e-12 for level in levels)
        assert all(abs(level / share - round(level / share)) < 1e-9 for level in levels)
        for before, after in zip(cal.trace, cal.trace[1:]):
            if before["passed"]:
                assert after["level"] >= before["level"] - 1e-12
            else:
                # a failure forfeits what it held; only a fresh share can follow it
                assert after["level"] <= share + 1e-12
        # and each bound is the bound at the level that test was actually given
        for row in cal.trace:
            expected = binomial_risk_ucb(row["errors"], row["answered"], row["level"])
            assert row["risk_ucb"] == pytest.approx(expected)

    def test_the_whole_budget_is_spent_once_and_only_once(self):
        """Entry points the data cannot reach give their share to the last one that exists."""
        scores, losses = self.linear(n=300)
        cal = calibrate(scores, losses, alpha=0.20, delta=0.06, method="fallback", n_starts=3)
        fresh = [cal.trace[0]["level"]]
        for before, after in zip(cal.trace, cal.trace[1:]):
            fresh.append(after["level"] - (before["level"] if before["passed"] else 0.0))
        assert sum(fresh) == pytest.approx(0.06)
        assert min(fresh) >= -1e-12

    def test_entry_points_depend_on_scores_alone(self):
        """Where fresh budget enters is fixed before a single label is looked at."""
        scores, _ = self.linear()
        kw = dict(alpha=0.15, delta=0.06, method="fallback", n_starts=3)
        # all answers wrong: nothing is ever handed on, so each test's level is its own share
        failing = calibrate(scores, np.ones_like(scores), **kw)
        entries_failing = {row["answered"]: row["level"] for row in failing.trace}
        # all answers right: every level is handed on, so the increments are the shares
        passing = calibrate(scores, np.zeros_like(scores), **kw)
        entries_passing, held = {}, 0.0
        for row in passing.trace:
            if row["level"] - held > 1e-12:
                entries_passing[row["answered"]] = row["level"] - held
            held = row["level"]
        assert entries_failing.keys() == entries_passing.keys()
        assert len(entries_failing) == 3
        for answered, share in entries_failing.items():
            assert share == pytest.approx(entries_passing[answered]) == pytest.approx(0.02)

    def test_true_risk_of_a_ragged_curve_stays_under_the_target(self):
        """Validity where the risk curve is not monotone, against a known truth."""
        rng = np.random.default_rng(21)
        alpha, delta, runs, wrong = 0.075, 0.10, 300, 0

        def risk_below(threshold, m=200_000):
            u = np.random.default_rng(99).random(m)
            p = np.where((u > 0.05) & (u < 0.09), 0.5, 0.004 + 0.2 * u**3)
            keep = u <= threshold
            return p[keep].mean() if keep.any() else 0.0

        for _ in range(runs):
            u = rng.random(1500)
            p = np.where((u > 0.05) & (u < 0.09), 0.5, 0.004 + 0.2 * u**3)
            cal = calibrate(u, (rng.random(1500) < p).astype(float), alpha=alpha, delta=delta, method="fallback")
            wrong += cal.feasible and risk_below(cal.threshold) > alpha
        assert wrong / runs <= delta + 3 * np.sqrt(delta * (1 - delta) / runs)

    def test_infeasible_data_still_refuses_everything(self):
        cal = calibrate(
            np.linspace(0, 1, 400), np.ones(400), alpha=0.05, delta=0.05, method="fallback"
        )
        assert not cal.feasible and cal.threshold == -np.inf
        assert cal.method == "fallback"

    def test_rejects_a_nonsensical_number_of_starts(self):
        with pytest.raises(ValueError, match="n_starts"):
            calibrate([0.1, 0.2], [0.0, 1.0], alpha=0.1, method="fallback", n_starts=0)

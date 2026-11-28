"""
Count processes (maxlike.func.count_process): the recursions against naive
loops, the edge cases that reduce to simpler models, derivatives of the
composed models, simulation and parameter recovery on synthetic data. The
finite-difference checks of the Funcs themselves are also in
derivatives_test.py.
"""
import os
import sys
import unittest
import numpy as np
from scipy.special import gammaln
import maxlike
from maxlike.func import (Ingarch, Hawkes, HawkesBinned, Take, Scalar, Sum,
                          simulate_ingarch, simulate_hawkes,
                          simulate_hawkes_counts, branching_ratio)
from .numdiff import derivative_errors

STUDY = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "docs", "studies", "counts")
sys.path.insert(0, STUDY)

import count_models  # noqa: E402


def scalar(k):
    f = Sum(1)
    f.add(Scalar(), k, [])
    return f


def ingarch_loop(s, counts, a, b, u0=0.0):
    """log lambda from the definition, hour by hour"""
    ll = np.zeros(len(counts))
    for h in range(len(counts)):
        if h == 0:
            ll[h] = s[h] + u0
        else:
            ll[h] = s[h] + a * np.log1p(counts[h - 1]) + \
                b * (ll[h - 1] - s[h - 1])
    return ll


def hawkes_loglik_loop(times, eta, alpha, beta, width=1.0):
    """sum log lambda(t_i) - integral, with the O(n^2) double sum"""
    n_bins = len(eta)
    end = n_bins * width
    mu = np.exp(eta)
    ll = 0.0
    for i, t in enumerate(times):
        lam = mu[min(int(t // width), n_bins - 1)] + \
            alpha * np.exp(-beta * (t - times[:i])).sum()
        ll += np.log(lam)
    ll -= (mu * width).sum()
    ll -= alpha / beta * (1 - np.exp(-beta * (end - times))).sum()
    return ll


class TestIngarch(unittest.TestCase):

    def setUp(self):
        rng = np.random.RandomState(0)
        self.counts = rng.poisson(3, 40)
        self.s = rng.normal(1, .3, 40)

    def test_recursion(self):
        a, b = .3, .45
        u = Ingarch(self.counts)([a, b]).values
        np.testing.assert_allclose(
            self.s + u, ingarch_loop(self.s, self.counts, a, b), atol=1e-12)
        u = Ingarch(self.counts, init=.7)([a, b]).values
        np.testing.assert_allclose(
            self.s + u, ingarch_loop(self.s, self.counts, a, b, .7),
            atol=1e-12)

    def test_estimated_initial_value(self):
        f = Ingarch(self.counts, estimate_init=True)
        np.testing.assert_allclose(
            f([.3, .45, .7]).values,
            Ingarch(self.counts, init=.7)([.3, .45]).values, atol=1e-12)

    def test_static_limits(self):
        # a = b = 0: no dynamics. b = 0: only the last count matters
        np.testing.assert_array_equal(
            Ingarch(self.counts)([0., 0.]).values, 0)
        u = Ingarch(self.counts)([.4, 0.]).values
        np.testing.assert_allclose(u[1:], .4 * np.log1p(self.counts[:-1]))
        self.assertEqual(u[0], 0)

    def test_two_series_equal_one_series_each(self):
        counts = np.vstack([self.counts, self.counts[::-1]])
        both = Ingarch(counts)([.3, .45]).values
        for k in range(2):
            np.testing.assert_allclose(
                both[k], Ingarch(counts[k])([.3, .45]).values)

    def test_derivatives_in_models(self):
        cells = np.arange(40) % 4
        model = Sum(1)
        model.add(Take(cells), 0, 0)
        model.add(Ingarch(self.counts), [1, 2], 0)
        params = [np.array([1., .8, 1.2, .9]), .3, .45]
        for use_eval in (True, False):
            self.assertEqual(derivative_errors(
                model, params, use_eval=use_eval, rtol=1e-4, atol=1e-6), [])

    def test_fit_recovers_parameters(self):
        rng = np.random.default_rng(1)
        T = 3000
        s = 1.0 + .5 * np.sin(2 * np.pi * np.arange(T) / 24)
        counts, _ = simulate_ingarch(s, .25, .4, rng=rng)
        counts = counts[0]
        model = Sum(1)
        model.add(Take(np.arange(T) % 24), 0, 0)
        model.add(Ingarch(counts), [1, 2], 0)
        mle = maxlike.Poisson()
        mle.model = model
        mle.add_param(np.zeros(24), name="season")
        mle.add_param(0.05, name="a")
        mle.add_param(0.1, name="b")
        mle.fit(N=np.ones(T), X=counts, max_steps=60)
        a, b = [float(np.ma.getdata(p)) for p in mle.get_params()[1:]]
        se = mle.std_error()[-2:]
        self.assertLess(abs(a - .25), 4 * se[0])
        self.assertLess(abs(b - .4), 4 * se[1])
        self.assertLess(abs(a - .25), .05)
        self.assertLess(abs(b - .4), .1)

    def test_negative_binomial_fit(self):
        rng = np.random.default_rng(2)
        T = 3000
        s = np.full(T, 1.2)
        counts, _ = simulate_ingarch(s, .2, .5, r=5., rng=rng)
        counts = counts[0]
        model = Sum(1)
        model.add(Take(np.zeros(T, dtype=int)), 0, 0)
        model.add(Ingarch(counts), [1, 2], 0)
        mle = maxlike.NegativeBinomial(scale=5.)
        mle.model = model
        mle.add_param(np.zeros(1), name="level")
        mle.add_param(0.05, name="a")
        mle.add_param(0.1, name="b")
        mle.fit(N=np.ones(T), X=counts, max_steps=60)
        a, b = [float(np.ma.getdata(p)) for p in mle.get_params()[1:]]
        self.assertLess(abs(a - .2), .06)
        self.assertLess(abs(b - .5), .15)

    def test_simulation_continues_from_state(self):
        # state + next count reproduce the filter one hour later
        counts = self.counts
        f = Ingarch(counts)
        params = [.3, .45]
        u_last, n_last = f.state(params)
        longer = np.append(counts, 7)
        u_next = Ingarch(longer)(params).values[-1]
        out, loglam = simulate_ingarch(np.zeros(1), .3, .45,
                                       state=(u_last, n_last), rng=0)
        self.assertAlmostEqual(loglam[0, 0], u_next, places=12)
        # the paths of a long simulation are consistent with the recursion
        c, ll = simulate_ingarch(np.full(50, .5), .3, .45, n_paths=3, rng=3)
        for p in range(3):
            np.testing.assert_allclose(
                ll[p], ingarch_loop(np.full(50, .5), c[p], .3, .45),
                atol=1e-10)

    def test_simulated_mean_matches_theory(self):
        # a = 0: Poisson with mean exp(s); negative binomial has the same mean
        # and the variance m + m^2 / r
        s = np.full(20000, np.log(3.))
        c, _ = simulate_ingarch(s, 0., 0., rng=0)
        self.assertAlmostEqual(c.mean(), 3., delta=.05)
        self.assertAlmostEqual(c.var(), 3., delta=.2)
        c, _ = simulate_ingarch(s, 0., 0., r=2., rng=0)
        self.assertAlmostEqual(c.var(), 3. + 9. / 2, delta=.4)


class TestHawkes(unittest.TestCase):

    def setUp(self):
        rng = np.random.RandomState(1)
        self.n_bins = 12
        self.times = np.sort(rng.uniform(0, self.n_bins, 50))
        self.eta = rng.normal(-.3, .3, self.n_bins)

    def test_log_likelihood_against_double_sum(self):
        for alpha, beta in ((.4, 1.3), (1.2, .5)):
            f = Hawkes(self.times, self.n_bins)
            score = f([self.eta, np.log(alpha), np.log(beta)]).values
            self.assertAlmostEqual(
                score.sum(),
                hawkes_loglik_loop(self.times, self.eta, alpha, beta),
                places=9)

    def test_width_of_the_bins(self):
        # the same process with the time axis rescaled: bins of 2 units
        f = Hawkes(self.times, self.n_bins // 2, width=2.)
        eta = self.eta[:6]
        self.assertAlmostEqual(
            f([eta, np.log(.4), np.log(1.3)]).values.sum(),
            hawkes_loglik_loop(self.times, eta, .4, 1.3, width=2.), places=9)

    def test_no_excitation_is_the_poisson_process(self):
        # alpha -> 0: sum_i eta[bin(t_i)] - sum_h exp(eta[h])
        f = Hawkes(self.times, self.n_bins)
        score = f([self.eta, -40., 0.]).values.sum()
        expected = self.eta[self.times.astype(int)].sum() - \
            np.exp(self.eta).sum()
        self.assertAlmostEqual(score, expected, places=8)

    def test_derivatives_in_models(self):
        cells = np.arange(self.n_bins) % 3
        eta_model = Sum(1)
        eta_model.add(Take(cells), 0, 0)
        model = Hawkes(self.times, self.n_bins) @ [
            eta_model, scalar(1), scalar(2)]
        params = [np.array([-.2, -.5, .1]), np.log(.4), np.log(1.3)]
        for use_eval in (True, False):
            self.assertEqual(derivative_errors(
                model, params, use_eval=use_eval, rtol=1e-4, atol=1e-6), [])

    def test_validation(self):
        with self.assertRaises(ValueError):
            Hawkes([2., 1.], 5)
        with self.assertRaises(ValueError):
            Hawkes([1., 5.], 5)

    def test_thinning_mean_and_state(self):
        # stationary mean number of events: mu T / (1 - alpha / beta)
        mu, alpha, beta, n_bins = 2., .6, 1.5, 400
        rng = np.random.default_rng(0)
        times, ex = simulate_hawkes(np.full(n_bins, mu), alpha, beta,
                                    rng=rng)
        expected = mu * n_bins / (1 - alpha / beta)
        self.assertAlmostEqual(len(times) / expected, 1., delta=.06)
        # the returned state is the excitation at the end of the last bin
        f = Hawkes(times, n_bins)
        self.assertAlmostEqual(
            f.excitation([None, np.log(alpha), np.log(beta)]), ex, places=8)
        # counts per bin sum to the events
        counts = simulate_hawkes_counts(np.full(30, mu), alpha, beta,
                                        n_paths=4, rng=1)
        self.assertEqual(counts.shape, (4, 30))

    def test_thinning_with_unequal_edges_and_start_state(self):
        # with alpha = 0 it is a Poisson process: counts ~ mu * width
        edges = np.array([0., .5, 2., 6., 6.25])
        mu = np.array([4., 1., .5, 8.])
        counts = simulate_hawkes_counts(mu, 0., 1., edges=edges,
                                        n_paths=4000, rng=0).mean(0)
        np.testing.assert_allclose(counts, mu * np.diff(edges), rtol=.06)
        # a start excitation decays: E[events in (0, inf)] = ex / beta
        # for a pure decay with no baseline and no self-excitation
        counts = simulate_hawkes_counts(np.array([0.]), 0., 2.,
                                        excitation=3., edges=[0., 50.],
                                        n_paths=4000, rng=1)
        self.assertAlmostEqual(counts.mean(), 1.5, delta=.06)

    def test_fit_recovers_parameters(self):
        rng = np.random.default_rng(5)
        n_bins = 600
        mu = np.where(np.arange(n_bins) % 24 < 12, 1.5, .5)
        alpha, beta = .6, 1.2
        times, _ = simulate_hawkes(mu, alpha, beta, rng=rng)
        eta_model = Sum(1)
        eta_model.add(Take((np.arange(n_bins) % 24 >= 12).astype(int)), 0, 0)
        mle = maxlike.LogLikelihood()
        mle.model = Hawkes(times, n_bins) @ [eta_model, scalar(1),
                                              scalar(2)]
        mle.add_param(np.zeros(2), name="season")
        mle.add_param(np.log(.3), name="log_alpha")
        mle.add_param(np.log(1.), name="log_beta")
        mle.fit(N=np.ones(n_bins), max_steps=80)
        season, la, lb = [np.ma.getdata(p) for p in mle.get_params()]
        se = mle.std_error()
        np.testing.assert_allclose(np.exp(season), [1.5, .5], rtol=.15)
        self.assertLess(abs(la - np.log(alpha)), 4 * se[-2])
        self.assertLess(abs(lb - np.log(beta)), 4 * se[-1])
        self.assertLess(branching_ratio(la, lb), 1)
        self.assertAlmostEqual(branching_ratio(la, lb), alpha / beta,
                               delta=.08)


class TestHawkesBinned(unittest.TestCase):

    def setUp(self):
        rng = np.random.RandomState(2)
        self.counts = rng.poisson(3, 30)

    def test_mean_against_double_sum(self):
        eta = np.full(30, .2)
        alpha, beta = .5, .9
        log_m = HawkesBinned(self.counts)(
            [eta, np.log(alpha), np.log(beta)]).values
        c = ((1 - np.exp(-beta)) / beta) ** 2
        m = np.array([
            np.exp(.2) + alpha * c * sum(
                self.counts[k] * np.exp(-beta * (h - k - 1))
                for k in range(h)) for h in range(30)])
        np.testing.assert_allclose(log_m, np.log(m), atol=1e-12)

    def test_no_excitation_is_a_static_model(self):
        eta = np.linspace(0, 1, 30)
        log_m = HawkesBinned(self.counts)([eta, -50., 0.]).values
        np.testing.assert_allclose(log_m, eta, atol=1e-12)

    def test_derivatives_in_models(self):
        cells = np.arange(30) % 3
        eta_model = Sum(1)
        eta_model.add(Take(cells), 0, 0)
        model = HawkesBinned(self.counts) @ [eta_model, scalar(1),
                                             scalar(2)]
        params = [np.array([.8, 1., 1.2]), np.log(.4), np.log(.9)]
        for use_eval in (True, False):
            self.assertEqual(derivative_errors(
                model, params, use_eval=use_eval, rtol=1e-4, atol=1e-6), [])

    def test_fit_close_to_the_event_time_model(self):
        # hourly counts of a Hawkes process with a slow kernel (many hours of
        # memory), where the within-hour excitation matters little
        rng = np.random.default_rng(3)
        n_bins = 1500
        mu = np.full(n_bins, 1.0)
        alpha, beta = .25, .5
        times, _ = simulate_hawkes(mu, alpha, beta, rng=rng)
        counts = np.histogram(times, np.arange(n_bins + 1))[0]
        mle = maxlike.NegativeBinomial(scale=20.)
        mle.model = HawkesBinned(counts) @ [
            Sum(1).add(Take(np.zeros(n_bins, dtype=int)), 0, 0),
            scalar(1), scalar(2)]
        mle.add_param(np.zeros(1), name="eta")
        mle.add_param(np.log(.2), name="log_alpha")
        mle.add_param(np.log(.7), name="log_beta")
        mle.fit(N=np.ones(n_bins), X=counts.astype(float), max_steps=80)
        eta, la, lb = [np.ma.getdata(p) for p in mle.get_params()]
        self.assertAlmostEqual(float(np.exp(eta[0])), 1.0, delta=.2)
        # the binned model only sees counts: the branching ratio is
        # recovered up to the within-hour approximation
        self.assertAlmostEqual(branching_ratio(float(la), float(lb)),
                               alpha / beta, delta=.2)


class TestStudy(unittest.TestCase):

    def test_grid_on_simulated_data(self):
        data = count_models.simulate(n_weeks=4, seed=1)
        counts = data["A"]
        res = {k: count_models.fit_grid_cell(counts, k)
               for k in ("M0", "M1", "M2", "M3")}
        # richer dynamics fit better ...
        for a, b in (("M0", "M1"), ("M1", "M2")):
            self.assertGreater(res[b]["ll_pois"], res[a]["ll_pois"])
        # ... and leave less over-dispersion to the negative binomial
        self.assertGreater(res["M2"]["r"], res["M1"]["r"])
        self.assertGreater(res["M1"]["r"], res["M0"]["r"])
        # the control has no memory: the dynamics do not help
        ctrl = data["B"]
        m1 = count_models.fit_grid_cell(ctrl, "M1")
        m2 = count_models.fit_grid_cell(ctrl, "M2")
        self.assertLess(m2["ll_nb"] - m1["ll_nb"], 4.)


if __name__ == "__main__":
    unittest.main()

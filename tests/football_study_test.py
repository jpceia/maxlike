"""
Offline checks of the football study (docs/studies/football): the loader
helpers, the goal-minute segments, the score grids and the fit of the score
Funcs on simulated data with a known truth. The real data are not needed.
"""
import os
import sys
import unittest
import numpy as np
import pandas as pd

STUDY = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "docs", "studies", "football")
sys.path.insert(0, STUDY)

import data  # noqa: E402
import score_models as sm  # noqa: E402
import market as mk  # noqa: E402


def simulate(n=6000, seed=0, delta=0.4, n_teams=12):
    """one league, static strengths, independent Poisson goals with the
    draws inflated by exp(delta)"""
    rng = np.random.default_rng(seed)
    att = rng.normal(0, .25, n_teams)
    dfn = rng.normal(0, .25, n_teams)
    home = rng.integers(0, n_teams, n)
    away = (home + rng.integers(1, n_teams, n)) % n_teams
    lh = np.exp(.1 + att[home] - dfn[away] + .1)
    la = np.exp(.1 + att[away] - dfn[home] - .1)
    p = sm.grid_draw(lh, la, delta)
    flat = p.reshape(n, -1).cumsum(1)
    k = (rng.random((n, 1)) > flat).sum(1)
    hg, ag = k // sm.GRID, k % sm.GRID
    m = pd.DataFrame({"league": "X1", "season": 2000, "home": home,
                      "away": away, "hg": hg, "ag": ag})
    m["home_key"] = "X1|" + m.home.astype(str)
    m["away_key"] = "X1|" + m.away.astype(str)
    return m


class Test(unittest.TestCase):

    def test_season_codes(self):
        self.assertEqual(data.season_start("0910"), 2009)
        self.assertEqual(data.season_start("9899"), 1998)
        self.assertEqual(data.season_start("2012"), 2012)
        self.assertEqual(data.season_start("1011"), 2010)

    def test_minutes_and_stoppage(self):
        self.assertEqual(data.parse_minutes("21,26,45"), [21, 26, 45])
        self.assertEqual(data.parse_minutes(float("nan")), [])
        self.assertEqual(list(data.stoppage_flag(np.array([10, 45, 46, 90]))),
                         [0, 1, 0, 2])

    def test_dates(self):
        s = pd.Series(["2010-05-09 00:00:00", "15/05/2004", "17/08/96"])
        d = data.parse_dates(s)
        self.assertEqual(list(d.dt.year), [2010, 2004, 1996])
        self.assertEqual(d[1].month, 5)

    def test_team_names(self):
        self.assertEqual(data.normalise_name("F.C. Köln"), "koln")
        mp = data.team_map({"Man United"}, {"Manchester United", "Leeds"})
        self.assertEqual(mp, {"Man United": "Manchester United"})

    def test_segments(self):
        # 2-1 (goals at 10 and 90 for the home team, 10 for the away team,
        # 45 for the away team): the minute of the goals ends a segment
        m = pd.DataFrame({"league": "X", "home_key": "X|a",
                          "away_key": "X|b"}, index=[0])
        g = pd.DataFrame({"match": [0, 0, 0, 0], "side": [1, 0, 0, 1],
                          "minute": [10, 10, 45, 90]})
        seg = sm.segments(m, g)
        self.assertEqual(seg.N.sum(), 88 + 2)  # 88 regular minutes + 2 lumped
        self.assertEqual((seg.gh.sum(), seg.ga.sum()), (2, 2))
        first = seg.iloc[0]
        self.assertEqual((first.time, first.d, first.N, first.gh, first.ga),
                         (0, 0, 10, 1, 1))
        # lumped minute 45: state at its start (1 - 1 = 0), one segment
        lump = seg[seg.time == 3].iloc[0]
        self.assertEqual((lump.N, lump.d, lump.ga), (1, 0, 1))
        # the stoppage bin of the second half sees the 45 goal
        end = seg[seg.time == 7].iloc[0]
        self.assertEqual((end.d, end.gh), (-1, 1))
        rows = sm.rows_intensity(m, g)
        self.assertEqual(len(rows), 2 * len(seg))
        self.assertEqual(rows.X.sum(), 4)

    def test_grids_are_distributions(self):
        lh, la = np.array([1.5, .8]), np.array([1.1, 1.9])
        for p in (sm.grid_poisson(lh, la), sm.grid_dc(lh, la, -.05),
                  sm.grid_draw(lh, la, .2), sm.grid_bp(lh, la, -1.),
                  sm.grid_nb(lh, la, 30.), sm.grid_copula(lh, la, .1)):
            np.testing.assert_allclose(p.sum((1, 2)), 1.)
            self.assertTrue((p >= 0).all())

    def test_draw_grid_odds(self):
        lh, la = np.array([1.4]), np.array([1.2])
        p0, p = sm.grid_poisson(lh, la), sm.grid_draw(lh, la, .3)
        # the odds of a score on the diagonal against one off it grow by
        # exp(delta) (up to the truncation of the grid)
        ratio = (p[0, 1, 1] / p[0, 1, 2]) / (p0[0, 1, 1] / p0[0, 1, 2])
        self.assertAlmostEqual(ratio, np.exp(.3), places=10)

    def test_halves_and_intensity_reduce_to_poisson(self):
        # no half or state effects: first + second half is Poisson
        lh, la = np.array([1.2]), np.array([0.9])
        state = np.zeros(sm.N_STATE)
        p = sm.grid_halves(lh / 2, la / 2, 0., state)
        np.testing.assert_allclose(p, sm.grid_poisson(lh, la), atol=1e-6)
        # in-match model: 88 regular minutes, stoppage bins switched off
        time = np.array([0, 0, 0, -50, 0, 0, 0, -50.])
        p = sm.grid_intensity(lh / 88, la / 88, time, state)
        np.testing.assert_allclose(p, sm.grid_poisson(lh, la), atol=2e-4)

    def test_state_factor_makes_more_draws(self):
        # a trailing team attacks more: draws become more likely
        lh, la = np.array([1.3]), np.array([1.3])
        state = np.zeros(sm.N_STATE)
        trail = state.copy()
        trail[:sm.STATE_CLIP] = .3
        time = np.zeros(8)
        base = sm.grid_intensity(lh / 88, la / 88, time, state)
        more = sm.grid_intensity(lh / 88, la / 88, time, trail)
        self.assertGreater(more[0].trace(), base[0].trace())

    def test_fits_recover_draw_inflation(self):
        m = simulate(delta=.4)
        f = sm.RateFit(m, "draw", ridge=1.)
        self.assertAlmostEqual(f.shape, .4, delta=4 * f.shape_se)
        self.assertLess(f.shape_se, .1)
        # the same data under the Poisson and Dixon-Coles models
        for kind in ("poisson", "dc", "bp"):
            sm.RateFit(m, kind, ridge=1.)

    def test_dynamic_fit_runs(self):
        m = simulate(n=1200)
        m["period"] = np.arange(len(m)) * 6 // len(m)
        f = sm.RateFit(m, "poisson", ridge=1., sigma=.05, forecast_period=6)
        lh, la = f.rates(m.iloc[:5])
        self.assertEqual(lh.shape, (5,))

    def test_copula_families(self):
        lh, la = np.array([1.4, .9]), np.array([1.1, 1.6])
        p0 = sm.grid_poisson(lh, la)
        for fam in sm.COPULA_NAMES:
            cls, lo, hi, _, _, _ = sm._copulas()[fam]
            theta = {"Gumbel": 1.05, "Gumbel-S": 1.05, "Clayton": .1,
                     "Clayton-S": .1}.get(fam, .1)
            p = sm.grid_copula_family(lh, la, fam, theta)
            np.testing.assert_allclose(p.sum((1, 2)), 1.)
            self.assertTrue((p >= 0).all(), fam)
            # a weak dependence stays close to independence
            self.assertLess(np.abs(p - p0).max(), .03, fam)
        # Clayton: lower-tail dependence raises 0-0; its survival version
        # does not
        c = sm.grid_copula_family(lh, la, "Clayton", .5)
        cs = sm.grid_copula_family(lh, la, "Clayton-S", .5)
        self.assertGreater(c[0, 0, 0], p0[0, 0, 0])
        self.assertLess(cs[0, 0, 0], c[0, 0, 0])
        # independence limits
        np.testing.assert_allclose(
            sm.grid_copula_family(lh, la, "Gaussian", 0.), p0, atol=1e-12)
        np.testing.assert_allclose(
            sm.grid_copula_family(lh, la, "AMH", 0.), p0, atol=1e-12)

    def test_copula_fit_and_tau(self):
        rng = np.random.default_rng(1)
        n = 4000
        lh, la = np.full(n, 1.4), np.full(n, 1.1)
        p = sm.grid_copula_family(lh, la, "Clayton", .6)
        k = (rng.random((n, 1)) > p.reshape(n, -1).cumsum(1)).sum(1)
        hg, ag = k // sm.GRID, k % sm.GRID
        theta, se, gain = sm.fit_copula(lh, la, hg, ag, "Clayton", se=True)
        self.assertAlmostEqual(theta, .6, delta=4 * se)
        self.assertGreater(gain, 10)
        self.assertAlmostEqual(sm.kendall_tau("Clayton", 2.), .5)
        self.assertAlmostEqual(sm.kendall_tau("Gaussian", .5),
                               2 / np.pi * np.arcsin(.5))
        self.assertAlmostEqual(sm.kendall_tau("Gumbel", 2.), .5)
        self.assertGreater(sm.kendall_tau("Frank", 5.), 0)

    def test_demargin(self):
        odds = np.array([[1.5, 4.2, 7.0], [2.9, 3.2, 2.6], [1.9, 1.95, 1e9]])
        for f in (mk.shin, mk.power_method, mk.proportional):
            p = f(odds[:2])
            np.testing.assert_allclose(p.sum(1), 1.)
            self.assertTrue((p > 0).all())
        raw = 1 / odds[:2]
        raw = raw / raw.sum(1, keepdims=True)
        # Shin takes more margin from the longshot than proportional scaling
        self.assertLess(mk.shin(odds[:2])[0, 2], raw[0, 2])
        self.assertGreater(mk.shin(odds[:2])[0, 0], raw[0, 0])
        # two-way market without margin: unchanged
        np.testing.assert_allclose(mk.shin(np.array([[2., 2.]])), [[.5, .5]])

    def test_margins_and_handicap(self):
        p = sm.grid_poisson(np.array([1.4]), np.array([1.1]))
        m = mk.margin_pmf(p)
        self.assertAlmostEqual(m.sum(), 1.)
        self.assertAlmostEqual(m[0, sm.GRID - 1], np.trace(p[0]))
        # level handicap = draw no bet; a quarter line is the mean of
        # its two half-lines
        o = sm.outcome_probs(p)[0]
        self.assertAlmostEqual(mk.ah_home(p, [0.])[0], o[0] / (o[0] + o[2]))
        q = mk.ah_home(p, [-.25])[0]
        self.assertTrue(0 < q < 1)

    def test_calibration_recovers_rates(self):
        lh, la = np.array([1.8, .9, 1.2]), np.array([.7, 1.4, 1.2])
        for shape in (sm.grid_poisson, lambda a, b: sm.grid_draw(a, b, .1)):
            g = shape(lh, la)
            target = mk.Target("1x2", sm.outcome_probs(g), sm.outcome_probs)
            ou = mk.Target("ou", np.stack([sm.total_over(g, 2.5),
                                           1 - sm.total_over(g, 2.5)], 1),
                           lambda x: np.stack([sm.total_over(x, 2.5),
                                               1 - sm.total_over(x, 2.5)], 1))
            c = mk.calibrate(shape, [target, ou])
            np.testing.assert_allclose(c["lh"], lh, rtol=1e-3)
            np.testing.assert_allclose(c["la"], la, rtol=1e-3)

    def test_interpolated_shape(self):
        fn = lambda a, b: sm.grid_draw(a, b, .2)         # noqa: E731
        ip = mk.Interpolated(fn, n=40)
        a, b = np.array([1.3, .6]), np.array([.9, 2.1])
        self.assertLess(np.abs(ip(a, b) - fn(a, b)).max(), 5e-4)

    def test_continuation_from_half_time(self):
        lh, la = np.array([1.4, 1.4]), np.array([1.1, 1.1])
        x0, y0 = np.array([0, 2]), np.array([0, 0])
        st = np.zeros(sm.N_STATE)
        p = mk.halves_from(lh / 2, la / 2, .2, st, x0, y0)
        np.testing.assert_allclose(p.sum((1, 2)), 1.)
        self.assertEqual(p[1, :2].sum(), 0.)           # at least 2 home goals
        time = np.zeros(8)
        p = mk.intensity_from(lh / 90, la / 90, time, st, x0, y0)
        np.testing.assert_allclose(p.sum((1, 2)), 1.)
        self.assertEqual(p[1, :2].sum(), 0.)
        # a second-half leader wins more often than from level
        o = sm.outcome_probs(p)
        self.assertGreater(o[1, 0], o[0, 0])

    def test_blend_recovers_weights(self):
        rng = np.random.default_rng(0)
        n = 20000
        pm = rng.dirichlet([4, 3, 3], n)
        pq = rng.dirichlet([4, 3, 3], n)
        true = mk.apply_blend(pm, pq, 1.2, .3)
        k = (rng.random((n, 1)) > true.cumsum(1)).sum(1)
        b = mk.fit_blend(pm, pq, k)
        self.assertAlmostEqual(b["a"], 1.2, delta=4 * b["se_a"])
        self.assertAlmostEqual(b["b"], .3, delta=4 * b["se_b"])

    def test_derived_metrics(self):
        p = sm.grid_poisson(np.array([1.4]), np.array([1.1]))
        d = mk.derived_metrics(p, np.array([1]), np.array([1]))
        self.assertAlmostEqual(d["score"][0], -np.log(p[0, 1, 1]))
        self.assertAlmostEqual(d["draw 1-1"][0], -np.log(p[0, 1, 1]))
        self.assertEqual(set(mk.group_losses(d)), set(mk.DERIVED_GROUPS))

    def test_metrics(self):
        p = sm.grid_poisson(np.array([1.5]), np.array([1.]))
        mt = sm.metrics(p, np.array([2]), np.array([1]))
        self.assertAlmostEqual(mt.score_ll[0], -np.log(p[0, 2, 1]))
        self.assertTrue((mt.rps >= 0).all() and (mt.rps <= 1).all())

    def test_mixture_and_calibration(self):
        m = simulate(n=3000, delta=.5)
        lh, la = np.full(len(m), 1.3), np.full(len(m), 1.1)
        grids = {"a": sm.grid_poisson(lh, la), "b": sm.grid_draw(lh, la, .5)}
        w = sm.fit_mixture(grids, m.hg.values, m.ag.values)
        self.assertAlmostEqual(sum(w.values()), 1.)
        cal = sm.Calibrated(grids, m.hg.values, m.ag.values, weights=w)
        p = cal.predict(grids)
        np.testing.assert_allclose(p.sum((1, 2)), 1.)


if __name__ == "__main__":
    unittest.main()

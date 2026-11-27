"""
Football score models compared out of sample on real match results.

Stage 1 of the football study (no odds, no prices): which model of the two
goal counts of a match forecasts best, and is the draw probability inflated
relative to the Poisson? The models, from the independent Poisson baseline
to an in-match intensity model fitted on goal minutes, are estimated with
MaxLike and scored on seasons they have never seen.

    M0  independent Poisson, attack / defence / home advantage
    M1  Dixon-Coles low-score correction
    M2  draw inflation: odds of every draw multiplied by exp(delta)
    M3  bivariate Poisson (common shock)
    M4  negative binomial goals (overdispersion)
    M5  Gaussian copula on the two Poisson counts
    M6  dynamic strengths (random walk over the periods of the window)
    M7  two halves: second-half rates depend on the half-time goal difference
    M8  in-match intensity: goal rate by time bin and current goal difference

Walk-forward by season: for each test season t, the models are fitted on
the previous WINDOW seasons plus the part of season t already played (the
season of every league is split into BLOCKS blocks by date, and a block is
forecast with a fit on everything before it). Teams that never appeared in
the fitting window (promoted teams) get the average strengths.

    python docs/studies/football/score_models.py
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.special import gammaln, ndtri
HERE = os.path.dirname(os.path.abspath(__file__))
# run from a checkout without installing the package
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))
import maxlike  # noqa: E402
from maxlike.func import (Take, Sum, Quadratic, RandomWalk,
                          DiagonalInflatedPoisson, DixonColes,
                          BivariatePoisson, Scalar)

sys.path.insert(0, HERE)
import data as football_data  # noqa: E402

GRID = 11            # scores 0 .. 10 goals per team; more is capped
WINDOW = 3           # seasons of history used to fit a test season
BLOCKS = 4           # forecast blocks per season (refit by date)
RIDGE = 0.5          # scale of the L2 penalty on attack and defence


# ------------------------------------------------------------------ data

def prepare(tables=None):
    """
    Soccerbot matches with a consistent list of goal minutes, sorted by
    league, season and date, with the block of the season of each match and
    the team keys 'league|team'. Returns (matches, goals) with goals the
    long table of the goals of these matches.
    """
    if tables is None:
        matches, goals = football_data.load_soccerbot()
    else:
        matches, goals = tables
    m = matches[matches.minutes_ok].copy()
    m = m.sort_values(["league", "season", "date"], kind="stable")
    rank = m.groupby(["league", "season"]).cumcount()
    size = m.groupby(["league", "season"])["date"].transform("size")
    m["block"] = np.minimum(BLOCKS * rank // size, BLOCKS - 1).astype(int)
    m["home_key"] = m.league + "|" + m.home
    m["away_key"] = m.league + "|" + m.away
    m["hg"] = m.hg.astype(int)
    m["ag"] = m.ag.astype(int)
    g = goals[goals.match.isin(m.index)]
    return m, g


def splits(matches, first_test=None, window=WINDOW):
    """
    Walk-forward splits: (test season t, block b, train index, test index).
    Test matches belong to leagues that have at least one training season;
    training = the league's seasons t - window .. t - 1 plus its blocks < b
    of season t.
    """
    out = []
    has_prev = {}
    for (lg, se) in matches.groupby(["league", "season"]).size().index:
        has_prev.setdefault(lg, []).append(se)
    seasons = sorted(matches.season.unique())
    for t in seasons:
        if first_test is not None and t < first_test:
            continue
        past = matches[(matches.season >= t - window) & (matches.season < t)]
        cur = matches[matches.season == t]
        ok = cur.league.isin(past.league.unique())
        if not ok.any():
            continue
        cur = cur[ok]
        for b in range(BLOCKS):
            test = cur[cur.block == b]
            if test.empty:
                continue
            train = pd.concat([past[past.league.isin(test.league.unique())],
                               cur[cur.block < b]])
            out.append((t, b, train.index.values, test.index.values))
    return out


# -------------------------------------------------------------- rates fit

class RateFit:
    """
    Attack / defence / league intercept / league home advantage fitted to
    the goals of a set of matches:

        log rate_home = mu[L] + attack[home] - defence[away] + home[L] / 2
        log rate_away = mu[L] + attack[away] - defence[home] - home[L] / 2

    with an L2 penalty on attack and defence (scale `ridge`). `kind` is the
    distribution of the two counts given the rates:

        'poisson'  independent Poisson (maxlike.Poisson, one row per team
                   and match)
        'nb'       independent negative binomial with shape `r`
        'dc'       Dixon-Coles, shape parameter rho
        'draw'     draw inflation, shape parameter delta
        'bp'       bivariate Poisson, shape parameter log of the common
                   shock mean (the independent parts have the rest of the
                   rates)

    Attributes after the fit: params (dict), shape and shape_se (None for
    'poisson' / 'nb'), mle, and the index maps.
    """

    def __init__(self, train, kind="poisson", ridge=RIDGE, r=None,
                 sigma=None, forecast_period=None, keys=("home_key",
                                                         "away_key")):
        self.kind, self.ridge, self.r = kind, ridge, r
        self.sigma = sigma
        self.forecast_period = forecast_period
        self.keys = keys
        teams = sorted(set(train[keys[0]]) | set(train[keys[1]]))
        leagues = sorted(train.league.unique())
        self.team_ix = {t: k for k, t in enumerate(teams)}
        self.league_ix = {l: k for k, l in enumerate(leagues)}
        h = train[keys[0]].map(self.team_ix).values
        a = train[keys[1]].map(self.team_ix).values
        lg = train.league.map(self.league_ix).values
        hg, ag = train.hg.values, train.ag.values
        n = len(train)

        def predictor(att, dfn, sign, k=None):
            if sigma is not None:      # strengths per team and period
                att, dfn = (att, train.period.values), (dfn, train.period.values)
            f = Sum(1)
            f.add(Take(att), 0, 0)
            f.add(-Take(dfn), 1, 0)
            f.add(Take(lg), 2, 0)
            f.add(Take(lg, weight=np.full(n, .5 * sign)), 3, 0)
            return f

        if kind in ("poisson", "nb"):
            both = Sum(1)
            if sigma is None:
                att_ix, def_ix = np.r_[h, a], np.r_[a, h]
            else:       # strengths per team and period (random walk)
                per = train.period.values
                att_ix = (np.r_[h, a], np.r_[per, per])
                def_ix = (np.r_[a, h], np.r_[per, per])
            both.add(Take(att_ix), 0, 0)
            both.add(-Take(def_ix), 1, 0)
            both.add(Take(np.r_[lg, lg]), 2, 0)
            both.add(Take(np.r_[lg, lg], weight=np.r_[np.full(n, .5),
                                                       np.full(n, -.5)]), 3, 0)
            if kind == "poisson":
                mle = maxlike.Poisson()
            else:
                mle = maxlike.NegativeBinomial(scale=r)
            mle.model = both
            data = dict(N=np.ones(2 * n), X=np.r_[hg, ag].astype(float))
        else:
            third = Sum(1)
            third.add(Scalar(), 4, [])
            score = {"dc": DixonColes, "draw": DiagonalInflatedPoisson,
                     "bp": BivariatePoisson}[kind](hg, ag)
            mle = maxlike.LogLikelihood()
            mle.model = score @ [predictor(h, a, 1), predictor(a, h, -1),
                                 third]
            data = dict(N=np.ones(n))
        shape0 = (len(teams),) if sigma is None else             (len(teams), forecast_period + 1)
        # with P periods the same prior on the level needs a P-times larger
        # variance than a static fit (the penalty is summed over periods)
        n_per = 1 if sigma is None else shape0[1]
        mle.add_regularization([0, 1], Quadratic(0, ridge * np.sqrt(n_per)))
        if sigma is not None:
            mle.add_regularization([0, 1], RandomWalk(sigma))
        mle.add_param(np.zeros(shape0), name="attack")
        mle.add_param(np.zeros(shape0), name="defence")
        mle.add_param(np.full(len(leagues), .2), name="mu")
        mle.add_param(np.full(len(leagues), .2), name="home")
        if kind not in ("poisson", "nb"):
            start = {"dc": 0., "draw": 0., "bp": -2.}[kind]
            mle.add_param(start, name="shape")
        mle.fit(**data)
        self.mle = mle
        p = [np.ma.getdata(q) for q in mle.get_params()]
        self.attack, self.defence, self.mu, self.home = p[:4]
        self.shape = float(p[4]) if len(p) > 4 else None
        self.shape_se = float(mle.std_error()[4]) if len(p) > 4 else None

    def rates(self, test):
        """expected goals of the home and the away team of `test`"""
        att = np.zeros(len(self.team_ix) + 1)
        dfn = np.zeros(len(self.team_ix) + 1)
        if self.sigma is None:
            att[:-1], dfn[:-1] = self.attack, self.defence
        else:       # the forecast period is the last one
            att[:-1], dfn[:-1] = self.attack[:, -1], self.defence[:, -1]
        # unseen teams point to the extra entry: average strengths
        h = test[self.keys[0]].map(self.team_ix).fillna(
            len(self.team_ix)).astype(int)
        a = test[self.keys[1]].map(self.team_ix).fillna(
            len(self.team_ix)).astype(int)
        lg = test.league.map(self.league_ix).values.astype(int)
        base = self.mu[lg]
        lh = np.exp(base + att[h] - dfn[a] + self.home[lg] / 2)
        la = np.exp(base + att[a] - dfn[h] - self.home[lg] / 2)
        return lh, la


# ----------------------------------------------------------- score grids

def pois_pmf(lam, size=GRID):
    k = np.arange(size)
    lam = np.asarray(lam, dtype=float)[:, None]
    return np.exp(k * np.log(lam) - lam - gammaln(k + 1))


def nb_pmf(mean, r, size=GRID):
    k = np.arange(size)
    m = np.asarray(mean, dtype=float)[:, None]
    return np.exp(gammaln(k + r) - gammaln(r) - gammaln(k + 1) +
                  r * np.log(r / (r + m)) + k * np.log(m / (r + m)))


def normalise(p):
    return p / p.sum(axis=(1, 2), keepdims=True)


def grid_poisson(lh, la):
    return normalise(pois_pmf(lh)[:, :, None] * pois_pmf(la)[:, None, :])


def grid_nb(lh, la, r):
    return normalise(nb_pmf(lh, r)[:, :, None] * nb_pmf(la, r)[:, None, :])


def grid_dc(lh, la, rho):
    p = pois_pmf(lh)[:, :, None] * pois_pmf(la)[:, None, :]
    p[:, 0, 0] *= 1 - lh * la * rho
    p[:, 0, 1] *= 1 + lh * rho
    p[:, 1, 0] *= 1 + la * rho
    p[:, 1, 1] *= 1 - rho
    return normalise(p)


def grid_draw(lh, la, delta):
    p = pois_pmf(lh)[:, :, None] * pois_pmf(la)[:, None, :]
    p[:, np.arange(GRID), np.arange(GRID)] *= np.exp(delta)
    return normalise(p)


def grid_bp(lh, la, c):
    """bivariate Poisson with independent means (lh, la) and shock exp(c)"""
    l3 = np.exp(c)
    p1, p2 = pois_pmf(lh), pois_pmf(la)
    p3 = pois_pmf(np.full(len(lh), l3))
    p = np.zeros((len(lh), GRID, GRID))
    for x in range(GRID):
        for y in range(GRID):
            for k in range(min(x, y) + 1):
                p[:, x, y] += p1[:, x - k] * p2[:, y - k] * p3[:, k]
    return normalise(p)


def grid_copula(lh, la, rho):
    """Gaussian copula (maxlike.func.copula) with Poisson marginals"""
    from maxlike.func.copula import Gaussian
    f = Gaussian(rho)([pois_pmf(lh), pois_pmf(la)])
    return normalise(np.asarray(f.values))


# --------------------------------------------------------------- metrics

def outcome_probs(p):
    """P(home win), P(draw), P(away win) of score grids (n, G, G)"""
    i, j = np.indices(p.shape[1:])
    return np.stack([p[:, i > j].sum(1), p[:, i == j].sum(1),
                     p[:, i < j].sum(1)], axis=1)


def total_over(p, line):
    i, j = np.indices(p.shape[1:])
    return p[:, (i + j) > line].sum(1)


def btts(p):
    return p[:, 1:, 1:].sum((1, 2))


def metrics(p, hg, ag):
    """
    Per-match scores of the grids p, a dict of arrays (lower is better):
    score log loss, 1X2 log loss, RPS, and the log loss of over/under
    1.5 / 2.5 / 3.5 and of both teams to score.
    """
    hg, ag = np.minimum(hg, GRID - 1), np.minimum(ag, GRID - 1)
    n = len(p)
    eps = 1e-12
    out = {"score_ll": -np.log(np.maximum(p[np.arange(n), hg, ag], eps))}
    o = outcome_probs(p)
    res = np.where(hg > ag, 0, np.where(hg == ag, 1, 2))
    out["1x2_ll"] = -np.log(np.maximum(o[np.arange(n), res], eps))
    cum = np.cumsum(o, axis=1)[:, :2]
    obs = np.cumsum(np.eye(3)[res], axis=1)[:, :2]
    out["rps"] = ((cum - obs) ** 2).sum(1) / 2
    tot = hg + ag
    for line in (1.5, 2.5, 3.5):
        q = np.clip(total_over(p, line), eps, 1 - eps)
        y = tot > line
        out["ou%.1f_ll" % line] = -np.where(y, np.log(q), np.log(1 - q))
    q = np.clip(btts(p), eps, 1 - eps)
    y = (hg > 0) & (ag > 0)
    out["btts_ll"] = -np.where(y, np.log(q), np.log(1 - q))
    return pd.DataFrame(out)


# ------------------------------------------------- intensity models (M7, M8)

STATE_CLIP = 3        # goal difference of a team, clipped to -3 .. +3
N_STATE = 2 * STATE_CLIP + 1
# time bins of M8: regular minutes (1-15, 16-30, 31-44, 46-60, 61-75,
# 76-89) and the two lumped minutes 45 (first-half stoppage) and 90+
# (second-half stoppage), which are bins of their own with exposure 1
BINS = [("1-15", 1, 15), ("16-30", 16, 30), ("31-44", 31, 44),
        ("45 (+stoppage)", 45, 45), ("46-60", 46, 60), ("61-75", 61, 75),
        ("76-89", 76, 89), ("90+ (stoppage)", 90, 90)]
LUMPED = (3, 7)


def state_index(d):
    """index of a goal difference (own perspective) in the state vector"""
    return np.clip(d, -STATE_CLIP, STATE_CLIP) + STATE_CLIP


def goal_bin(minute):
    if minute == 45:
        return 3
    if minute >= 90:
        return 7
    for b, (_, lo, hi) in enumerate(BINS):
        if b not in LUMPED and lo <= minute <= hi:
            return b
    raise ValueError(minute)


def _team_rows(seg, key_cols):
    """two rows (home team, away team) per segment / half"""
    home = pd.DataFrame({
        "att": seg[key_cols[0]].values, "dfn": seg[key_cols[1]].values,
        "league": seg.league.values, "venue": 1., "N": seg.N.values,
        "X": seg.gh.values, "state": state_index(seg.d.values),
        "time": seg.time.values, "match": seg.match.values})
    away = pd.DataFrame({
        "att": seg[key_cols[1]].values, "dfn": seg[key_cols[0]].values,
        "league": seg.league.values, "venue": -1., "N": seg.N.values,
        "X": seg.ga.values, "state": state_index(-seg.d.values),
        "time": seg.time.values, "match": seg.match.values})
    return pd.concat([home, away], ignore_index=True)


def segments(matches, goals):
    """
    Exposure segments of M8, one row per match and stretch of play with a
    constant goal difference inside a time bin:

        match, time (bin), d (home goals - away goals at the start),
        N (exposure: minutes; 1 for the two lumped minutes), gh, ga (goals
        of the home / away team in the segment)

    A segment ends at the minute of a goal (the goal belongs to the
    segment, the state changes after that minute, so simultaneous goals do
    not see each other). The lumped minutes 45 and 90+ are one segment each
    with the state at their start: their goals are never ordered.
    """
    by_match = {k: v for k, v in goals.groupby("match")}
    out = []
    for mid in matches.index:
        ev = by_match.get(mid)
        gh, ga = {}, {}
        if ev is not None:
            for r in ev.itertuples(index=False):
                b = goal_bin(r.minute)
                key = ("L", b) if b in LUMPED else r.minute
                side = gh if r.side == 1 else ga
                side[key] = side.get(key, 0) + 1
        d = 0
        for b, (_, lo, hi) in enumerate(BINS):
            if b in LUMPED:
                x, y = gh.get(("L", b), 0), ga.get(("L", b), 0)
                out.append((mid, b, d, 1, x, y))
                d += x - y
                continue
            start = lo
            for minute in sorted({k for k in list(gh) + list(ga)
                                  if not isinstance(k, tuple) and
                                  lo <= k <= hi}):
                x, y = gh.get(minute, 0), ga.get(minute, 0)
                out.append((mid, b, d, minute - start + 1, x, y))
                d += x - y
                start = minute + 1
            if start <= hi:
                out.append((mid, b, d, hi - start + 1, 0, 0))
    return pd.DataFrame(out, columns=["match", "time", "d", "N", "gh", "ga"])


def rows_intensity(matches, goals, key_cols=("home_key", "away_key")):
    """team rows of the M8 Poisson regression (exposure N, goals X)"""
    seg = segments(matches, goals)
    seg = seg.join(matches[["league"] + list(key_cols)], on="match")
    return _team_rows(seg, key_cols)


def rows_halves(matches, key_cols=("home_key", "away_key")):
    """team rows of M7: one per team, match and half; the state of the
    second half is the half-time goal difference"""
    m = matches.dropna(subset=["hg_ht", "ag_ht"])
    a = pd.DataFrame({
        "match": m.index.values, "league": m.league.values,
        key_cols[0]: m[key_cols[0]].values,
        key_cols[1]: m[key_cols[1]].values,
        "N": 1., "d": 0, "time": 0, "gh": m.hg_ht.values,
        "ga": m.ag_ht.values})
    b = a.copy()
    b["d"] = (m.hg_ht - m.ag_ht).values
    b["time"] = 1
    b["gh"] = (m.hg - m.hg_ht).values
    b["ga"] = (m.ag - m.ag_ht).values
    return _team_rows(pd.concat([a, b], ignore_index=True), key_cols)


class IntensityFit:
    """
    Poisson regression of goal counts with exposure (maxlike.Poisson):

        log E[goals] = log N + mu[L] + attack[team] - defence[opponent]
                       + venue home[L] / 2 + time[bin] + state[d]

    one row per team and segment (see segments, rows_halves). `time` is
    the effect of the time bin (M8) or of the half (M7), `state` the effect
    of the team's own goal difference (-3 .. +3); the first time bin and
    the level 0 of the state are the reference (fixed at zero). Attack and
    defence have an L2 penalty (`ridge`).
    """

    def __init__(self, rows, ridge=RIDGE, n_time=len(BINS), state=True):
        teams = sorted(set(rows.att) | set(rows.dfn))
        leagues = sorted(rows.league.unique())
        self.team_ix = {t: k for k, t in enumerate(teams)}
        self.league_ix = {l: k for k, l in enumerate(leagues)}
        self.n_time, self.use_state = n_time, state
        att = rows.att.map(self.team_ix).values
        dfn = rows.dfn.map(self.team_ix).values
        lg = rows.league.map(self.league_ix).values
        model = Sum(1)
        model.add(Take(att), 0, 0)
        model.add(-Take(dfn), 1, 0)
        model.add(Take(lg), 2, 0)
        model.add(Take(lg, weight=.5 * rows.venue.values), 3, 0)
        model.add(Take(rows.time.values.astype(int)), 4, 0)
        if state:
            model.add(Take(rows.state.values.astype(int)), 5, 0)
        mle = maxlike.Poisson()
        mle.model = model
        mle.add_regularization([0, 1], Quadratic(0, ridge))
        mle.add_param(np.zeros(len(teams)), name="attack")
        mle.add_param(np.zeros(len(teams)), name="defence")
        mle.add_param(np.full(len(leagues), -2.), name="mu")
        mle.add_param(np.full(len(leagues), .2), name="home")
        mle.add_param(np.zeros(n_time), fixed=np.arange(n_time) == 0,
                      name="time")
        if state:
            mle.add_param(np.zeros(N_STATE),
                          fixed=np.arange(N_STATE) == STATE_CLIP, name="state")
        mle.fit(N=rows.N.values.astype(float), X=rows.X.values.astype(float))
        self.mle = mle
        p = [np.ma.getdata(q) for q in mle.get_params()]
        self.attack, self.defence, self.mu, self.home, self.time = p[:5]
        self.state = p[5] if state else np.zeros(N_STATE)
        se = mle.std_error()
        self.time_se = np.ma.getdata(se[4])
        self.state_se = np.ma.getdata(se[5]) if state else np.zeros(N_STATE)

    def rates(self, test, keys=("home_key", "away_key")):
        """rate of the home and the away team per unit of exposure of the
        first time bin and the reference state"""
        n = len(self.team_ix)
        att, dfn = np.zeros(n + 1), np.zeros(n + 1)
        att[:-1], dfn[:-1] = self.attack, self.defence
        h = test[keys[0]].map(self.team_ix).fillna(n).astype(int)
        a = test[keys[1]].map(self.team_ix).fillna(n).astype(int)
        lg = test.league.map(self.league_ix).values.astype(int)
        base = self.mu[lg]
        return (np.exp(base + att[h] - dfn[a] + self.home[lg] / 2),
                np.exp(base + att[a] - dfn[h] - self.home[lg] / 2))


def grid_halves(lh, la, half2, state, k_ht=7):
    """
    Final-score grid of M7. First-half goals are independent Poisson with
    the rates lh, la; second-half rates are multiplied by
    exp(half2 + state[half-time difference of the team]).
    """
    n = len(lh)
    p = np.zeros((n, GRID, GRID))
    p1h, p1a = pois_pmf(lh, k_ht), pois_pmf(la, k_ht)
    for x1 in range(k_ht):
        for y1 in range(k_ht):
            d = x1 - y1
            h2 = pois_pmf(lh * np.exp(half2 + state[state_index(d)]))
            a2 = pois_pmf(la * np.exp(half2 + state[state_index(-d)]))
            w = (p1h[:, x1] * p1a[:, y1])[:, None, None]
            j2 = h2[:, :, None] * a2[:, None, :]
            p[:, x1:, y1:] += w * j2[:, :GRID - x1, :GRID - y1]
    return normalise(p)


def grid_intensity(lh, la, time, state, max_goals_step=2):
    """
    Final-score grid of M8 by forward recursion over the 90 steps of the
    match (44 + 44 regular minutes and the two lumped minutes 45 and 90+).
    In a step the goals of each team are Poisson (at most `max_goals_step`)
    with rate rate_base * exposure * exp(time[bin] + state[own goal
    difference]), and the goal difference changes after the step.
    """
    n = len(lh)
    p = np.zeros((n, GRID, GRID))
    p[:, 0, 0] = 1.
    x, y = np.indices((GRID, GRID))
    s_home = state[state_index(x - y)][None]
    s_away = state[state_index(y - x)][None]
    steps = []
    for b, (_, lo, hi) in enumerate(BINS):
        steps += [(b, 1)] * (1 if b in LUMPED else hi - lo + 1)
    cache = {}
    for b, expo in steps:
        if b not in cache:
            cache[b] = (np.exp(time[b] + s_home), np.exp(time[b] + s_away))
        fh, fa = cache[b]
        rh, ra = lh[:, None, None] * fh * expo, la[:, None, None] * fa * expo
        ph = [np.exp(-rh)]
        pa = [np.exp(-ra)]
        ph.append(rh * ph[0])
        pa.append(ra * pa[0])
        ph.append(np.maximum(1 - ph[0] - ph[1], 0))
        pa.append(np.maximum(1 - pa[0] - pa[1], 0))
        new = np.zeros_like(p)
        for kx in range(max_goals_step + 1):
            for ky in range(max_goals_step + 1):
                w = p * ph[kx] * pa[ky]
                new[:, kx:, ky:] += w[:, :GRID - kx, :GRID - ky]
        p = new
    return normalise(p)


# ---------------------------------------------------------- walk-forward

MODELS = {
    "M0": "Poisson",
    "M1": "Dixon-Coles",
    "M2": "draw inflation",
    "M3": "bivariate Poisson",
    "M4": "negative binomial",
    "M5": "Gaussian copula",
    "M6": "dynamic strengths",
    "M7": "two halves",
    "M8": "in-match intensity",
    "M9": "dynamic strengths + in-match intensity",
    "M10": "dynamic strengths + draw inflation",
}
VALID_LAST = 2007     # test seasons up to here: validation (tuning, stacking)


def copula_rho(lh, la, hg, ag, grid=np.linspace(-.15, .15, 7), n_max=3000):
    """
    Gaussian copula correlation by maximum likelihood on (a subsample of)
    the fitting matches, with the Poisson marginals of the fitted rates:
    profile over `grid`, then the vertex of the parabola through the best
    three points.
    """
    rng = np.random.default_rng(0)
    ix = np.arange(len(lh))
    if len(ix) > n_max:
        ix = np.sort(rng.choice(ix, n_max, replace=False))
    hg, ag = np.minimum(hg[ix], GRID - 1), np.minimum(ag[ix], GRID - 1)
    ll = []
    for rho in grid:
        p = grid_copula(lh[ix], la[ix], rho)
        ll.append(np.log(np.maximum(p[np.arange(len(ix)), hg, ag], 1e-12)).sum())
    ll = np.array(ll)
    k = int(np.clip(np.argmax(ll), 1, len(grid) - 2))
    y0, y1, y2 = ll[k - 1:k + 2]
    denom = y0 - 2 * y1 + y2
    step = grid[1] - grid[0]
    shift = .5 * (y0 - y2) / denom * step if denom < 0 else 0.
    return float(np.clip(grid[k] + shift, grid[0], grid[-1])), ll


def run_split(m, rows7, rows8, train_ix, test_ix, t, b, hyper,
              models=tuple(MODELS)):
    """Fit the models on the split and return {model: grids}, params"""
    train, test = m.loc[train_ix].copy(), m.loc[test_ix]
    ridge = hyper["ridge"]
    grids, par = {}, {}
    f0 = RateFit(train, "poisson", ridge=ridge)
    lh, la = f0.rates(test)
    if "M0" in models:
        grids["M0"] = grid_poisson(lh, la)
    if "M1" in models:
        f = RateFit(train, "dc", ridge=ridge)
        grids["M1"] = grid_dc(*f.rates(test), f.shape)
        par["M1"] = (f.shape, f.shape_se)
    if "M2" in models:
        f = RateFit(train, "draw", ridge=ridge)
        grids["M2"] = grid_draw(*f.rates(test), f.shape)
        par["M2"] = (f.shape, f.shape_se)
    if "M3" in models:
        f = RateFit(train, "bp", ridge=ridge)
        grids["M3"] = grid_bp(*f.rates(test), f.shape)
        par["M3"] = (f.shape, f.shape_se)
    if "M4" in models:
        f = RateFit(train, "nb", ridge=ridge, r=hyper["r"])
        grids["M4"] = grid_nb(*f.rates(test), hyper["r"])
    if "M5" in models:
        lh_tr, la_tr = f0.rates(train)
        rho, _ = copula_rho(lh_tr, la_tr, train.hg.values, train.ag.values)
        grids["M5"] = grid_copula(lh, la, rho)
        par["M5"] = (rho, np.nan)
    if any(k in models for k in ("M6", "M9", "M10")):
        t0 = t - WINDOW
        train["period"] = (train.season - t0) * BLOCKS + train.block
        fp = (t - t0) * BLOCKS + b
        f6 = RateFit(train, "poisson", ridge=ridge, sigma=hyper["sigma"],
                     forecast_period=fp)
        lh6, la6 = f6.rates(test)
        if "M6" in models:
            grids["M6"] = grid_poisson(lh6, la6)
    if "M10" in models:
        f = RateFit(train, "draw", ridge=ridge, sigma=hyper["sigma"],
                    forecast_period=fp)
        grids["M10"] = grid_draw(*f.rates(test), f.shape)
        par["M10"] = (f.shape, f.shape_se)
    if "M7" in models:
        f = IntensityFit(rows7[rows7.match.isin(train.index)], ridge=ridge,
                         n_time=2)
        grids["M7"] = grid_halves(*f.rates(test), f.time[1], f.state)
        par["M7"] = (f.time[1], f.state)
    if "M8" in models or "M9" in models:
        f = IntensityFit(rows8[rows8.match.isin(train.index)], ridge=ridge)
        r8 = f.rates(test)
        if "M8" in models:
            grids["M8"] = grid_intensity(*r8, f.time, f.state)
            par["M8"] = (f.time, f.state)
        if "M9" in models:
            # the in-match factors on the rates of the dynamic strengths:
            # the base rates of M8 times the ratio dynamic / static
            grids["M9"] = grid_intensity(r8[0] * lh6 / lh, r8[1] * la6 / la,
                                         f.time, f.state)
    return grids, par


def run_walk_forward(m, rows7, rows8, hyper, seasons=None, models=tuple(MODELS),
                     verbose=True):
    """
    All splits of `m` (restricted to the test `seasons`): returns
    dict(index, season, grids {model: float32 (n, G, G)}, params).
    """
    sp = [s for s in splits(m) if seasons is None or s[0] in seasons]
    parts = {k: [] for k in models}
    index, params = [], []
    t0 = time.time()
    for k, (t, b, tr, te) in enumerate(sp):
        grids, par = run_split(m, rows7, rows8, tr, te, t, b, hyper, models)
        for name, gr in grids.items():
            parts[name].append(gr.astype(np.float32))
        index.append(te)
        params.append(dict(season=t, block=b, n_train=len(tr), n_test=len(te),
                           **{k_: v for k_, v in par.items()}))
        if verbose:
            print("split %d/%d season %d block %d: %d test matches, %.0fs" % (
                k + 1, len(sp), t, b, len(te), time.time() - t0), flush=True)
    index = np.concatenate(index)
    return dict(index=index, season=m.loc[index, "season"].values,
                grids={k: np.concatenate(v) for k, v in parts.items()},
                params=params)


def tune(m, seasons=(2004, 2005, 2006, 2007), verbose=True):
    """
    Hyperparameters by the score log loss of the validation splits (test
    seasons `seasons`): ridge of the strengths (M0), then the overdispersion
    r of M4 and the random-walk step sigma of M6 with that ridge.
    Returns (hyper dict, table of the mean log losses).
    """
    sp = [s for s in splits(m) if s[0] in seasons]
    rows = []

    def score(fit_grid):
        ll, n = 0., 0
        for t, b, tr, te in sp:
            train, test = m.loc[tr].copy(), m.loc[te]
            g = fit_grid(train, test, t, b)
            ll += metrics(g, test.hg.values, test.ag.values).score_ll.sum()
            n += len(te)
        return ll / n

    for ridge in (.15, .2, .3, .45, .7):
        v = score(lambda tr, te, t, b: grid_poisson(
            *RateFit(tr, "poisson", ridge=ridge).rates(te)))
        rows.append(("ridge (M0)", ridge, v))
        if verbose:
            print("ridge", ridge, round(v, 5), flush=True)
    ridge = min((r for r in rows if r[0] == "ridge (M0)"),
                key=lambda r: r[2])[1]
    for r in (10., 20., 40., 80.):
        v = score(lambda tr, te, t, b: grid_nb(
            *RateFit(tr, "nb", ridge=ridge, r=r).rates(te), r))
        rows.append(("r (M4)", r, v))
        if verbose:
            print("r", r, round(v, 5), flush=True)

    def dyn(sigma):
        def f(tr, te, t, b):
            t0 = t - WINDOW
            tr["period"] = (tr.season - t0) * BLOCKS + tr.block
            return grid_poisson(*RateFit(
                tr, "poisson", ridge=ridge, sigma=sigma,
                forecast_period=(t - t0) * BLOCKS + b).rates(te))
        return f
    for sigma in (.02, .04, .07, .12):
        v = score(dyn(sigma))
        rows.append(("sigma (M6)", sigma, v))
        if verbose:
            print("sigma", sigma, round(v, 5), flush=True)
    table = pd.DataFrame(rows, columns=["hyperparameter", "value",
                                        "score log loss"])
    best = {k: table[table.hyperparameter == name].sort_values(
        "score log loss").iloc[0].value
        for k, name in (("ridge", "ridge (M0)"), ("r", "r (M4)"),
                        ("sigma", "sigma (M6)"))}
    return best, table


# ------------------------------------------------------------- evaluation

def evaluate(res, m):
    """per-match metrics of every model: DataFrame indexed by (model, match)"""
    idx = res["index"]
    hg, ag = m.loc[idx, "hg"].values, m.loc[idx, "ag"].values
    out = {}
    for k, g in res["grids"].items():
        out[k] = metrics(g.astype(float), hg, ag).set_index(idx)
    return pd.concat(out, names=["model", "match"])


def mean_table(per, mask=None):
    """mean metrics per model on the matches of `mask` (bool, by match)"""
    t = per.copy()
    if mask is not None:
        t = t[np.tile(mask, len(t.index.levels[0]))]
    return t.groupby(level="model").mean()


def paired_bootstrap(per, mask, base="M0", cols=("score_ll", "rps", "ou2.5_ll",
                                                   "btts_ll"),
                     n_boot=1000, seed=0):
    """
    Mean difference to `base` (model minus base, negative = better) with a
    95% interval from resampling matches (the same matches for both).
    Returns a DataFrame indexed by (model, metric).
    """
    rng = np.random.default_rng(seed)
    models = list(per.index.get_level_values(0).unique())
    b = per.loc[base][list(cols)].values[mask]
    n = len(b)
    draws = rng.integers(0, n, (n_boot, n))
    rows = {}
    for k in models:
        if k == base:
            continue
        d = per.loc[k][list(cols)].values[mask] - b
        boot = np.stack([d[ix].mean(0) for ix in draws])
        for j, c in enumerate(cols):
            lo, hi = np.percentile(boot[:, j], [2.5, 97.5])
            rows[(k, c)] = (d[:, j].mean(), lo, hi)
    out = pd.DataFrame(rows, index=["diff", "lo", "hi"]).T
    out.index.names = ["model", "metric"]
    return out


def reliability(p, y, bins=10):
    """predicted vs observed frequency in `bins` quantile bins of p"""
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    k = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    df = pd.DataFrame({"p": p, "y": y, "bin": k}).groupby("bin").agg(
        p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    df["se"] = np.sqrt(df.p * (1 - df.p) / df.n)
    return df


def event_probs(grids, mask):
    """probability of the event of `mask` (a (G, G) bool) per match"""
    return grids[:, mask].sum(1)


def draw_mask():
    return np.eye(GRID, dtype=bool)


def over_mask(line):
    i, j = np.indices((GRID, GRID))
    return (i + j) > line


# ---------------------------------------------------------- mixture, layer

def fit_mixture(grids, hg, ag, iters=1000):
    """
    Weights w >= 0, sum w = 1 of the mixture sum_k w_k P_k that maximise the
    log-likelihood of the observed scores, by EM. grids: dict model ->
    (n, G, G).
    """
    names = list(grids)
    hg, ag = np.minimum(hg, GRID - 1), np.minimum(ag, GRID - 1)
    n = len(hg)
    p = np.stack([grids[k][np.arange(n), hg, ag].astype(float)
                  for k in names], 1)
    w = np.full(len(names), 1 / len(names))
    for _ in range(iters):
        r = p * w
        r /= r.sum(1, keepdims=True)
        new = r.mean(0)
        if np.abs(new - w).max() < 1e-10:
            w = new
            break
        w = new
    return dict(zip(names, w))


def mix(grids, weights):
    return sum(w * grids[k].astype(float) for k, w in weights.items())


def _logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def fit_event_calibration(p, y):
    """logistic recalibration expit(a + b logit p) of an event probability,
    by maximum likelihood; returns (a, b)"""
    from scipy.optimize import minimize
    z = _logit(p)

    def nll(ab):
        q = 1 / (1 + np.exp(-(ab[0] + ab[1] * z)))
        q = np.clip(q, 1e-12, 1 - 1e-12)
        return -(y * np.log(q) + (1 - y) * np.log(1 - q)).sum()
    return tuple(minimize(nll, [0., 1.]).x)


def apply_event_calibration(grids, mask, ab):
    """
    Rescale the cells of `mask` and the others so that the event gets the
    calibrated probability and the shape inside each part is kept.
    """
    p = event_probs(grids, mask)
    q = 1 / (1 + np.exp(-(ab[0] + ab[1] * _logit(p))))
    out = grids.copy()
    out[:, mask] *= (q / p)[:, None]
    out[:, ~mask] *= ((1 - q) / (1 - p))[:, None]
    return out


class Calibrated:
    """Mixture of the models followed by the recalibration of the draw and
    the over 2.5 probabilities, fitted on the validation matches only."""

    def __init__(self, grids, hg, ag, weights=None):
        self.weights = weights or fit_mixture(grids, hg, ag)
        g = mix(grids, self.weights)
        self.draw = fit_event_calibration(
            event_probs(g, draw_mask()), (hg == ag).astype(float))
        g = apply_event_calibration(g, draw_mask(), self.draw)
        self.over = fit_event_calibration(
            event_probs(g, over_mask(2.5)), (hg + ag > 2.5).astype(float))

    def predict(self, grids, calibrate=True):
        g = mix(grids, self.weights)
        if calibrate:
            g = apply_event_calibration(g, draw_mask(), self.draw)
            g = apply_event_calibration(g, over_mask(2.5), self.over)
        return g


# -------------------------------------------------------------- estimates

def season_keys(m):
    """strengths per team and season: the keys of the in-sample fits"""
    m = m.copy()
    m["home_sk"] = m.league + "|" + m.season.astype(str) + "|" + m.home
    m["away_sk"] = m.league + "|" + m.season.astype(str) + "|" + m.away
    return m


def estimates(m, goals, ridge=RIDGE, verbose=True):
    """
    In-sample estimates on all matches, one attack / defence per team and
    season (so that the strengths of a team do not have to be constant over
    13 years), with standard errors:

        draw inflation delta (M2), Dixon-Coles rho (M1), bivariate Poisson
        shock (M3), second-half factor and half-time state factors (M7),
        time-bin and goal-difference factors of the in-match model (M8),
        and a likelihood comparison with the Poisson baseline.
    """
    m = season_keys(m)
    keys = ("home_sk", "away_sk")
    out = {}
    t0 = time.time()
    base = RateFit(m, "poisson", ridge=ridge, keys=keys)
    ll0 = float(base.mle.like(base.mle.params, base.mle.model(base.mle.params)))
    out["poisson"] = dict(loglik=ll0, n=len(m))
    for kind in ("draw", "dc", "bp"):
        f = RateFit(m, kind, ridge=ridge, keys=keys)
        ll = float(f.mle.like(f.mle.params, f.mle.model(f.mle.params)))
        out[kind] = dict(shape=f.shape, se=f.shape_se, loglik=ll)
        if verbose:
            print(kind, f.shape, f.shape_se, "%.0fs" % (time.time() - t0),
                  flush=True)
    rows7 = rows_halves(m, keys)
    f7 = IntensityFit(rows7, ridge=ridge, n_time=2)
    out["halves"] = dict(half2=f7.time[1], half2_se=f7.time_se[1],
                         state=f7.state, state_se=f7.state_se)
    rows8 = rows_intensity(m, goals, keys)
    f8 = IntensityFit(rows8, ridge=ridge)
    out["intensity"] = dict(time=f8.time, time_se=f8.time_se,
                            state=f8.state, state_se=f8.state_se)
    # the same without the goal-difference factors: the time bins alone
    f8b = IntensityFit(rows8, ridge=ridge, state=False)
    out["intensity_no_state_loglik"] = float(
        f8b.mle.like(f8b.mle.params, f8b.mle.model(f8b.mle.params)))
    out["intensity_loglik"] = float(
        f8.mle.like(f8.mle.params, f8.mle.model(f8.mle.params)))
    if verbose:
        print("estimates done %.0fs" % (time.time() - t0), flush=True)
    return out


# ------------------------------------------------------ larger data sets

def prepare_table(df):
    """
    A football-data / oddsportal / bookiebacker table in the layout of the
    study: league matches with half-time goals only, sorted, with the block
    of the season and the team keys. Cups and leagues with fewer than
    `WINDOW + 1` seasons are dropped.
    """
    d = df[~df.league.str.contains("CUP")].dropna(
        subset=["hg_ht", "ag_ht"]).copy()
    d = d[(d.hg_ht <= d.hg) & (d.ag_ht <= d.ag)]
    d = d[(d.hg <= 15) & (d.ag <= 15)]
    d = d.sort_values(["league", "season", "date"], kind="stable")
    d = d.reset_index(drop=True)
    seasons = d.groupby("league").season.transform("nunique")
    d = d[seasons >= 2].copy()
    rank = d.groupby(["league", "season"]).cumcount()
    size = d.groupby(["league", "season"])["date"].transform("size")
    d = d[size >= 100].copy()
    rank = d.groupby(["league", "season"]).cumcount()
    size = d.groupby(["league", "season"])["date"].transform("size")
    d["block"] = np.minimum(BLOCKS * rank // size, BLOCKS - 1).astype(int)
    d["home_key"] = d.league + "|" + d.home
    d["away_key"] = d.league + "|" + d.away
    for c in ("hg", "ag", "hg_ht", "ag_ht"):
        d[c] = d[c].astype(int)
    return d


def run_robustness(d, hyper, seasons, models=("M0", "M1", "M2", "M3", "M4",
                                              "M5", "M6", "M7"),
                   verbose=True):
    """walk-forward of M0 - M7 on a prepared table (no goal minutes, so no
    M8); returns the same structure as run_walk_forward"""
    rows7 = rows_halves(d)
    return run_walk_forward(d, rows7, None, hyper, seasons=seasons,
                            models=models, verbose=verbose)


# ------------------------------------------------------------------ main

ROBUST_SEASONS = {"football-data": (2006, 2009, 2012, 2015, 2018),
                  "oddsportal": (2012, 2015, 2018)}


def cache_path():
    import tempfile
    return os.environ.get("FOOTBALL_CACHE", os.path.join(
        tempfile.gettempdir(), "maxlike_football_models.pkl"))


def _log(verbose, *args):
    if verbose:
        print(*args, flush=True)


def robustness(tables, hyper, verbose=True):
    """M0 - M7 on football-data and oddsportal (league matches with
    half-time goals): mean metrics and paired bootstrap against M0 on the
    test seasons of ROBUST_SEASONS"""
    out = {}
    for name in ROBUST_SEASONS:
        t = tables["football_data" if name == "football-data" else "oddsportal"]
        d = prepare_table(t)
        _log(verbose, name, len(d), "league matches with half-time goals")
        res = run_robustness(d, hyper, ROBUST_SEASONS[name], verbose=False)
        per = evaluate(res, d)
        mask = np.ones(len(res["index"]), dtype=bool)
        hg = d.loc[res["index"], "hg"].values
        ag = d.loc[res["index"], "ag"].values
        draw = {k: float(event_probs(g.astype(float), draw_mask()).mean())
                for k, g in res["grids"].items()}
        out[name] = dict(
            n_matches=len(res["index"]), leagues=d.league.nunique(),
            seasons=ROBUST_SEASONS[name], means=mean_table(per),
            bootstrap=paired_bootstrap(per, mask, n_boot=500),
            draw_predicted=draw, draw_observed=float((hg == ag).mean()),
            m2=[p["M2"] for p in res["params"]],
            m1=[p["M1"] for p in res["params"]],
            m7=[p["M7"] for p in res["params"]])
        _log(verbose, name, "done")
    return out


def main(cache=None, force=False, verbose=True, with_robustness=True):
    """
    Runs the whole study (about 20 minutes) or loads its results from the
    cache file (`cache`, default $FOOTBALL_CACHE or a file in the temp
    folder); returns a dict with

        data            counts of the sources, cross-check, stoppage share
        hyper, tuning   chosen hyperparameters and the table behind them
        walk_forward    the predictive score grids of every model for the
                        test matches (index, season, grids, params)
        per_match       per-match metrics, (model, match)
        valid, test     mean metrics per model on the validation (test
                        season <= VALID_LAST) and the test seasons
        bootstrap       paired bootstrap against M0 and against the best
                        single model on the test seasons
        stack           the calibrated mixture (weights, calibration) and
                        its metrics
        estimates       in-sample estimates with standard errors
        robustness      M0 - M7 on football-data and oddsportal
        matches         the soccerbot matches used (no team names are
                        written to the cache)
    """
    import pickle
    cache = cache or cache_path()
    if not force and os.path.exists(cache):
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    t0 = time.time()
    tables = football_data.load_all()
    sb, goals = tables["soccerbot"], tables["goals"]
    summary, details = football_data.crosscheck(sb, tables["football_data"])
    m, g = prepare((sb, goals))
    out = {"data": dict(
        sources={k: dict(games=len(tables[k]),
                         leagues=int(tables[k].league.nunique()),
                         ht_share=float(tables[k].hg_ht.notna().mean()))
                 for k in ("soccerbot", "football_data", "oddsportal",
                           "bookiebacker")},
        soccerbot_used=len(m), soccerbot_minutes_inconsistent=int(
            (~sb.minutes_ok).sum()),
        soccerbot_dropped=len(sb.attrs["dropped"]),
        unreadable=tables["unreadable"], crosscheck=summary,
        crosscheck_details=details,
        goal_minutes=g.minute.value_counts().sort_index(),
        stoppage_share={1: float((g.stoppage == 1).mean()),
                        2: float((g.stoppage == 2).mean())})}
    _log(verbose, "data ready %.0fs" % (time.time() - t0))
    hyper, table = tune(m, verbose=verbose)
    hyper = {k: float(v) for k, v in hyper.items()}
    out.update(hyper=hyper, tuning=table)
    rows7, rows8 = rows_halves(m), rows_intensity(m, g)
    res = run_walk_forward(m, rows7, rows8, hyper, verbose=verbose)
    per = evaluate(res, m)
    valid = res["season"] <= VALID_LAST
    idx = res["index"]
    hg, ag = m.loc[idx, "hg"].values, m.loc[idx, "ag"].values
    out.update(walk_forward=res, per_match=per,
               valid=mean_table(per, valid), test=mean_table(per, ~valid),
               observed=dict(draw_valid=float((hg == ag)[valid].mean()),
                             draw_test=float((hg == ag)[~valid].mean()),
                             over25_valid=float((hg + ag > 2.5)[valid].mean()),
                             over25_test=float((hg + ag > 2.5)[~valid].mean())))
    # stacked mixture, weights and calibration on the validation matches
    gv = {k: v[valid] for k, v in res["grids"].items()}
    gt = {k: v[~valid] for k, v in res["grids"].items()}
    cal = Calibrated(gv, hg[valid], ag[valid])
    stack = {"stack": cal.predict(gt, False), "stack+cal": cal.predict(gt)}
    smetrics = {k: metrics(v, hg[~valid], ag[~valid]).set_index(idx[~valid])
                for k, v in stack.items()}
    per_test = per.loc[(slice(None), idx[~valid]), :]
    per_all = pd.concat([per_test, pd.concat(smetrics, names=["model", "match"])])
    best = out["test"].score_ll.drop(["M0"]).idxmin()
    out["stack"] = dict(weights=cal.weights, draw_calibration=cal.draw,
                        over_calibration=cal.over, grids=stack,
                        means=pd.DataFrame({k: v.mean()
                                            for k, v in smetrics.items()}).T,
                        best_single=best)
    mask = np.ones((~valid).sum(), dtype=bool)
    out["bootstrap"] = dict(
        vs_M0=paired_bootstrap(per_all, mask, "M0"),
        vs_best=paired_bootstrap(per_all, mask, best))
    out["estimates"] = estimates(m, g, ridge=hyper["ridge"], verbose=verbose)
    if with_robustness:
        out["robustness"] = robustness(tables, hyper, verbose=verbose)
    out["matches"] = m[["league", "season", "date", "block", "hg", "ag",
                        "hg_ht", "ag_ht"]]
    out["seconds"] = time.time() - t0
    with open(cache, "wb") as fh:
        pickle.dump(out, fh)
    return out


def copula_analysis(r, cop_walk, estimates_table):
    """
    Combine the copula grids with the results of main(): metrics, paired
    bootstrap against M0, M1, M2, M6 and M10 on the test seasons, the
    average shift of probability (draws by score, margins, totals) and the
    mixture with the copula models added.
    """
    wf = r["walk_forward"]
    assert (wf["index"] == cop_walk["index"]).all()
    m = r["matches"]
    idx = wf["index"]
    test = wf["season"] > VALID_LAST
    hg, ag = m.loc[idx, "hg"].values, m.loc[idx, "ag"].values
    names = list(cop_walk["grids"])
    per = {}
    for k in names:
        per[k] = metrics(cop_walk["grids"][k][test].astype(float), hg[test],
                         ag[test]).set_index(idx[test])
    per_cop = pd.concat(per, names=["model", "match"])
    per_old = r["per_match"].loc[(slice(None), idx[test]), :]
    per_all = pd.concat([per_old, per_cop])
    mask = np.ones(test.sum(), dtype=bool)
    cols = ("score_ll", "rps", "ou2.5_ll", "btts_ll")
    boots = {}
    for base in ("M0", "M1", "M2", "M6", "M10"):
        sub = per_all.loc[[base] + names]
        boots[base] = paired_bootstrap(sub, mask, base, cols=cols,
                                       n_boot=500)
    means = per_cop.groupby(level="model").mean().loc[names]
    # where the mass goes
    shift, observed = {}, None
    for k in ["M0", "M1", "M2", "M6", "M10"] + names:
        g = (wf["grids"][k] if k in wf["grids"] else
             cop_walk["grids"][k])[test].astype(float)
        shift[k], observed = mass_profile(g, hg[test], ag[test])
    shift = pd.DataFrame(shift).T
    # parameters of the walk-forward fits: mean and sd over the splits
    par = {}
    for k in names:
        th = np.array([p[k][0] for p in cop_walk["params"]])
        par[k] = dict(theta_mean=th.mean(), theta_sd=th.std(),
                      tau_mean=np.mean([kendall_tau(k.split(":")[1], x)
                                        for x in th]))
    par = pd.DataFrame(par).T
    # mixture with the copula models added
    valid = ~test
    all_grids = {k: v for k, v in wf["grids"].items()}
    all_grids.update(cop_walk["grids"])
    gv = {k: v[valid] for k, v in all_grids.items()}
    gt = {k: v[test] for k, v in all_grids.items()}
    cal = Calibrated(gv, hg[valid], ag[valid])
    stack = {"stack (+copulas)": cal.predict(gt, False),
             "stack+cal (+copulas)": cal.predict(gt)}
    smet = {k: metrics(v, hg[test], ag[test]).set_index(idx[test])
            for k, v in stack.items()}
    sm_all = pd.concat([per_all.loc[["M0", "M9"]],
                        pd.concat(smet, names=["model", "match"]),
                        pd.concat({"stack+cal": metrics(
                            r["stack"]["grids"]["stack+cal"], hg[test],
                            ag[test]).set_index(idx[test])},
                            names=["model", "match"])])
    stack_boot = paired_bootstrap(sm_all, mask, "stack+cal", cols=cols,
                                  n_boot=500)
    return dict(means=means, bootstrap=boots, shift=shift, observed=observed,
                parameters=par, estimates=estimates_table,
                weights=cal.weights, stack_means=pd.DataFrame(
                    {k: v.mean() for k, v in smet.items()}).T,
                stack_vs_previous=stack_boot, names=names)


def copula_main(cache=None, force=False, verbose=True):
    """The copula comparison (about 10 minutes after main()); returns the
    dict of copula_analysis plus the robustness of the two best families."""
    import pickle
    path = (cache or cache_path()) + ".copula"
    if not force and os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    r = main(cache=cache)
    m, g = prepare()
    hyper = r["hyper"]
    est = copula_estimates(m, ridge=hyper["ridge"])
    walk = run_copula_walk(m, hyper, verbose=verbose)
    out = copula_analysis(r, walk, est)
    out["walk_forward"] = walk
    # robustness: the two families with the best static-base score
    best = out["means"].loc[[k for k in out["names"] if k.startswith("C:")]
                            ].score_ll.sort_values().index[:2]
    fams = [k.split(":")[1] for k in best]
    tables = football_data.load_all()
    rob = {}
    for name, key in (("football-data", "football_data"),
                      ("oddsportal", "oddsportal")):
        d = prepare_table(tables[key])
        res = run_robustness(d, hyper, ROBUST_SEASONS[name], models=("M0",),
                             verbose=False)
        cw = run_copula_walk(d, hyper, families=fams,
                             seasons=ROBUST_SEASONS[name], verbose=False)
        hg, ag = d.loc[res["index"], "hg"].values, d.loc[res["index"],
                                                         "ag"].values
        per = {"M0": metrics(res["grids"]["M0"].astype(float), hg,
                             ag).set_index(res["index"])}
        for k, v in cw["grids"].items():
            per[k] = metrics(v.astype(float), hg, ag).set_index(cw["index"])
        per = pd.concat(per, names=["model", "match"])
        rob[name] = dict(
            n_matches=len(hg), families=fams,
            means=per.groupby(level="model").mean(),
            bootstrap=paired_bootstrap(per, np.ones(len(hg), dtype=bool),
                                       "M0", n_boot=500),
            theta={k: float(np.mean([p[k][0] for p in cw["params"]]))
                   for k in cw["grids"]})
    out["robustness"] = rob
    with open(path, "wb") as fh:
        pickle.dump(out, fh)
    return out


if __name__ == "__main__":
    r = main()
    pd.set_option("display.width", 200)
    print(r["test"].round(4).to_string())


# ------------------------------------------------------- copula families

def _debye1(a):
    from scipy.integrate import quad
    return quad(lambda t: t / np.expm1(t), 0, a)[0] / a if a != 0 else 1.


def _tau_frank(a):
    return 1 - 4 / a * (1 - _debye1(a)) if a != 0 else 0.


def _tau_amh(t):
    if abs(t) < 1e-8:
        return 0.
    return (3 * t - 2) / (3 * t) - 2 * (1 - t) ** 2 * np.log(1 - t) / (3 * t * t)


def _copulas():
    from maxlike.func.copula import (Gaussian, Frank, Clayton, Gumbel,
                                     AkiMikhailHaq)
    # name: (class, lower bound, upper bound, survival, Kendall tau, tail)
    return {
        "Gaussian": (Gaussian, -.6, .6, False,
                     lambda r: 2 / np.pi * np.arcsin(r), "none"),
        "Frank": (Frank, -6., 6., False, _tau_frank, "none"),
        "AMH": (AkiMikhailHaq, -.99, .99, False, _tau_amh, "weak"),
        "Clayton": (Clayton, 1e-3, 4., False, lambda a: a / (a + 2),
                    "lower (low scores)"),
        "Clayton-S": (Clayton, 1e-3, 4., True, lambda a: a / (a + 2),
                      "upper (high scores)"),
        "Gumbel": (Gumbel, 1., 4., False, lambda a: 1 - 1 / a,
                   "upper (high scores)"),
        "Gumbel-S": (Gumbel, 1., 4., True, lambda a: 1 - 1 / a,
                     "lower (low scores)"),
    }


COPULA_NAMES = ["Gaussian", "Frank", "AMH", "Clayton", "Clayton-S", "Gumbel",
                "Gumbel-S"]


def grid_copula_family(lh, la, family, theta):
    """
    Joint score grid P(i, j) = C(F(i), G(j)) - C(F(i-1), G(j)) -
    C(F(i), G(j-1)) + C(F(i-1), G(j-1)) with Poisson marginals and the
    copula `family` of maxlike.func.copula. '-S' is the survival copula
    C^(u, v) = u + v - 1 + C(1 - u, 1 - v), computed by reversing both
    marginals (the upper tail of C becomes the lower tail: the low scores).
    """
    cls, lo, hi, survival, _, _ = _copulas()[family]
    if family == "Frank" and abs(theta) < 1e-4:
        theta = 1e-4
    if family == "Gumbel" or family == "Gumbel-S":
        theta = max(theta, 1.)
    p, q = pois_pmf(lh), pois_pmf(la)
    if survival:
        p, q = p[:, ::-1], q[:, ::-1]
    joint = np.asarray(cls(theta)([p, q]).values)
    if survival:
        joint = joint[:, ::-1, ::-1]
    return normalise(np.maximum(joint, 0))


def _loglik_copula(lh, la, hg, ag, family, theta):
    p = grid_copula_family(lh, la, family, theta)
    n = len(lh)
    return np.log(np.maximum(p[np.arange(n), np.minimum(hg, GRID - 1),
                               np.minimum(ag, GRID - 1)], 1e-12)).sum()


def fit_copula(lh, la, hg, ag, family, n_max=2500, seed=0, se=False):
    """
    Copula parameter by maximum likelihood with the Poisson marginals of
    the rates (lh, la) held fixed (a one-dimensional bounded search on a
    subsample of at most n_max matches). With se=True returns also the
    standard error from the curvature of the profile log-likelihood. The
    copulas of the library have no derivatives, so this is a two-stage fit.
    Returns (theta, se or None, log-likelihood gain over independence).
    """
    from scipy.optimize import minimize_scalar
    cls, lo, hi, _, _, _ = _copulas()[family]
    ix = np.arange(len(lh))
    if len(ix) > n_max:
        ix = np.sort(np.random.default_rng(seed).choice(ix, n_max,
                                                        replace=False))
    a, b, x, y = lh[ix], la[ix], hg[ix], ag[ix]
    f = lambda t: -_loglik_copula(a, b, x, y, family, t)    # noqa: E731
    r = minimize_scalar(f, bounds=(lo, hi), method="bounded",
                        options={"xatol": 2e-3})
    theta = float(r.x)
    indep = {"Gumbel": 1., "Gumbel-S": 1., "Clayton": 1e-3,
             "Clayton-S": 1e-3}.get(family, 1e-4 if family == "Frank" else 0.)
    gain = -r.fun + f(indep)
    if gain < 0:                           # boundary: independence
        theta, gain = indep, 0.
    err = None
    if se:
        h = .02 * (hi - lo) / 2
        t0 = min(max(theta, lo + h), hi - h)
        d2 = (f(t0 + h) - 2 * f(t0) + f(t0 - h)) / h ** 2
        err = float(1 / np.sqrt(d2)) if d2 > 0 else np.nan
    return theta, err, float(gain)


def kendall_tau(family, theta):
    return float(_copulas()[family][4](theta))


def rates_at(fit, test, period):
    """rates of a dynamic RateFit with the strengths of `period` (array)"""
    n = len(fit.team_ix)
    att, dfn = np.zeros((n + 1, fit.attack.shape[1])), np.zeros(
        (n + 1, fit.attack.shape[1]))
    att[:-1], dfn[:-1] = fit.attack, fit.defence
    h = test[fit.keys[0]].map(fit.team_ix).fillna(n).astype(int).values
    a = test[fit.keys[1]].map(fit.team_ix).fillna(n).astype(int).values
    lg = test.league.map(fit.league_ix).values.astype(int)
    per = np.minimum(np.asarray(period), fit.attack.shape[1] - 1)
    base = fit.mu[lg]
    return (np.exp(base + att[h, per] - dfn[a, per] + fit.home[lg] / 2),
            np.exp(base + att[a, per] - dfn[h, per] - fit.home[lg] / 2))


def run_copula_split(m, train_ix, test_ix, t, b, hyper, families):
    """grids {'C:fam' (static base), 'CD:fam' (dynamic base)}, params"""
    train, test = m.loc[train_ix].copy(), m.loc[test_ix]
    ridge = hyper["ridge"]
    t0 = t - WINDOW
    train["period"] = (train.season - t0) * BLOCKS + train.block
    fp = (t - t0) * BLOCKS + b
    f0 = RateFit(train, "poisson", ridge=ridge)
    f6 = RateFit(train, "poisson", ridge=ridge, sigma=hyper["sigma"],
                 forecast_period=fp)
    bases = {"C": (f0.rates(train), f0.rates(test)),
             "CD": (rates_at(f6, train, train.period.values),
                    f6.rates(test))}
    hg, ag = train.hg.values, train.ag.values
    grids, par = {}, {}
    for tag, (rtr, rte) in bases.items():
        for fam in families:
            theta, _, gain = fit_copula(rtr[0], rtr[1], hg, ag, fam)
            grids["%s:%s" % (tag, fam)] = grid_copula_family(
                rte[0], rte[1], fam, theta).astype(np.float32)
            par["%s:%s" % (tag, fam)] = (theta, gain)
    return grids, par


def run_copula_walk(m, hyper, families=COPULA_NAMES, seasons=None,
                    verbose=True):
    sp = [s for s in splits(m) if seasons is None or s[0] in seasons]
    parts, index, params = {}, [], []
    t0 = time.time()
    for k, (t, b, tr, te) in enumerate(sp):
        grids, par = run_copula_split(m, tr, te, t, b, hyper, families)
        for name, g in grids.items():
            parts.setdefault(name, []).append(g)
        index.append(te)
        params.append(dict(season=t, block=b, **par))
        if verbose:
            print("copula split %d/%d season %d block %d, %.0fs" % (
                k + 1, len(sp), t, b, time.time() - t0), flush=True)
    index = np.concatenate(index)
    return dict(index=index, season=m.loc[index, "season"].values,
                grids={k: np.concatenate(v) for k, v in parts.items()},
                params=params)


def copula_estimates(m, ridge=RIDGE, families=COPULA_NAMES):
    """in-sample dependence parameters with standard errors on all
    matches (static strengths per team and season as marginals)"""
    m = season_keys(m)
    f0 = RateFit(m, "poisson", ridge=ridge, keys=("home_sk", "away_sk"))
    lh, la = f0.rates(m, ) if False else f0.rates(m)
    rows = {}
    for fam in families:
        theta, se, gain = fit_copula(lh, la, m.hg.values, m.ag.values, fam,
                                     n_max=len(m), se=True)
        rows[fam] = dict(theta=theta, se=se, tau=kendall_tau(fam, theta),
                         loglik_gain=gain,
                         tail=_copulas()[fam][5])
    return pd.DataFrame(rows).T


def mass_profile(grids, hg, ag):
    """
    Where the probability goes: mean over matches of the probability of the
    draws by score, the one-goal margins and the total goals, for the score
    grids `grids` (n, G, G) and for the observed scores (hg, ag).
    """
    i, j = np.indices((GRID, GRID))
    tot = i + j
    cells = {"0-0": (i == 0) & (j == 0), "1-1": (i == 1) & (j == 1),
             "2-2": (i == 2) & (j == 2), "3-3+": (i == j) & (i >= 3),
             "any draw": i == j, "margin 1": abs(i - j) == 1,
             "margin 2": abs(i - j) == 2, "margin 3+": abs(i - j) >= 3,
             "total 0": tot == 0, "total 1": tot == 1, "total 2": tot == 2,
             "total 3": tot == 3, "total 4": tot == 4, "total 5+": tot >= 5}
    hg, ag = np.minimum(hg, GRID - 1), np.minimum(ag, GRID - 1)
    obs = {k: float(c[hg, ag].mean()) for k, c in cells.items()}
    out = {k: grids[:, c].sum(1).mean() for k, c in cells.items()}
    return pd.Series(out), pd.Series(obs)

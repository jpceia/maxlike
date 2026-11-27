"""
Bookmaker odds against the score models (stage 2a of the football study).

Local data only (football-data). Closing Pinnacle 1X2 (PSCH / PSCD / PSCA);
over/under 2.5 (Pinnacle closing PC>2.5 / PC<2.5 from 2019, the Betbrain
average BbAv>2.5 / BbAv<2.5 before); Asian handicap (Pinnacle closing
AHCh / PCAHH / PCAHA from 2019, the Betbrain average line BbAHh with
BbAvAHH / BbAvAHA before).

The odds are de-margined with Shin's method (or the power method), never
multiplicatively: proportional scaling spreads the margin evenly over the
probabilities and creates a false favourite-longshot tilt.

    1. information test: does a results-only model add to the closing
       market? (blend of logits, fitted on validation seasons)
    2. market-calibrated structural model: for every match the two rates of
       a score model with fixed shape (Poisson, Dixon-Coles, draw
       inflation, Clayton copula, in-match score-state model) are fitted
       to the de-margined odds, and the quantities that are not inputs are
       scored against the real results
    3. half time: the same rates predict the final result given the
       half-time score, with and without the score-state factors
"""
import os
import sys
import time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))
import data as football_data  # noqa: E402
import score_models as sm  # noqa: E402

GRID = sm.GRID


# ----------------------------------------------------------------- odds

def load_odds(base=None):
    """
    One row per match with closing Pinnacle 1X2 odds (and over/under 2.5
    and Asian handicap odds where the files have them):
    league, season, date, home, away, hg, ag, hg_ht, ag_ht, o1, ox, o2,
    ou_over, ou_under, ou_src ('pinnacle' or 'average'), ah_line, ah_home,
    ah_away, ah_src. Odds are decimal.
    """
    folder = os.path.join(base or football_data.root(), "football-data")
    parts = []
    names = {"HomeTeam": "home", "AwayTeam": "away", "FTHG": "hg",
             "FTAG": "ag", "HTHG": "hg_ht", "HTAG": "ag_ht", "Date": "date",
             "PSCH": "o1", "PSCD": "ox", "PSCA": "o2"}
    ou_cols = (("PC>2.5", "PC<2.5", "pinnacle"),
               ("BbAv>2.5", "BbAv<2.5", "average"))
    ah_cols = (("AHCh", "PCAHH", "PCAHA", "pinnacle"),
               ("BbAHh", "BbAvAHH", "BbAvAHA", "average"))
    for path, league, code in football_data._files(folder):
        d = pd.read_csv(path, encoding="latin-1")
        if "PSCH" not in d or "HomeTeam" not in d:
            continue
        out = d[[c for c in names if c in d]].rename(columns=names)
        for c in ("hg_ht", "ag_ht"):
            if c not in out:
                out[c] = np.nan
        out["ou_over"] = out["ou_under"] = np.nan
        out["ou_src"] = ""
        for over, under, src in ou_cols:
            if over in d and d[over].notna().any():
                out["ou_over"], out["ou_under"] = d[over], d[under]
                out["ou_src"] = src
                break
        out["ah_line"] = out["ah_home"] = out["ah_away"] = np.nan
        out["ah_src"] = ""
        for line, h, a, src in ah_cols:
            if line in d and h in d and d[h].notna().any():
                out["ah_line"], out["ah_home"], out["ah_away"] = \
                    d[line], d[h], d[a]
                out["ah_src"] = src
                break
        out["league"], out["season"] = league, int(code)
        out["date"] = football_data.parse_dates(out["date"])
        parts.append(out)
    o = pd.concat(parts, ignore_index=True)
    for c in ("hg", "ag", "hg_ht", "ag_ht", "o1", "ox", "o2", "ou_over",
              "ou_under", "ah_line", "ah_home", "ah_away"):
        o[c] = pd.to_numeric(o[c], errors="coerce")
    o = o.dropna(subset=["date", "hg", "ag", "o1", "ox", "o2"])
    o = o[(o[["o1", "ox", "o2"]] > 1).all(axis=1)]
    return o.reset_index(drop=True)


def shin(odds, iters=80):
    """
    Shin (1993) implied probabilities of decimal `odds` (n, k): with the
    insider share z, p_i = (sqrt(z^2 + 4 (1 - z) pi_i^2 / S) - z) /
    (2 (1 - z)), pi_i = 1 / odds_i, S = sum(pi); z solves sum p_i = 1
    (bisection). The margin is taken more from the longshots than from the
    favourite, unlike proportional scaling.
    """
    pi = 1 / np.asarray(odds, dtype=float)
    S = pi.sum(1, keepdims=True)

    def probs(z):
        return (np.sqrt(z ** 2 + 4 * (1 - z) * pi ** 2 / S) - z) / \
            (2 * (1 - z))

    lo, hi = np.zeros((len(pi), 1)), np.full((len(pi), 1), .999)
    for _ in range(iters):
        mid = (lo + hi) / 2
        over = probs(mid).sum(1, keepdims=True) > 1
        lo = np.where(over, mid, lo)
        hi = np.where(over, hi, mid)
    p = probs((lo + hi) / 2)
    return p / p.sum(1, keepdims=True)


def power_method(odds, iters=80):
    """implied probabilities pi_i ** k with k chosen so that they sum to 1"""
    pi = 1 / np.asarray(odds, dtype=float)
    lo, hi = np.ones((len(pi), 1)), np.full((len(pi), 1), 60.)
    for _ in range(iters):
        mid = (lo + hi) / 2
        over = (pi ** mid).sum(1, keepdims=True) > 1
        lo = np.where(over, mid, lo)
        hi = np.where(over, hi, mid)
    p = pi ** ((lo + hi) / 2)
    return p / p.sum(1, keepdims=True)


def proportional(odds):
    pi = 1 / np.asarray(odds, dtype=float)
    return pi / pi.sum(1, keepdims=True)


# ---------------------------------------------------------- score shapes

def margin_pmf(p):
    """pmf of the goal difference x - y on -(G-1) .. G-1, shape (n, 2G-1)"""
    n = len(p)
    out = np.zeros((n, 2 * GRID - 1))
    for k in range(-(GRID - 1), GRID):
        out[:, k + GRID - 1] = np.trace(p, offset=-k, axis1=1, axis2=2) \
            if k <= 0 else np.trace(p, offset=-k, axis1=1, axis2=2)
    return out


def ah_home(p, line):
    """
    Probability that the home side covers an Asian handicap `line` (home
    handicap, e.g. -0.25), given that the stake is not returned: quarter
    lines split the stake over the two neighbouring half-lines.
    """
    m = margin_pmf(p)
    d = np.arange(-(GRID - 1), GRID)
    line = np.asarray(line, dtype=float)
    quarter = np.abs(line * 4 % 2) == 1
    comps = [(np.where(quarter, line - .25, line), 1.),
             (np.where(quarter, line + .25, line), 1.)]   # same line twice
    # when the line is not a quarter both components are the line itself
    win = np.zeros(len(p))
    tot = np.zeros(len(p))
    for c, _ in comps:
        a = d[None, :] + c[:, None]
        win += (m * (a > 0)).sum(1)
        tot += (m * (a != 0)).sum(1)
    return win / np.maximum(tot, 1e-9)


def shape_functions(est, cop_theta=None, interpolate=True):
    """
    Score grids as functions of the two rates, with the shape fixed from
    stage 1 (`est` = the in-sample estimates of score_models.estimates):

        'Poisson', 'Dixon-Coles' (rho), 'Draw inflation' (delta),
        'Clayton' (copula theta), 'M8' (in-match: time-bin and goal
        difference factors; the rates are per 90 minutes, as expected
        goals), 'M8 no state' (time bins only).

    Each is fn(lh, la) -> (n, G, G).
    """
    rho = est["dc"]["shape"]
    delta = est["draw"]["shape"]
    time_, state = est["intensity"]["time"], est["intensity"]["state"]
    zero = np.zeros_like(state)
    fns = {
        "Poisson": sm.grid_poisson,
        "Dixon-Coles": lambda a, b: sm.grid_dc(a, b, rho),
        "Draw inflation": lambda a, b: sm.grid_draw(a, b, delta),
        "Clayton": lambda a, b: sm.grid_copula_family(
            a, b, "Clayton", cop_theta),
        "M8 no state": lambda a, b: sm.grid_intensity(
            a / 90, b / 90, time_, zero),
        "M8": lambda a, b: sm.grid_intensity(a / 90, b / 90, time_, state),
    }
    if interpolate:
        for k in ("M8 no state", "M8"):
            fns[k] = Interpolated(fns[k])
    return fns


class Interpolated:
    """
    Bilinear interpolation, in the log of the two rates, of a grid
    function evaluated once on a lattice: the in-match recursion is too
    slow to run for every Newton step of every match. The lattice step is
    0.05 in log rate (the interpolation error is of the order 1e-4).
    """

    def __init__(self, fn, lo=.12, hi=6., n=72):
        self.lo, self.hi, self.n = np.log(lo), np.log(hi), n
        x = np.linspace(self.lo, self.hi, n)
        a, b = np.meshgrid(x, x, indexing="ij")
        g = fn(np.exp(a.ravel()), np.exp(b.ravel()))
        self.table = g.reshape(n, n, GRID, GRID)

    def __call__(self, lh, la):
        step = (self.hi - self.lo) / (self.n - 1)
        u = np.clip((np.log(lh) - self.lo) / step, 0, self.n - 1.000001)
        v = np.clip((np.log(la) - self.lo) / step, 0, self.n - 1.000001)
        i, j = u.astype(int), v.astype(int)
        fu, fv = (u - i)[:, None, None], (v - j)[:, None, None]
        t = self.table
        g = ((1 - fu) * (1 - fv) * t[i, j] + fu * (1 - fv) * t[i + 1, j] +
             (1 - fu) * fv * t[i, j + 1] + fu * fv * t[i + 1, j + 1])
        return g / g.sum((1, 2), keepdims=True)


# ------------------------------------------------------------ calibration

class Target:
    """a market the model is fitted to: de-margined probabilities p (n, k),
    the model's probabilities as a function of the grid, and a mask of the
    matches that have the market"""

    def __init__(self, name, p, model, mask=None):
        self.name = name
        self.p = np.where(np.isnan(p), 1. / p.shape[1], p)
        self.model = model
        self.mask = np.ones(len(p), dtype=bool) if mask is None else mask


def targets_from_odds(o, use=("1x2",), margin=shin):
    """Targets for the market inputs `use` in ('1x2', 'ou', 'ah')"""
    out = []
    if "1x2" in use:
        p = margin(o[["o1", "ox", "o2"]].values)
        out.append(Target("1x2", p, sm.outcome_probs))
    if "ou" in use:
        has = o.ou_over.notna().values & o.ou_under.notna().values
        od = o[["ou_over", "ou_under"]].fillna(2.).values
        p = margin(od)
        out.append(Target("ou2.5", p, lambda g: np.stack(
            [sm.total_over(g, 2.5), 1 - sm.total_over(g, 2.5)], 1), has))
    if "ah" in use:
        has = o.ah_line.notna().values & o.ah_home.notna().values & \
            o.ah_away.notna().values
        od = o[["ah_home", "ah_away"]].fillna(2.).values
        p = margin(od)
        line = o.ah_line.fillna(0.).values
        out.append(Target("ah", p, lambda g, line=line: (lambda q: np.stack(
            [q, 1 - q], 1))(ah_home(g, line)), has))
    return out


def calibrate(fn, targets, init=(1.4, 1.1), iters=30, tol=1e-7):
    """
    Rates (lh, la) of every match that make the shape `fn` reproduce the
    de-margined market probabilities: minimises, per match, the sum over
    the markets of sum_k (q_k - p_k)^2 / p_k, the second-order expansion of
    the Kullback-Leibler divergence of the market from the model (the
    objective of docs/examples/football_market_calibration.py), by
    Levenberg-Marquardt with finite-difference Jacobians, vectorised over
    matches. Returns dict(lh, la, grid, kl per market).
    """
    n = len(targets[0].p)
    th = np.log(np.tile(np.asarray(init, dtype=float), (n, 1)))

    def resid(t):
        g = fn(np.exp(t[:, 0]), np.exp(t[:, 1]))
        r = [(tg.model(g) - tg.p) / np.sqrt(tg.p) * tg.mask[:, None]
             for tg in targets]
        return g, np.concatenate(r, axis=1)

    g, r = resid(th)
    cost = (r ** 2).sum(1)
    mu = np.full(n, 1e-2)
    h = 1e-4
    for _ in range(iters):
        J = np.zeros(r.shape + (2,))
        for j in range(2):
            t2 = th.copy()
            t2[:, j] += h
            J[:, :, j] = (resid(t2)[1] - r) / h
        JtJ = np.einsum("nkj,nkl->njl", J, J)
        Jtr = np.einsum("nkj,nk->nj", J, r)
        A = JtJ + mu[:, None, None] * np.eye(2)
        step = -np.linalg.solve(A, Jtr[:, :, None])[:, :, 0]
        step = np.clip(step, -.6, .6)
        g2, r2 = resid(th + step)
        cost2 = (r2 ** 2).sum(1)
        better = cost2 < cost
        th = np.where(better[:, None], th + step, th)
        r = np.where(better[:, None], r2, r)
        g = np.where(better[:, None, None], g2, g)
        cost = np.where(better, cost2, cost)
        mu = np.where(better, mu / 4, mu * 6)
        if np.abs(step[better]).max(initial=0) < tol:
            break
    # Kullback-Leibler divergence market -> model, per market
    kl = {}
    for tg in targets:
        q = np.clip(tg.model(g), 1e-12, 1)
        kl[tg.name] = np.where(tg.mask, (tg.p * np.log(tg.p / q)).sum(1),
                               np.nan)
    return dict(lh=np.exp(th[:, 0]), la=np.exp(th[:, 1]), grid=g, kl=kl,
                cost=cost)


# ----------------------------------------------------- derived quantities

def derived_metrics(p, hg, ag):
    """
    Per-match log loss of the quantities a score model prices: exact
    score, BTTS, over/under 1.5, 2.5 and 3.5, over 0.5 / 1.5 goals of each
    team, the goal margin (<= -2, -1, 0, 1, >= 2), and the draw at each
    score (the binary event '0-0', '1-1', '2-2', '3-3 or more').
    """
    n = len(p)
    cap = lambda v: np.minimum(v, GRID - 1)         # noqa: E731
    x, y = cap(hg), cap(ag)
    eps = 1e-12
    i, j = np.indices((GRID, GRID))

    def binary(mask, obs):
        q = np.clip(p[:, mask].sum(1), eps, 1 - eps)
        return -np.where(obs, np.log(q), np.log(1 - q))

    out = {"score": -np.log(np.maximum(p[np.arange(n), x, y], eps)),
           "btts": binary((i > 0) & (j > 0), (hg > 0) & (ag > 0))}
    for line in (1.5, 2.5, 3.5):
        out["ou%.1f" % line] = binary(i + j > line, hg + ag > line)
    for line in (.5, 1.5):
        out["home>%.1f" % line] = binary(i > line, hg > line)
        out["away>%.1f" % line] = binary(j > line, ag > line)
    cats = [i - j <= -2, i - j == -1, i == j, i - j == 1, i - j >= 2]
    d = hg - ag
    obs = np.select([d <= -2, d == -1, d == 0, d == 1], [0, 1, 2, 3], 4)
    pm = np.stack([p[:, c].sum(1) for c in cats], 1)
    out["margin"] = -np.log(np.maximum(pm[np.arange(n), obs], eps))
    for name, cell in (("0-0", (i == 0) & (j == 0)),
                       ("1-1", (i == 1) & (j == 1)),
                       ("2-2", (i == 2) & (j == 2)),
                       ("3-3+", (i == j) & (i >= 3))):
        o = (hg == ag) & ((hg == int(name[0])) if name != "3-3+" else
                          (hg >= 3))
        out["draw " + name] = binary(cell, o)
    return pd.DataFrame(out)


DERIVED_GROUPS = {
    "exact score": ["score"],
    "BTTS": ["btts"],
    "over/under 1.5": ["ou1.5"],
    "over/under 3.5": ["ou3.5"],
    "team totals": ["home>0.5", "home>1.5", "away>0.5", "away>1.5"],
    "margin": ["margin"],
    "draw by score": ["draw 0-0", "draw 1-1", "draw 2-2", "draw 3-3+"],
    "over/under 2.5": ["ou2.5"],
}


def group_losses(per):
    """average of the columns of each group, per match"""
    return pd.DataFrame({k: per[v].mean(axis=1)
                         for k, v in DERIVED_GROUPS.items()})


def bootstrap_mean_diff(a, b, n_boot=1000, seed=0):
    """mean of a - b with a 95% interval (resampling matches)"""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    boot = np.array([d[rng.integers(0, len(d), len(d))].mean()
                     for _ in range(n_boot)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return d.mean(), lo, hi


# ------------------------------------------------------- 1. information

def _softmax_scores(a, b, lm, lq):
    z = a * lm + b * lq
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_blend(market, model, outcome, intercept=False):
    """
    Geometric blend of the market and the model,
    p_k  ~  exp(a log p_market,k + b log p_model,k), normalised
    (for two outcomes this is logit p = a logit p_market + b logit p_model
    with no intercept; intercept=True adds one for the binary case).
    Fitted by maximum likelihood on (market, model) probabilities (n, k)
    and the observed outcome index (n,). Returns a, b and their standard
    errors from the numerical Hessian.
    """
    from scipy.optimize import minimize
    lm = np.log(np.clip(market, 1e-9, 1))
    lq = np.log(np.clip(model, 1e-9, 1))
    n = len(outcome)

    def nll(t):
        p = _softmax_scores(t[0], t[1], lm, lq)
        return -np.log(np.maximum(p[np.arange(n), outcome], 1e-12)).sum()

    res = minimize(nll, [1., 0.], method="BFGS")
    t, h = res.x, 1e-3
    H = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            def f(di, dj):
                tt = t.copy()
                tt[i] += di
                tt[j] += dj
                return nll(tt)
            H[i, j] = (f(h, h) - f(h, -h) - f(-h, h) + f(-h, -h)) / (4 * h * h)
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return dict(a=t[0], b=t[1], se_a=se[0], se_b=se[1])


def apply_blend(market, model, a, b):
    lm = np.log(np.clip(market, 1e-9, 1))
    lq = np.log(np.clip(model, 1e-9, 1))
    return _softmax_scores(a, b, lm, lq)


def prepare_odds_table(o):
    """the odds table in the layout of the study (league, season, date,
    block, keys); matches without the minimum history are kept"""
    d = o.copy()
    d = d.sort_values(["league", "season", "date"], kind="stable")
    d = d.reset_index(drop=True)
    size = d.groupby(["league", "season"])["date"].transform("size")
    rank = d.groupby(["league", "season"]).cumcount()
    d["block"] = np.minimum(sm.BLOCKS * rank // size,
                            sm.BLOCKS - 1).astype(int)
    d["home_key"] = d.league + "|" + d.home
    d["away_key"] = d.league + "|" + d.away
    for c in ("hg", "ag"):
        d[c] = d[c].astype(int)
    return d


def history_table(leagues, base=None):
    """all football-data matches of `leagues` (full-time scores, no
    half-time requirement) as the table of the walk-forward"""
    fd, _ = football_data.load_football_data(base)
    d = fd[fd.league.isin(leagues)].copy()
    d = d[(d.hg <= 15) & (d.ag <= 15)]
    d = d.sort_values(["league", "season", "date"], kind="stable")
    d = d.reset_index(drop=True)
    size = d.groupby(["league", "season"])["date"].transform("size")
    d = d[size >= 100].copy()
    rank = d.groupby(["league", "season"]).cumcount()
    size = d.groupby(["league", "season"])["date"].transform("size")
    d["block"] = np.minimum(sm.BLOCKS * rank // size,
                            sm.BLOCKS - 1).astype(int)
    d["home_key"] = d.league + "|" + d.home
    d["away_key"] = d.league + "|" + d.away
    for c in ("hg", "ag"):
        d[c] = d[c].astype(int)
    return d


def join_odds(history, odds):
    """attach the odds to the history table by league, season, date and
    teams (the same files, so the names are identical)"""
    k = ["league", "season", "date", "home", "away"]
    cols = k + ["o1", "ox", "o2", "ou_over", "ou_under", "ou_src",
                "ah_line", "ah_home", "ah_away", "ah_src", "hg_ht", "ag_ht"]
    o = odds[cols].drop_duplicates(k)
    h = history.drop(columns=["hg_ht", "ag_ht"], errors="ignore")
    return h.merge(o, on=k, how="left")


# ------------------------------------------------------------ 3. half time

def intensity_from(lh, la, time_, state, x0, y0, bins=(4, 5, 6, 7),
                   max_goals_step=2):
    """
    Final-score grid of the in-match model from the state (x0, y0) at the
    start of the bins `bins` (the second half: 46-60, 61-75, 76-89 and the
    stoppage bin 90+). lh, la are per-minute rates.
    """
    n = len(lh)
    p = np.zeros((n, GRID, GRID))
    p[np.arange(n), np.minimum(x0, GRID - 1), np.minimum(y0, GRID - 1)] = 1.
    x, y = np.indices((GRID, GRID))
    s_home = state[sm.state_index(x - y)][None]
    s_away = state[sm.state_index(y - x)][None]
    for b in bins:
        _, lo, hi = sm.BINS[b]
        lumped = b in sm.LUMPED
        for _ in range(1 if lumped else hi - lo + 1):
            rh = lh[:, None, None] * np.exp(time_[b] + s_home)
            ra = la[:, None, None] * np.exp(time_[b] + s_away)
            cap = max_goals_step if lumped else 1
            ph = [np.exp(-rh)]
            pa = [np.exp(-ra)]
            ph.append(rh * ph[0])
            pa.append(ra * pa[0])
            if cap == 2:
                ph.append(np.maximum(1 - ph[0] - ph[1], 0))
                pa.append(np.maximum(1 - pa[0] - pa[1], 0))
            else:
                ph[1] = 1 - ph[0]
                pa[1] = 1 - pa[0]
            new = np.zeros_like(p)
            for kx in range(cap + 1):
                for ky in range(cap + 1):
                    w = p * ph[kx] * pa[ky]
                    new[:, kx:, ky:] += w[:, :GRID - kx, :GRID - ky]
            p = new
    return sm.normalise(p)


def halves_from(lh1, la1, half2, state, x0, y0):
    """final-score grid of M7 given the half-time score: second-half rates
    lh1 * exp(half2 + state[half-time difference])"""
    d = x0 - y0
    h2 = sm.pois_pmf(lh1 * np.exp(half2 + state[sm.state_index(d)]))
    a2 = sm.pois_pmf(la1 * np.exp(half2 + state[sm.state_index(-d)]))
    j2 = h2[:, :, None] * a2[:, None, :]
    n = len(lh1)
    p = np.zeros((n, GRID, GRID))
    # shift each match by its half-time score
    for x in np.unique(x0):
        for y in np.unique(y0):
            ix = np.where((x0 == x) & (y0 == y))[0]
            if len(ix):
                p[ix, x:, y:] = j2[ix][:, :GRID - x, :GRID - y]
    return sm.normalise(p)


def outcome_table(p, hg, ag):
    """P(home), P(draw), P(away) of grids and the observed outcome index"""
    o = sm.outcome_probs(p)
    res = np.where(hg > ag, 0, np.where(hg == ag, 1, 2))
    return o, res


# ------------------------------------------------------ study drivers

SHAPES = ["Poisson", "Dixon-Coles", "Draw inflation", "Clayton", "M8"]
INPUT_SETS = {"1x2": ("1x2",), "1x2+ou": ("1x2", "ou"),
              "1x2+ou+ah": ("1x2", "ou", "ah")}


def event_probabilities(g):
    """probabilities of the events used in the reliability charts"""
    i, j = np.indices((GRID, GRID))
    ev = {"btts": (i > 0) & (j > 0), "ou1.5": i + j > 1.5,
          "ou2.5": i + j > 2.5, "ou3.5": i + j > 3.5, "home>0.5": i > .5,
          "away>0.5": j > .5, "draw": i == j,
          "0-0": (i == 0) & (j == 0), "1-1": (i == 1) & (j == 1),
          "2-2": (i == 2) & (j == 2), "3-3+": (i == j) & (i >= 3)}
    return {k: g[:, m].sum(1) for k, m in ev.items()}


def observed_events(hg, ag):
    return {"btts": (hg > 0) & (ag > 0), "ou1.5": hg + ag > 1.5,
            "ou2.5": hg + ag > 2.5, "ou3.5": hg + ag > 3.5,
            "home>0.5": hg > .5, "away>0.5": ag > .5, "draw": hg == ag,
            "0-0": (hg == 0) & (ag == 0), "1-1": (hg == 1) & (ag == 1),
            "2-2": (hg == 2) & (ag == 2), "3-3+": (hg == ag) & (hg >= 3)}


def calibration_study(o, est, cop_theta, n=20000, first_season=2015, seed=0,
                      margin=shin, verbose=True):
    """
    Market-calibrated shapes scored on the quantities that are not inputs.
    A random sample of `n` matches of the seasons >= first_season (after
    the soccerbot period of the shape estimates) with 1X2, over/under and
    handicap odds. Returns dict(sample, per_match {(inputs, shape): group
    losses}, events {(inputs, shape): probabilities}, kl, rates).
    """
    s = o[(o.season >= first_season) & o.ou_over.notna() &
          o.ah_line.notna()]
    s = s.sample(min(n, len(s)), random_state=seed).reset_index(drop=True)
    fns = shape_functions(est, cop_theta)
    hg, ag = s.hg.values.astype(int), s.ag.values.astype(int)
    out = dict(sample=s[["league", "season", "hg", "ag", "ou_src",
                         "ah_src"]], per_match={}, events={}, kl={},
               rates={}, observed=observed_events(hg, ag))
    t0 = time.time()
    for iname, use in INPUT_SETS.items():
        tg = targets_from_odds(s, use, margin)
        for shape in SHAPES:
            c = calibrate(fns[shape], tg)
            g = c["grid"]
            out["per_match"][(iname, shape)] = group_losses(
                derived_metrics(g, hg, ag))
            out["events"][(iname, shape)] = event_probabilities(g)
            out["kl"][(iname, shape)] = {k: float(np.nanmean(v))
                                         for k, v in c["kl"].items()}
            out["rates"][(iname, shape)] = (c["lh"], c["la"])
            if verbose:
                print(iname, shape, "%.0fs" % (time.time() - t0),
                      flush=True)
    return out


def halftime_study(o, est, cop_theta, n=20000, first_season=2015, seed=0,
                   margin=shin, verbose=True):
    """
    Final result given the half-time score. Pre-game rates are calibrated
    to the de-margined 1X2 and over/under 2.5; then four ways to continue
    the match from half time:

        'halves, no state'   independent halves (the second half has its
                             share of the goals), no score-state factors
        'M7'                 second-half rates times the half-time state
        'M8 time bins'       per-minute intensity by period, no state
        'M8'                 per-minute intensity by period and goal
                             difference (stage 1 estimates)
    """
    s = o[(o.season >= first_season) & o.ou_over.notna() &
          o.hg_ht.notna() & o.ag_ht.notna()]
    s = s[(s.hg_ht <= s.hg) & (s.ag_ht <= s.ag)]
    s = s.sample(min(n, len(s)), random_state=seed).reset_index(drop=True)
    hg, ag = s.hg.values.astype(int), s.ag.values.astype(int)
    x0, y0 = s.hg_ht.values.astype(int), s.ag_ht.values.astype(int)
    time_, st8 = est["intensity"]["time"], est["intensity"]["state"]
    half2, st7 = est["halves"]["half2"], est["halves"]["state"]
    zero = np.zeros_like(st7)
    tg = targets_from_odds(s, ("1x2", "ou"), margin)
    fn_h = lambda st: (lambda a, b: sm.grid_halves(a / 2, b / 2, half2, st))
    fn_m = lambda st: Interpolated(lambda a, b: sm.grid_intensity(
        a / 90, b / 90, time_, st))
    out = dict(sample=s[["league", "season", "hg", "ag", "hg_ht",
                         "ag_ht"]], pred={}, rates={})
    t0 = time.time()
    for name, fn, cont in (
            ("halves, no state", fn_h(zero),
             lambda lh, la: halves_from(lh / 2, la / 2, half2, zero, x0, y0)),
            ("M7", fn_h(st7),
             lambda lh, la: halves_from(lh / 2, la / 2, half2, st7, x0, y0)),
            ("M8 time bins", fn_m(zero),
             lambda lh, la: intensity_from(lh / 90, la / 90, time_, zero,
                                           x0, y0)),
            ("M8", fn_m(st8),
             lambda lh, la: intensity_from(lh / 90, la / 90, time_, st8,
                                           x0, y0))):
        c = calibrate(fn, tg)
        g = cont(c["lh"], c["la"])
        out["pred"][name] = sm.outcome_probs(g)
        out["rates"][name] = (c["lh"], c["la"])
        if verbose:
            print(name, "%.0fs" % (time.time() - t0), flush=True)
    return out


def information_test(h, res, o, valid_last=2017, margin=shin, n_boot=1000):
    """
    Does a results-only model add to the closing market? On the matches of
    the walk-forward (seasons 2015 - 2021) that have Pinnacle closing 1X2
    odds, with the geometric blend of market and model fitted on the
    validation seasons (<= valid_last) and scored on the later ones.
    Models: M0, M6 and M10 (see score_models). Returns a dict of tables.
    """
    idx = res["index"]
    d = join_odds(h.loc[idx], o)
    d.index = idx
    keep = d.o1.notna().values
    out = {"n": {}}
    grids = {k: v[keep].astype(float) for k, v in res["grids"].items()}
    d = d[keep]
    season = d.season.values
    valid, test = season <= valid_last, season > valid_last
    hg, ag = d.hg.values.astype(int), d.ag.values.astype(int)
    res1 = np.where(hg > ag, 0, np.where(hg == ag, 1, 2))
    rows, blends, boots = [], {}, {}
    mkt = {"Shin": margin(d[["o1", "ox", "o2"]].values),
           "power": power_method(d[["o1", "ox", "o2"]].values),
           "proportional": proportional(d[["o1", "ox", "o2"]].values)}
    n = len(d)

    def ll(p, mask):
        return -np.log(np.clip(p[np.arange(n), res1][mask], 1e-12, 1))

    def rps(p, mask):
        c = np.cumsum(p, 1)[:, :2]
        ob = np.cumsum(np.eye(3)[res1], 1)[:, :2]
        return (((c - ob) ** 2).sum(1) / 2)[mask]

    for dm, pm in mkt.items():
        rows.append(dict(source="market (%s)" % dm, ll=ll(pm, test).mean(),
                         rps=rps(pm, test).mean()))
    pm = mkt["Shin"]
    store = {"market": pm}
    for mname in ("M0", "M6", "M10"):
        pq = sm.outcome_probs(grids[mname])
        store[mname] = pq
        rows.append(dict(source="model " + mname, ll=ll(pq, test).mean(),
                         rps=rps(pq, test).mean()))
        b = fit_blend(pm[valid], pq[valid], res1[valid])
        blends[mname] = b
        pb = apply_blend(pm, pq, b["a"], b["b"])
        store["blend " + mname] = pb
        rows.append(dict(source="blend market + " + mname,
                         ll=ll(pb, test).mean(), rps=rps(pb, test).mean()))
    tab = pd.DataFrame(rows).set_index("source")
    # paired bootstrap: blend and model against the market (negative =
    # better than the market)
    for k in ("M0", "M6", "M10"):
        for what, p in (("model " + k, store[k]),
                        ("blend " + k, store["blend " + k])):
            boots[what] = bootstrap_mean_diff(ll(p, test), ll(pm, test),
                                              n_boot)
    out.update(table=tab, blends=pd.DataFrame(blends).T,
               bootstrap=pd.DataFrame(boots, index=["diff", "lo", "hi"]).T,
               n_valid=int(valid.sum()), n_test=int(test.sum()),
               seasons=(int(season.min()), valid_last, int(season.max())))
    # reliability of the 1X2 market and the blend on the test seasons
    out["draw_rate"] = dict(
        observed=float((res1 == 1)[test].mean()),
        market=float(pm[test, 1].mean()),
        M6=float(store["M6"][test, 1].mean()),
        M10=float(store["M10"][test, 1].mean()))
    # over / under 2.5
    ou = d.ou_over.notna().values & d.ou_under.notna().values
    pov = margin(d[["ou_over", "ou_under"]].fillna(2.).values)[:, 0]
    y = (hg + ag > 2.5).astype(int)
    rows, blends, boots = [], {}, {}
    ou_tabs = {}
    for label, vmask, tmask in (
            ("validation 2015-17 (average odds), test 2018-21",
             (season <= valid_last) & ou, (season > valid_last) & ou),
            ("validation 2015-18 (average odds), test 2019-21 (Pinnacle closing)",
             (season <= 2018) & ou, (season >= 2019) & ou)):
        rows, blends, boots = [], {}, {}
        yy = y

        def lb(p, mask):
            q = np.clip(p[mask], 1e-12, 1 - 1e-12)
            return -np.where(yy[mask] == 1, np.log(q), np.log(1 - q))

        rows.append(dict(source="market", ll=lb(pov, tmask).mean()))
        for mname in ("M0", "M6", "M10"):
            q = sm.total_over(grids[mname], 2.5)
            rows.append(dict(source="model " + mname,
                             ll=lb(q, tmask).mean()))
            mk2 = np.stack([pov, 1 - pov], 1)
            mq2 = np.stack([q, 1 - q], 1)
            b = fit_blend(mk2[vmask], mq2[vmask], 1 - y[vmask])
            blends[mname] = b
            pb = apply_blend(mk2, mq2, b["a"], b["b"])[:, 0]
            rows.append(dict(source="blend market + " + mname,
                             ll=lb(pb, tmask).mean()))
            boots["model " + mname] = bootstrap_mean_diff(
                lb(q, tmask), lb(pov, tmask), n_boot)
            boots["blend " + mname] = bootstrap_mean_diff(
                lb(pb, tmask), lb(pov, tmask), n_boot)
        ou_tabs[label] = dict(
            table=pd.DataFrame(rows).set_index("source"),
            blends=pd.DataFrame(blends).T,
            bootstrap=pd.DataFrame(boots, index=["diff", "lo", "hi"]).T,
            n_valid=int(vmask.sum()), n_test=int(tmask.sum()))
    out["ou25"] = ou_tabs
    out["store"] = dict(p=store, outcome=res1, season=season, hg=hg, ag=ag,
                        margins=mkt)
    return out


def market_main(cache=None, force=False, verbose=True):
    """
    Runs the odds study (about 30 minutes, 20 of them the walk-forward of
    the results-only models on the 21 leagues with closing Pinnacle odds)
    or loads it from the cache; returns dict(odds, information,
    calibration, halftime, n). Needs the cache of score_models.main() for
    the shape estimates and of score_models.copula_main() for the copula.
    """
    import pickle
    base = cache or sm.cache_path()
    path = base + ".market"
    if not force and os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    r = sm.main(cache=cache)
    cp = sm.copula_main(cache=cache)
    theta = float(cp["estimates"].loc["Clayton", "theta"])
    o = load_odds()
    wf_path = base + ".market_wf"
    if os.path.exists(wf_path) and not force:
        with open(wf_path, "rb") as fh:
            h, res = pickle.load(fh)
    else:
        h = history_table(sorted(o.league.unique()))
        res = sm.run_walk_forward(
            h, None, None, dict(ridge=r["hyper"]["ridge"],
                                r=r["hyper"]["r"], sigma=r["hyper"]["sigma"]),
            seasons=range(2015, 2022), models=("M0", "M6", "M10"),
            verbose=False)
        with open(wf_path, "wb") as fh:
            pickle.dump((h, res), fh)
    out = dict(
        odds=dict(n=len(o), leagues=int(o.league.nunique()),
                  seasons=(int(o.season.min()), int(o.season.max())),
                  by_season=o.groupby("season").size().to_dict(),
                  ou_src=o.ou_src.value_counts().to_dict(),
                  ah_src=o.ah_src.value_counts().to_dict(),
                  ht_share=float(o.hg_ht.notna().mean())),
        information=information_test(h, res, o),
        calibration=calibration_study(o, r["estimates"], theta,
                                      verbose=verbose),
        halftime=halftime_study(o, r["estimates"], theta, verbose=verbose))
    with open(path, "wb") as fh:
        pickle.dump(out, fh)
    return out

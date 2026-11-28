"""
Hourly counts with a dynamic intensity: a grid of models fitted to simulated
bursty data. Synthetic data only.

Two choices are crossed:

  the dynamics of the intensity lambda_h
    M0  constant
    M1  seasonal: one level per hour of the day and day type (weekday /
        weekend), no memory
    M2  M1 + INGARCH: log lambda_h = s_h + a log(1 + n_{h-1})
                                      + b (log lambda_{h-1} - s_{h-1})
        (func.Ingarch)
    M3  M1 + Hawkes: the hourly counts of a self-exciting process with an
        exponential kernel, mu_h + alpha c(beta) S_h (func.HawkesBinned)

  the distribution of the count given lambda_h
    Poisson, or negative binomial with shape r (variance m + m^2 / r), r
    estimated by profiling the likelihood.

The question is how much of the over-dispersion of the counts is explained
by the dynamics (between hours) and how much is left for the negative
binomial (inside an hour). Two data sets:

  A. bursty: event times from a Hawkes process (seasonal baseline,
     alpha / beta = 0.5, bursts of about one hour), counted per hour. The
     dispersion 1 / r of the negative binomial should shrink from M0 to
     M1 to the dynamic models.
  B. control: independent negative binomial counts around the same seasonal
     level, with no memory. The dispersion stays at its true value in every
     model that has a seasonal level, whatever the dynamics.

For data set A the continuous Hawkes (func.Hawkes) is also fitted on the
event times, against the inhomogeneous Poisson process of the same
baseline: a log-likelihood of times, not comparable with the counts above.

Last, the distribution of the count that remains until the end of the
period, given the state at a cut-off, by simulating paths forward
(simulate_ingarch, simulate_hawkes): the static models give a narrower
distribution than the dynamic ones after a burst.

    python docs/studies/counts/count_models.py
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
import maxlike
from maxlike.func import (Take, Scalar, Sum, Ingarch, Hawkes, HawkesBinned,
                          simulate_hawkes, simulate_ingarch)

TRUTH = {"alpha": 0.5, "beta": 1.0, "r": 4.0}


def season_cells(n_hours):
    """cell of each hour: hour of the day, +24 on weekends (day 0 = Monday)"""
    h = np.arange(n_hours)
    return (h % 24) + 24 * ((h // 24) % 7 >= 5)


def baseline(n_hours, level=0.7):
    """log of the baseline intensity per hour: a day / night cycle, weekends
    shifted later and a little busier"""
    h = np.arange(n_hours)
    hour, weekend = h % 24, (h // 24) % 7 >= 5
    phase = 2 * np.pi * (hour - 15 - 2 * weekend) / 24
    return level + 0.8 * np.cos(phase) + 0.2 * weekend


def simulate(n_weeks=8, seed=0):
    """
    Returns the two data sets and the truth: event times and hourly counts of
    a Hawkes process (A), and negative binomial counts around the same
    baseline (B).
    """
    rng = np.random.default_rng(seed)
    T = 168 * n_weeks
    s = baseline(T)
    alpha, beta = TRUTH["alpha"], TRUTH["beta"]
    times, _ = simulate_hawkes(np.exp(s), alpha, beta, rng=rng)
    counts_a = np.histogram(times, np.arange(T + 1))[0]
    # B: same average level as A in every hour (mean = mu / (1 - alpha / beta))
    mean_b = np.exp(s) / (1 - alpha / beta)
    r = TRUTH["r"]
    counts_b = rng.poisson(rng.gamma(r, mean_b / r))
    return {"T": T, "times": times, "A": counts_a, "B": counts_b,
            "season": s}


# ------------------------------------------------------------------ fits

def seasonal(T, cells=None):
    """s_h: one parameter per cell of season_cells"""
    f = Sum(1)
    f.add(Take(season_cells(T) if cells is None else cells), 0, 0)
    return f


def scalar(k):
    f = Sum(1)
    f.add(Scalar(), k, [])
    return f


def fit_counts(counts, kind, r=None):
    """
    Fits one cell of the grid to hourly counts. r=None: Poisson, otherwise a
    negative binomial with shape r. Returns the fitted MaxLike object.
    """
    T = len(counts)
    if r is None:
        mle = maxlike.Poisson()
    else:
        mle = maxlike.NegativeBinomial(scale=r)
    mean0 = np.log(max(counts.mean(), 0.1))
    if kind == "M0":
        model = Sum(1)
        model.add(Take(np.zeros(T, dtype=int)), 0, 0)
        params = [("level", np.full(1, mean0))]
    else:
        # the seasonal start comes from the level of every cell
        cells = season_cells(T)
        s0 = np.array([np.log(max(counts[cells == c].mean(), 0.1))
                       for c in range(48)])
        if kind == "M1":
            model = seasonal(T)
            params = [("season", s0)]
        elif kind == "M2":
            model = seasonal(T)
            model.add(Ingarch(counts), [1, 2], 0)
            params = [("season", s0), ("a", 0.05), ("b", 0.3)]
        elif kind == "M3":
            # log of the baseline per hour, then (log alpha, log beta)
            model = HawkesBinned(counts) @ [seasonal(T), scalar(1),
                                            scalar(2)]
            params = [("season", s0 - np.log(2)), ("log_alpha", np.log(.3)),
                      ("log_beta", np.log(1.0))]
        else:
            raise ValueError(kind)
    mle.model = model
    for name, value in params:
        mle.add_param(value, name=name)
    mle.fit(N=np.ones(T), X=np.asarray(counts, dtype=float), max_steps=60)
    return mle


def log_likelihood(mle, counts, r=None):
    """log-likelihood of the counts under the fitted model"""
    y = mle.model(mle.params)
    m = np.exp(np.asarray(getattr(y, "values", y), dtype=float))
    x = np.asarray(counts, dtype=float)
    if r is None:
        return float((x * np.log(m) - m - gammaln(x + 1)).sum())
    return float((gammaln(x + r) - gammaln(r) - gammaln(x + 1) +
                  r * np.log(r / (r + m)) + x * np.log(m / (r + m))).sum())


def n_free(mle):
    return int(sum(p.count() for p in mle.params))


def fit_grid_cell(counts, kind):
    """
    Poisson and negative binomial fits of one dynamic model: (log-likelihood,
    AIC, parameters) of each, and the shape r of the negative binomial by
    profile likelihood.
    """
    pois = fit_counts(counts, kind)
    ll_p = log_likelihood(pois, counts)

    def neg(log_r):
        r = np.exp(log_r)
        return -log_likelihood(fit_counts(counts, kind, r), counts, r)

    res = minimize_scalar(neg, bounds=(np.log(0.05), np.log(1e4)),
                          method="bounded", options={"xatol": 1e-3})
    r = float(np.exp(res.x))
    nb = fit_counts(counts, kind, r)
    ll_n = log_likelihood(nb, counts, r)
    k = n_free(pois)
    return {"pois": pois, "nb": nb, "r": r, "ll_pois": ll_p, "ll_nb": ll_n,
            "aic_pois": 2 * k - 2 * ll_p, "aic_nb": 2 * (k + 1) - 2 * ll_n,
            "k": k}


def dynamics(mle, kind):
    """the dynamic parameters of a fit, for printing"""
    p = [np.ma.getdata(q) for q in mle.get_params()]
    if kind == "M2":
        return "a=%.3f b=%.3f (a+b=%.3f)" % (p[1], p[2], p[1] + p[2])
    if kind == "M3":
        al, be = np.exp(float(p[1])), np.exp(float(p[2]))
        return "alpha=%.3f beta=%.3f (alpha/beta=%.3f)" % (al, be, al / be)
    return ""


def report(name, counts):
    n = len(counts)
    print("\n" + "=" * 78)
    print("%s: %d hours, %d events, mean %.2f, variance / mean %.2f" % (
        name, n, counts.sum(), counts.mean(), counts.var() / counts.mean()))
    print("%-4s %3s | %10s %9s | %10s %9s %7s %8s" % (
        "", "k", "ll Poisson", "AIC", "ll NB", "AIC", "r", "1 / r"))
    out = {}
    for kind in ("M0", "M1", "M2", "M3"):
        c = fit_grid_cell(counts, kind)
        out[kind] = c
        print("%-4s %3d | %10.1f %9.1f | %10.1f %9.1f %7.2f %8.3f  %s" % (
            kind, c["k"], c["ll_pois"], c["aic_pois"], c["ll_nb"],
            c["aic_nb"], c["r"], 1 / c["r"], dynamics(c["pois"], kind)))
    return out


# ----------------------------------------------------- continuous Hawkes

def fit_event_times(times, T, cells=None):
    """
    Inhomogeneous Poisson process (closed form) and the exponential-kernel
    Hawkes process on the event times: log-likelihoods and the Hawkes
    parameters.
    """
    cells = season_cells(T) if cells is None else cells
    n_cell = np.bincount(cells[np.minimum(times.astype(int), T - 1)],
                         minlength=48)
    exposure = np.bincount(cells, minlength=48)        # hours per cell
    # sum_i log mu(t_i) - integral of mu, at the maximum mu_c = n_c / hours_c
    ll_pp = float((n_cell * np.log(n_cell / exposure)).sum() - n_cell.sum())
    mle = maxlike.LogLikelihood()
    mle.model = Hawkes(times, T) @ [seasonal(T, cells), scalar(1),
                                    scalar(2)]
    mle.add_param(np.log(n_cell / exposure) - np.log(2), name="season")
    mle.add_param(np.log(0.3), name="log_alpha")
    mle.add_param(np.log(1.5), name="log_beta")
    mle.fit(N=np.ones(T), max_steps=80)
    ll_h = float(mle.g(mle.params)) * T      # g is the mean over N
    p = [np.ma.getdata(q) for q in mle.get_params()]
    return {"mle": mle, "ll_pp": ll_pp, "ll_hawkes": ll_h,
            "alpha": float(np.exp(p[1])), "beta": float(np.exp(p[2])),
            "se": mle.std_error()}


# ------------------------------------- remaining count by simulation

def fit_forecasters(data, fit_hours):
    """
    The three forecasters, fitted on the first fit_hours hours: M1 with a
    negative binomial, M2 with a negative binomial, and the continuous Hawkes
    on the event times.
    """
    counts = data["A"][:fit_hours]
    cells = season_cells(data["T"])
    m1 = fit_grid_cell(counts, "M1")
    m2 = fit_grid_cell(counts, "M2")
    times = data["times"][data["times"] < fit_hours]
    ev = fit_event_times(times, fit_hours, cells=cells[:fit_hours])
    p1 = np.ma.getdata(m1["nb"].get_params()[0])
    season, a, b = [np.ma.getdata(p) for p in m2["nb"].get_params()]
    return {"cells": cells, "s1": p1, "r1": m1["r"],
            "season": season, "a": float(a), "b": float(b), "r2": m2["r"],
            "hawkes": ev,
            "log_mu": np.ma.getdata(ev["mle"].get_params()[0])}


def remaining_count(data, fc, cut, horizon, n_paths, rng):
    """
    Distribution of the number of events in hours [cut, cut + horizon) given
    the data before `cut`, by simulating paths from the state at `cut`:
    {name: array of n_paths totals}.
    """
    sl = slice(cut, cut + horizon)
    cells = fc["cells"][sl]
    out = {}
    # M1 + negative binomial: no memory, independent hours
    mean, r = np.exp(fc["s1"][cells]), fc["r1"]
    out["M1 NB (no memory)"] = rng.poisson(
        rng.gamma(r, mean / r, (n_paths, horizon))).sum(1)
    # M2: INGARCH continued from the state after the last observed hour
    state = Ingarch(data["A"][:cut]).state([fc["a"], fc["b"]])
    c, _ = simulate_ingarch(fc["season"][cells], fc["a"], fc["b"],
                            state=state, n_paths=n_paths, r=fc["r2"],
                            rng=rng)
    out["M2 INGARCH NB"] = c.sum(1)
    # M3: continuous Hawkes continued from the excitation at `cut`
    ev = fc["hawkes"]
    past = data["times"][data["times"] < cut]
    ex = Hawkes(past, cut).excitation([None, np.log(ev["alpha"]),
                                       np.log(ev["beta"])])
    mu = np.exp(fc["log_mu"][cells])
    out["M3 Hawkes (times)"] = np.array([
        len(simulate_hawkes(mu, ev["alpha"], ev["beta"], excitation=ex,
                            edges=np.arange(horizon + 1.), rng=rng)[0])
        for _ in range(n_paths)])
    return out


def report_remaining(data, fit_weeks=5, horizon=24, step=6, n_paths=400,
                     seed=0):
    """
    Fits on the first fit_weeks weeks, then at every `step` hours of the
    rest forecasts the number of events of the next `horizon` hours by
    simulation and scores it against what happened: share of the outcomes
    inside the central 90% interval (0.90 if calibrated), and the mean
    width of that interval.
    """
    rng = np.random.default_rng(seed)
    fit_hours = 168 * fit_weeks
    fc = fit_forecasters(data, fit_hours)
    cover, width = {}, {}
    cuts = range(fit_hours, data["T"] - horizon + 1, step)
    for cut in cuts:
        actual = data["A"][cut:cut + horizon].sum()
        for name, x in remaining_count(data, fc, cut, horizon, n_paths,
                                       rng).items():
            lo, hi = np.percentile(x, [5, 95])
            cover.setdefault(name, []).append(lo <= actual <= hi)
            width.setdefault(name, []).append(hi - lo)
    print("\n" + "=" * 78)
    print("Events in the next %d hours, forecast every %d hours over %d "
          "windows after fitting on %d weeks:" % (
              horizon, step, len(cuts), fit_weeks))
    print("%-22s %22s %18s" % ("", "inside the 90% interval",
                               "mean interval width"))
    for name in cover:
        print("%-22s %22.2f %18.1f" % (name, np.mean(cover[name]),
                                       np.mean(width[name])))
    return {k: (np.mean(cover[k]), np.mean(width[k])) for k in cover}


def main():
    # the line search tries steps that overflow (b > 1 in the INGARCH
    # recursion); they are rejected, the warnings add nothing
    with np.errstate(over="ignore", invalid="ignore"):
        return _main()


def _main():
    data = simulate()
    print("Truth: Hawkes alpha=%.2f beta=%.2f (branching %.2f); control NB "
          "r=%.1f" % (TRUTH["alpha"], TRUTH["beta"],
                      TRUTH["alpha"] / TRUTH["beta"], TRUTH["r"]))
    bursty = report("A. bursty (Hawkes events, hourly counts)", data["A"])
    control = report("B. control (independent NB counts)", data["B"])

    print("\n" + "=" * 78)
    print("Continuous Hawkes on the %d event times of A" % len(data["times"]))
    ev = fit_event_times(data["times"], data["T"])
    print("  log-likelihood: Poisson process %.1f, Hawkes %.1f (two more "
          "parameters: alpha, beta)" % (
              ev["ll_pp"], ev["ll_hawkes"]))
    print("  alpha = %.3f (truth %.2f), beta = %.3f (truth %.2f), "
          "alpha / beta = %.3f (truth %.2f)" % (
              ev["alpha"], TRUTH["alpha"], ev["beta"], TRUTH["beta"],
              ev["alpha"] / ev["beta"], TRUTH["alpha"] / TRUTH["beta"]))
    remaining = report_remaining(data)
    return {"data": data, "bursty": bursty, "control": control,
            "events": ev, "remaining": remaining}


if __name__ == "__main__":
    main()

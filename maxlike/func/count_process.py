"""
Count processes with a dynamic intensity: building blocks for hourly counts
and for event times.

    Ingarch(counts)(a, b)          log-linear Poisson autoregression ("GARCH
                                   for counts"), the dynamic part of log lambda
    Hawkes(times, n_bins)(eta, la, lb)
                                   log-likelihood of event times under an
                                   exponential-kernel Hawkes process
    HawkesBinned(counts)(eta, la, lb)
                                   log of the expected hourly counts of the
                                   same process when only the counts exist

They are meant to be composed with the usual building blocks (Take, Sum,
RandomWalk, ...) that describe the seasonal baseline, and fitted with
maxlike.Poisson / maxlike.NegativeBinomial (Ingarch, HawkesBinned: the model
returns log lambda) or maxlike.LogLikelihood (Hawkes). The simulators at the
end of the module (simulate_ingarch, simulate_hawkes, ...) continue a path
from the last observed state, to get the distribution of "what remains until
the end of the period" by Monte Carlo.

All the derivatives are exact, first and second order, and go through the
recursions. They are checked against finite differences in
tests/derivatives_test.py and tests/count_process_test.py.
"""
import math
import numpy as np
from scipy.signal import lfilter
from ..tensor import Tensor
from .func_base import Func, grad_tensor, hess_tensor


def _ar1(x, coef):
    """r[h] = x[h] + coef * r[h - 1] (r[-1] = 0), along the last axis"""
    return lfilter([1.0], [1.0, -float(coef)], x, axis=-1)


def _shift(x):
    """x[h - 1] along the last axis, zero at h = 0"""
    out = np.zeros_like(x)
    out[..., 1:] = x[..., :-1]
    return out


def _scalar(p):
    return float(np.asarray(p, dtype=float).reshape(-1)[0])


def _map(params, i):
    """diagonal map for a parameter with one value per bin, none for a scalar"""
    return True if np.asarray(params[i]).ndim else None


class _Tabulated(Func):
    """
    Base class of the Funcs below: a subclass defines `kernel(params)`, which
    returns the value (array), the list of the gradients and the dict
    (i, j) -> array of the lower-triangular Hessian blocks, all arrays of the
    shape of the output. A parameter with one value per output entry gets a
    diagonal derivative, a scalar parameter a dense one.
    """

    def kernel(self, params):
        raise NotImplementedError

    def __call__(self, params):
        return Tensor(self.kernel(params)[0])

    def grad(self, params, i):
        g = self.kernel(params)[1][i]
        return grad_tensor(g, params, i, _map(params, i))

    def hess(self, params, i, j):
        h = self.kernel(params)[2].get((i, j))
        if h is None:
            return Tensor(0)
        return hess_tensor(h, params, i, j, _map(params, i), _map(params, j))

    def eval(self, params):
        val, g, h = self.kernel(params)
        n = len(g)
        grad = [grad_tensor(g[i], params, i, _map(params, i))
                for i in range(n)]
        hess = [[Tensor(0) if (i, j) not in h else
                 hess_tensor(h[(i, j)], params, i, j, _map(params, i),
                             _map(params, j))
                 for j in range(i + 1)] for i in range(n)]
        return Tensor(val), grad, hess


class Ingarch(_Tabulated):
    """
    Ingarch(counts)(a, b)[h] = u[h],
        u[h] = a * log(1 + n[h - 1]) + b * u[h - 1],   u[0] = u0

    The dynamic part of a log-linear Poisson autoregression (INGARCH, "GARCH
    for counts", Fokianos and Tjostheim 2011):

        log lambda[h] = s[h] + a * log(1 + n[h - 1])
                             + b * (log lambda[h - 1] - s[h - 1])

    with s the seasonal / exogenous log intensity. Writing u = log lambda - s
    gives the recursion above: u does not depend on s, so the model is the
    sum of s (any Func: Take of hour-of-week effects, RandomWalk level, ...)
    and Ingarch, added in a Sum:

        model = Sum(1)
        model.add(Take(hour_of_week), 0, 0)     # s
        model.add(Ingarch(counts), [1, 2], 0)   # u
        mle = maxlike.Poisson()                 # or NegativeBinomial(scale=r)
        mle.model = model

    n[h - 1] is observed, so u is a known function of (a, b): the likelihood
    is conditional on the first count (u0) and the fit is a plain Newton
    problem. a measures the response to the last count, b the persistence
    of the deviation, a + b < 1 (with b >= 0) the stationarity of the
    log-linear model. b = 0 keeps only the response to the last count and
    a = b = 0 is the static model s.

    Parameters
    ----------
    counts : array, shape (T,) or (S, T)
        Observed counts, time on the last axis. A 2-D array holds S
        independent series (people, platforms) that share (a, b) and u0 and
        each start at u0; give them rows of s with the same shape (Take with
        a 2-D index, or a parameter per series).
    init : float
        u0, the deviation of the first hour (default 0: the first hour is at
        its seasonal level). Ignored when estimate_init is True.
    estimate_init : bool
        Take u0 as a third parameter (scalar, shared by the series).

    The parameters (a, b[, u0]) are scalars. Counts must not be missing: cut
    the series at a gap, or use one row per segment.
    """

    def __init__(self, counts, init=0.0, estimate_init=False):
        counts = np.asarray(counts, dtype=float)
        if counts.ndim not in (1, 2):
            raise ValueError("Ingarch: counts must be 1-D or 2-D")
        if not np.isfinite(counts).all() or (counts < 0).any():
            raise ValueError("Ingarch: counts must be finite and >= 0")
        self.counts = counts
        self.y = np.log1p(counts)
        self.init = float(init)
        self.estimate_init = bool(estimate_init)

    def _u0(self, params):
        return _scalar(params[2]) if self.estimate_init else self.init

    def kernel(self, params):
        a, b = _scalar(params[0]), _scalar(params[1])
        u0 = self._u0(params)
        y = self.y
        ys = _shift(y)
        first = np.zeros_like(y)
        first[..., 0] = 1.0
        # u[h] = a y[h-1] + b u[h-1];  u[0] = u0
        u = _ar1(a * ys + u0 * first, b)
        da = _ar1(ys, b)
        db = _ar1(_shift(u), b)
        grad = [da, db]
        dab = _ar1(_shift(da), b)
        dbb = _ar1(2 * _shift(db), b)
        hess = {(1, 0): dab, (1, 1): dbb}
        if self.estimate_init:
            dc = _ar1(first, b)                  # b ** h
            grad.append(dc)
            hess[(2, 1)] = _ar1(_shift(dc), b)
        return u, grad, hess

    def state(self, params):
        """
        The state after the last observed count, (u_last, n_last), arrays with
        one entry per series: the starting point of simulate_ingarch for
        the hours that follow.
        """
        u = self.kernel(params)[0]
        return u[..., -1], self.counts[..., -1]


class Hawkes(_Tabulated):
    """
    Hawkes(times, n_bins, width)(eta, log_alpha, log_beta) = per-bin score

    Log-likelihood of event times under a Hawkes process with an exponential
    kernel,

        lambda(t) = mu(t) + alpha * sum_{t_i < t} exp(-beta (t - t_i)),

    sum_i log lambda(t_i) - integral of lambda over the window, split into
    n_bins entries (bin h holds the events in [h w, (h + 1) w) and the
    baseline integral of that bin) so that the objective is the sum of the
    entries: use maxlike.LogLikelihood with N = ones(n_bins) (a zero weight
    drops the first bins as a burn-in, since the process starts empty at
    t = 0).

    mu(t) = exp(eta[h]) is piecewise constant on the bins, alpha = exp(log_alpha)
    >= 0 and beta = exp(log_beta) > 0: the log parameters keep the process
    valid, and the branching ratio alpha / beta (expected offspring per
    event) is below 1 when the process is stationary. eta is the output of
    any Func of the seasonal parameters:

        mle = maxlike.LogLikelihood()
        mle.model = Hawkes(times, n_bins) @ [eta_model, la_model, lb_model]

    where each of the three is a Sum (see docs/studies/counts). The cost is
    O(n) in the number of events, through the recursion

        R_i = exp(-beta (t_i - t_{i-1})) (1 + R_{i-1})

    and its derivatives with respect to beta. Both the baseline and the
    excitation of one event only touch their own bin, so the derivative with
    respect to eta is diagonal.

    Parameters
    ----------
    times : array
        Sorted event times in [0, n_bins * width), in the unit of the bins.
    n_bins : int
        Number of bins of the observation window.
    width : float
        Length of a bin (default 1: times and beta in hours).
    """

    def __init__(self, times, n_bins, width=1.0):
        times = np.asarray(times, dtype=float).ravel()
        if times.size and (np.diff(times) < 0).any():
            raise ValueError("Hawkes: times must be sorted")
        end = n_bins * width
        if times.size and (times[0] < 0 or times[-1] >= end):
            raise ValueError("Hawkes: times must lie in [0, n_bins * width)")
        self.times = times
        self.n_bins = int(n_bins)
        self.width = float(width)
        self.bin = np.minimum((times // width).astype(int), n_bins - 1)
        self.tau = end - times               # time left after each event
        self.d = np.diff(times, prepend=times[:1])
        self._memo = (None, None)

    def _recursion(self, beta):
        """R, dR / dbeta and d2R / dbeta2 at each event"""
        if self._memo[0] == beta:
            return self._memo[1]
        n = self.times.size
        R, Q, Q2 = np.zeros(n), np.zeros(n), np.zeros(n)
        r = q = q2 = 0.0
        for i in range(1, n):
            d = self.d[i]
            e = math.exp(-beta * d)
            s = 1.0 + r
            q2 = e * (d * d * s - 2.0 * d * q + q2)
            q = e * (-d * s + q)
            r = e * s
            R[i], Q[i], Q2[i] = r, q, q2
        self._memo = (beta, (R, Q, Q2))
        return R, Q, Q2

    def kernel(self, params):
        n_bins, k = self.n_bins, self.bin
        eta = np.broadcast_to(np.asarray(params[0], dtype=float), (n_bins,))
        alpha, beta = math.exp(_scalar(params[1])), math.exp(_scalar(params[2]))
        R, Q, Q2 = self._recursion(beta)
        mu = np.exp(eta)
        mu_k = mu[k]
        lam = mu_k + alpha * R
        # derivatives of lambda at the events: eta (diagonal), la, lb
        l_la = alpha * R
        l_lb = alpha * beta * Q
        l_lalb = l_lb
        l_lblb = alpha * (beta * Q + beta ** 2 * Q2)
        f_eta = mu_k / lam
        f_la, f_lb = l_la / lam, l_lb / lam
        f = {(0, 0): f_eta - f_eta ** 2,
             (1, 0): -f_eta * f_la, (2, 0): -f_eta * f_lb,
             (1, 1): l_la / lam - f_la ** 2,
             (2, 1): l_lalb / lam - f_la * f_lb,
             (2, 2): l_lblb / lam - f_lb ** 2}
        # compensator of the excitation: alpha * g(beta; tau) per event
        E = np.exp(-beta * self.tau)
        om = -np.expm1(-beta * self.tau)                     # 1 - E
        g = om / beta
        g1 = self.tau * E / beta - om / beta ** 2
        g2 = (-self.tau ** 2 * E / beta - 2 * self.tau * E / beta ** 2
              + 2 * om / beta ** 3)
        c_la = alpha * g
        c_lb = alpha * beta * g1
        c_lblb = alpha * (beta * g1 + beta ** 2 * g2)

        def per_bin(v):
            return np.bincount(k, v, minlength=n_bins)

        w = self.width
        val = per_bin(np.log(lam)) - mu * w - per_bin(alpha * g)
        grad = [per_bin(f_eta) - mu * w,
                per_bin(f_la) - per_bin(c_la),
                per_bin(f_lb) - per_bin(c_lb)]
        hess = {(0, 0): per_bin(f[(0, 0)]) - mu * w,
                (1, 0): per_bin(f[(1, 0)]),
                (2, 0): per_bin(f[(2, 0)]),
                (1, 1): per_bin(f[(1, 1)]) - per_bin(c_la),
                (2, 1): per_bin(f[(2, 1)]) - per_bin(c_lb),
                (2, 2): per_bin(f[(2, 2)]) - per_bin(c_lblb)}
        return val, grad, hess

    def excitation(self, params, t=None):
        """
        alpha * sum_i exp(-beta (t - t_i)) over the events before t (default:
        the end of the window): the excitation part of the intensity, the
        starting state of simulate_hawkes.
        """
        beta = math.exp(_scalar(params[2]))
        t = self.n_bins * self.width if t is None else t
        past = self.times[self.times < t]
        return math.exp(_scalar(params[1])) * np.exp(-beta * (t - past)).sum()


class HawkesBinned(_Tabulated):
    """
    HawkesBinned(counts)(eta, log_alpha, log_beta)[h] = log m[h],

        m[h] = exp(eta[h]) + alpha * c(beta) * S[h],
        S[h] = n[h - 1] + exp(-beta) * S[h - 1],
        c(beta) = ((1 - exp(-beta)) / beta) ** 2

    Expected count of hour h of an exponential-kernel Hawkes process given
    the counts of the earlier hours, when only hourly counts exist: the
    events of hour k are taken as uniform inside the hour, and c(beta) is the
    integral of the kernel over the hour h, averaged over the hour k. It is
    the discrete-time (linear INGARCH) approximation: it leaves out the
    excitation inside the hour itself (offspring of events of the same hour),
    so the counts given the past are over-dispersed with respect to a Poisson
    with mean m. Pair it with a negative binomial (maxlike.NegativeBinomial,
    scale = r) when hours hold bursts, or with a Poisson when the hour is
    short compared with 1 / beta. The continuous Hawkes likelihood (Hawkes)
    needs the event times.

    alpha = exp(log_alpha), beta = exp(log_beta) are in the unit of one bin
    (hours); alpha / beta is the branching ratio of the underlying process.
    eta (log of the baseline per hour) is the output of a seasonal model:

        mle = maxlike.Poisson()
        mle.model = HawkesBinned(counts) @ [eta_model, la_model, lb_model]

    Parameters
    ----------
    counts : array, shape (T,) or (S, T)
        Observed counts, time on the last axis; rows of a 2-D array are
        independent series that share (alpha, beta).
    """

    def __init__(self, counts):
        counts = np.asarray(counts, dtype=float)
        if counts.ndim not in (1, 2):
            raise ValueError("HawkesBinned: counts must be 1-D or 2-D")
        if not np.isfinite(counts).all() or (counts < 0).any():
            raise ValueError("HawkesBinned: counts must be finite and >= 0")
        self.counts = counts

    def kernel(self, params):
        eta = np.broadcast_to(np.asarray(params[0], dtype=float),
                              self.counts.shape)
        alpha, beta = math.exp(_scalar(params[1])), math.exp(_scalar(params[2]))
        E = math.exp(-beta)
        om = -math.expm1(-beta)
        # q = (1 - E) / beta and its two derivatives in beta
        q = om / beta
        q1 = E / beta - om / beta ** 2
        q2 = -E / beta - 2 * E / beta ** 2 + 2 * om / beta ** 3
        c, c1, c2 = q * q, 2 * q * q1, 2 * q1 * q1 + 2 * q * q2
        S = _ar1(_shift(self.counts), E)
        S1 = _ar1(-E * _shift(S), E)                  # dS / dbeta
        S2 = _ar1(E * (_shift(S) - 2 * _shift(S1)), E)
        mu = np.exp(eta)
        m = mu + alpha * c * S
        m_la = alpha * c * S
        m_b = alpha * (c1 * S + c * S1)               # d m / d beta
        m_bb = alpha * (c2 * S + 2 * c1 * S1 + c * S2)
        m_lb = beta * m_b
        m_lblb = beta * m_b + beta ** 2 * m_bb
        m_lalb = m_lb
        f_eta, f_la, f_lb = mu / m, m_la / m, m_lb / m
        grad = [f_eta, f_la, f_lb]
        hess = {(0, 0): f_eta - f_eta ** 2,
                (1, 0): -f_eta * f_la, (2, 0): -f_eta * f_lb,
                (1, 1): m_la / m - f_la ** 2,
                (2, 1): m_lalb / m - f_la * f_lb,
                (2, 2): m_lblb / m - f_lb ** 2}
        return np.log(m), grad, hess


def branching_ratio(log_alpha, log_beta):
    """alpha / beta, the expected number of offspring of an event (< 1:
    stationary)"""
    return math.exp(log_alpha - log_beta)


def _draw(mean, r, rng):
    """Poisson counts, or negative binomial with shape r (variance m + m^2/r)"""
    if r is None:
        return rng.poisson(mean)
    return rng.poisson(rng.gamma(r, mean / r))


def simulate_ingarch(s, a, b, state=None, u0=0.0, n_paths=1, r=None,
                     rng=None):
    """
    Simulates n_paths paths of the INGARCH model of Ingarch:

        log lambda[h] = s[h] + u[h],  u[h] = a log(1 + n[h - 1]) + b u[h - 1]

    for the hours of s, a length-T array of seasonal log intensities (or any
    array broadcastable to (n_paths, T)). With state = (u_last, n_last), the
    deviation and the count of the hour just before s[0] (Ingarch.state),
    the paths continue from there; without it u[0] = u0. The counts are
    Poisson, or negative binomial with shape r (variance m + m^2 / r).

    Returns (counts, log_lambda), both of shape (n_paths, T). The remaining
    count until the end of a period is counts.sum(1) added to what has been
    observed.
    """
    rng = np.random.default_rng(rng)
    s = np.broadcast_to(np.asarray(s, dtype=float),
                        (n_paths, np.shape(s)[-1]))
    T = s.shape[1]
    counts = np.zeros((n_paths, T))
    loglam = np.zeros((n_paths, T))
    if state is None:
        u = np.full(n_paths, float(u0))
    else:
        u_last, n_last = (np.broadcast_to(np.asarray(v, dtype=float),
                                          (n_paths,)) for v in state)
        u = a * np.log1p(n_last) + b * u_last
    for h in range(T):
        loglam[:, h] = s[:, h] + u
        counts[:, h] = _draw(np.exp(loglam[:, h]), r, rng)
        u = a * np.log1p(counts[:, h]) + b * u
    return counts, loglam


def simulate_hawkes(mu, alpha, beta, excitation=0.0, edges=None, rng=None):
    """
    Simulates one path of the Hawkes process of Hawkes by Ogata's thinning.

    mu : array
        Baseline intensity of each bin (not its log), piecewise constant.
    alpha, beta : float
        Jump and decay rate of the exponential kernel.
    excitation : float
        Excitation part of the intensity at the start (Hawkes.excitation, or
        hawkes_excitation), to continue a path from observed events.
    edges : array, length len(mu) + 1
        Bin edges, increasing (default 0, 1, 2, ...).

    Returns (event times, excitation at the end of the last bin). Between
    events the intensity is mu[bin] + the decaying excitation, so the
    bound mu[bin] + excitation at the last event or bin edge holds until
    the next one.
    """
    rng = np.random.default_rng(rng)
    mu = np.asarray(mu, dtype=float)
    edges = np.arange(len(mu) + 1, dtype=float) if edges is None \
        else np.asarray(edges, dtype=float)
    if len(edges) != len(mu) + 1:
        raise ValueError("edges must have len(mu) + 1 entries")
    times = []
    t, ex = edges[0], float(excitation)
    for k in range(len(mu)):
        end = edges[k + 1]
        while True:
            bound = mu[k] + ex
            dt = rng.exponential(1.0 / bound) if bound > 0 else np.inf
            if t + dt >= end:
                ex *= math.exp(-beta * (end - t))
                t = end
                break
            t += dt
            ex *= math.exp(-beta * dt)
            if rng.random() * bound < mu[k] + ex:
                times.append(t)
                ex += alpha
    return np.array(times), ex


def simulate_hawkes_counts(mu, alpha, beta, excitation=0.0, edges=None,
                           n_paths=1, rng=None):
    """
    Counts per bin of n_paths paths of simulate_hawkes, shape (n_paths,
    len(mu)); sum over axis 1 for the number of events until the end.
    """
    rng = np.random.default_rng(rng)
    mu = np.asarray(mu, dtype=float)
    edges = np.arange(len(mu) + 1, dtype=float) if edges is None \
        else np.asarray(edges, dtype=float)
    out = np.zeros((n_paths, len(mu)), dtype=int)
    for p in range(n_paths):
        times, _ = simulate_hawkes(mu, alpha, beta, excitation, edges, rng)
        out[p] = np.histogram(times, edges)[0]
    return out

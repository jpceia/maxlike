"""
Joint distributions of the two goal counts of a football match, one score
(x, y) per observation, as log-likelihood terms.

Each Func takes three parameters (per observation, or a scalar for the
shape) and returns the log probability of the observed score:

    f(a, b, c)[o] = log P(x[o], y[o] | a[o], b[o], c)

with a = log of the home rate and b = log of the away rate. They are meant
to be composed with the linear predictors of the two rates, and fitted with
the LogLikelihood score:

    mle = maxlike.LogLikelihood()
    mle.model = DixonColes(x, y) @ [home_predictor, away_predictor, rho]
    mle.fit(N=np.ones(n))

The derivatives are exact and elementwise in the observations (diagonal
tensors), so the sparse structure of the Take-based predictors is kept.
"""
import numpy as np
from scipy.special import gammaln
from ..tensor import Tensor
from .func_base import Func, grad_tensor, hess_tensor

# number of terms of the sums over the diagonal / the common shock
DIAGONAL_TERMS = 24


def _log_pois(k, log_mu):
    """log pmf of a Poisson with mean exp(log_mu) at k (k may be an array)"""
    return k * log_mu - np.exp(log_mu) - gammaln(k + 1)


class ScoreFunc(Func):
    """
    Base class of the score log-likelihoods: f(a, b, c)[o] = log P(x[o],
    y[o]), where P is a joint distribution of two counts. A subclass
    defines `kernel(a, b, c)`, which returns the value, the gradient (3
    arrays) and the lower triangle of the Hessian (dict (i, j) -> array,
    j <= i) in the three arguments, all of the shape of the observations.

    Parameters
    ----------
    x, y : int arrays
        Observed goals of the home and the away team.
    """

    def __init__(self, x, y):
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)

    def kernel(self, a, b, c):
        raise NotImplementedError

    def _eval(self, params):
        a, b, c = (np.asarray(p, dtype=float) for p in params)
        shape = np.broadcast(a, b, c, self.x).shape
        a, b, c = (np.broadcast_to(v, shape) for v in (a, b, c))
        return self.kernel(a, b, c)

    @staticmethod
    def _map(params, i):
        return True if np.asarray(params[i]).ndim else None

    def __call__(self, params):
        return Tensor(self._eval(params)[0])

    def grad(self, params, i):
        g = self._eval(params)[1][i]
        return grad_tensor(g, params, i, self._map(params, i))

    def hess(self, params, i, j):
        h = self._eval(params)[2][(i, j)]
        return hess_tensor(h, params, i, j, self._map(params, i),
                           self._map(params, j))

    def eval(self, params):
        val, g, h = self._eval(params)
        grad = [grad_tensor(g[i], params, i, self._map(params, i))
                for i in range(3)]
        hess = [[hess_tensor(h[(i, j)], params, i, j, self._map(params, i),
                             self._map(params, j)) for j in range(i + 1)]
                for i in range(3)]
        return Tensor(val), grad, hess


def _log_derivatives(p, dp, d2p):
    """
    log p and its derivatives from p and its partial derivatives: dp is a
    list of 3 arrays, d2p a dict (i, j) -> array, j <= i
    """
    g = [d / p for d in dp]
    h = {(i, j): d2p[(i, j)] / p - g[i] * g[j] for (i, j) in d2p}
    return np.log(p), g, h


class DiagonalInflatedPoisson(ScoreFunc):
    """
    DiagonalInflatedPoisson(x, y)(a, b, delta) = log P(x, y), with

        P(x, y) = Pois(x; e^a) Pois(y; e^b) e^(delta [x = y]) / Z,
        Z = 1 + (e^delta - 1) S,   S = sum_k Pois(k; e^a) Pois(k; e^b)

    Two independent Poisson counts whose draws are inflated by the odds
    factor e^delta (delta = 0 is the independent Poisson; delta > 0 gives
    more draws, delta < 0 fewer), normalised exactly. Uses
    d/da Pois(k; e^a) = (k - e^a) Pois(k; e^a). The sum over the diagonal
    stops at DIAGONAL_TERMS goals.
    """

    def kernel(self, a, b, delta):
        x, y = self.x, self.y
        k = np.arange(DIAGONAL_TERMS)
        l1, l2 = np.exp(a), np.exp(b)
        w = np.exp(_log_pois(k, a[:, None]) + _log_pois(k, b[:, None]))
        d1 = k - l1[:, None]
        d2 = k - l2[:, None]
        S = w.sum(1)
        S1, S2 = (w * d1).sum(1), (w * d2).sum(1)
        S11 = (w * (d1 ** 2 - l1[:, None])).sum(1)
        S22 = (w * (d2 ** 2 - l2[:, None])).sum(1)
        S12 = (w * d1 * d2).sum(1)
        e = np.exp(delta)
        Z = 1 + (e - 1) * S
        # derivatives of Z in (a, b, delta)
        Zg = [(e - 1) * S1, (e - 1) * S2, e * S]
        Zh = {(0, 0): (e - 1) * S11, (1, 0): (e - 1) * S12,
              (1, 1): (e - 1) * S22, (2, 0): e * S1, (2, 1): e * S2,
              (2, 2): e * S}
        u = [z / Z for z in Zg]
        uh = {ij: Zh[ij] / Z - u[ij[0]] * u[ij[1]] for ij in Zh}
        diag = (x == y).astype(float)
        val = _log_pois(x, a) + _log_pois(y, b) + delta * diag - np.log(Z)
        zero = np.zeros_like(a)
        grad = [x - l1 - u[0], y - l2 - u[1], diag - u[2]]
        hess = {(0, 0): -l1 - uh[(0, 0)], (1, 0): -uh[(1, 0)],
                (1, 1): -l2 - uh[(1, 1)], (2, 0): -uh[(2, 0)],
                (2, 1): -uh[(2, 1)], (2, 2): zero - uh[(2, 2)]}
        return val, grad, hess


class DixonColes(ScoreFunc):
    """
    DixonColes(x, y)(a, b, rho) = log P(x, y), with

        P(x, y) = Pois(x; e^a) Pois(y; e^b) tau(x, y),
        tau(0, 0) = 1 - e^(a + b) rho,   tau(0, 1) = 1 + e^a rho,
        tau(1, 0) = 1 + e^b rho,         tau(1, 1) = 1 - rho,
        tau = 1 otherwise

    The Dixon-Coles (1997) correction of the four lowest scores; it keeps
    the total mass equal to one. rho > 0 lowers 0-0 and 1-1 and raises 0-1
    and 1-0. Requires tau > 0.
    """

    def kernel(self, a, b, rho):
        x, y = self.x, self.y
        l1, l2 = np.exp(a), np.exp(b)
        m00 = (x == 0) & (y == 0)
        m01 = (x == 0) & (y == 1)
        m10 = (x == 1) & (y == 0)
        m11 = (x == 1) & (y == 1)
        one, zero = np.ones_like(a), np.zeros_like(a)
        tau = np.select([m00, m01, m10, m11],
                        [1 - l1 * l2 * rho, 1 + l1 * rho, 1 + l2 * rho,
                         1 - rho], one)
        t = [np.select([m00, m01, m10, m11],
                       [-l1 * l2 * rho, l1 * rho, zero, zero], zero),
             np.select([m00, m01, m10, m11],
                       [-l1 * l2 * rho, zero, l2 * rho, zero], zero),
             np.select([m00, m01, m10, m11],
                       [-l1 * l2, l1, l2, -one], zero)]
        th = {(0, 0): t[0], (1, 0): np.select([m00], [-l1 * l2 * rho], zero),
              (1, 1): t[1],
              (2, 0): np.select([m00, m01], [-l1 * l2, l1], zero),
              (2, 1): np.select([m00, m10], [-l1 * l2, l2], zero),
              (2, 2): zero}
        lt = np.log(tau)
        g = [v / tau for v in t]
        h = {ij: th[ij] / tau - g[ij[0]] * g[ij[1]] for ij in th}
        val = _log_pois(x, a) + _log_pois(y, b) + lt
        grad = [x - l1 + g[0], y - l2 + g[1], g[2]]
        hess = {(0, 0): -l1 + h[(0, 0)], (1, 0): h[(1, 0)],
                (1, 1): -l2 + h[(1, 1)], (2, 0): h[(2, 0)],
                (2, 1): h[(2, 1)], (2, 2): h[(2, 2)]}
        return val, grad, hess


class BivariatePoisson(ScoreFunc):
    """
    BivariatePoisson(x, y)(a, b, c) = log P(x, y), with

        P(x, y) = sum_{k=0}^{min(x, y)} Pois(x - k; e^a) Pois(y - k; e^b)
                  Pois(k; e^c)

    Two counts X = U + W, Y = V + W with independent Poisson U, V, W of
    means e^a, e^b and e^c: the common shock W correlates the goals
    (covariance e^c). The means of X and Y are e^a + e^c and e^b + e^c.
    """

    def kernel(self, a, b, c):
        x, y = self.x, self.y
        l = [np.exp(a), np.exp(b), np.exp(c)]
        P = np.zeros_like(a)
        P1 = [np.zeros_like(a) for _ in range(3)]
        P2 = {(i, j): np.zeros_like(a) for i in range(3) for j in range(i + 1)}
        for k in range(int(min(x.max(), y.max())) + 1):
            ok = (k <= x) & (k <= y)
            if not ok.any():
                break
            # per-observation counts of the three Poisson terms
            m = [np.where(ok, x - k, 0.), np.where(ok, y - k, 0.),
                 np.full_like(a, float(k))]
            t = np.where(ok, np.exp(_log_pois(m[0], a) + _log_pois(m[1], b) +
                                    _log_pois(m[2], c)), 0.)
            u = [m[i] - l[i] for i in range(3)]
            P += t
            for i in range(3):
                P1[i] += t * u[i]
                for j in range(i + 1):
                    P2[(i, j)] += t * (u[i] * u[j] - (l[i] if i == j else 0.))
        val, g, h = _log_derivatives(P, P1, P2)
        return val, g, h

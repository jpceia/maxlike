"""
Checks the analytical first and second derivatives of every Func (and of
the composite models used in the other tests) against finite differences,
through both foo.eval (used by MaxLike.fit) and foo.grad / foo.hess.
"""
import unittest
import numpy as np
from maxlike.func import (
    X, Take, Scalar, Vector, Constant, Linear, QuadraticForm, Quadratic,
    RandomWalk, Exp,
    Log, Sigmoid, Logistic, Poisson, LogNegativeBinomial, NegativeBinomial,
    Sum, Product, Collapse, MarkovMatrix, MarkovVector, CollapseMatrix,
    DiagonalInflatedPoisson, DixonColes, BivariatePoisson,
    Ingarch, Hawkes, HawkesBinned)
from .numdiff import derivative_errors


rng = np.random.RandomState(0)
U = rng.uniform(.5, 1.5, 3)
V = rng.uniform(.5, 1.5, 3)
A = rng.normal(0, .2, 3)
B = rng.normal(0, .2, 3)
H = .3


def _spd(n, seed=5):
    """A random symmetric positive definite matrix."""
    a = np.random.RandomState(seed).normal(size=(n, n))
    return a @ a.T + n * np.eye(n)


def attack_defence():
    # y[i, j, k] = a[i] - b[j] + h * (k - 1/2)
    f = Sum(3)
    f.add(X(), 0, 0)
    f.add(-X(), 1, 1)
    f.add(Vector(np.arange(2) - .5), 2, 2)
    return f


def same_param_two_axes():
    # y[i, j] = a[i] - a[j]: one parameter mapped to two feature axes
    f = Sum(2)
    f.add(X(), 0, 0)
    f.add(-X(), 0, 1)
    return f


def home_away(swap):
    f1 = Sum(2)
    f1.add(X(), 0, 0)
    f1.add(-X(), 1, 1)
    f1.add(0.5 * Scalar(), 2, [])
    f2 = Sum(2)
    if swap:
        f2.add(X(), 0, 1)
        f2.add(-X(), 1, 0)
    else:
        f2.add(X(), 0, 0)
        f2.add(-X(), 1, 1)
    f2.add(-0.5 * Scalar(), 2, [])
    return f1, f2


def product_of_poissons():
    f1, f2 = home_away(False)
    F = Product(2, 2)
    F.add(Poisson(4) @ Exp() @ f1, [0, 1, 2], [0, 1], 1)
    F.add(Poisson(4) @ Exp() @ f2, [0, 1, 2], [1, 0], 0)
    return F


# observation-indexed models: 9 observations of 3 teams / players
HOME = np.array([0, 1, 2, 0, 1, 2, 0, 2, 1])
AWAY = np.array([1, 2, 0, 2, 0, 1, 1, 0, 2])
VENUE = rng.normal(0, 1, 9)
W = rng.uniform(.5, 1.5, 9)
P = rng.normal(0, .2, 9)
M = rng.normal(0, .2, (3, 2))
ROW = np.array([0, 1, 2, 2, 1, 0, 0, 1, 2])
COL = np.array([0, 0, 0, 1, 1, 1, 0, 1, 0])


def take_attack_defence():
    # y[o] = a[home[o]] - b[away[o]] + h * venue[o]
    f = Sum(1)
    f.add(Take(HOME), 0, 0)
    f.add(-Take(AWAY), 1, 0)
    f.add(Vector(VENUE), 2, 0)
    return f


def take_same_param():
    # y[o] = a[home[o]] - a[away[o]]: the same parameter gathered twice
    f = Sum(1)
    f.add(Take(HOME), 0, 0)
    f.add(-Take(AWAY), 0, 0)
    return f


def take_and_grid():
    # an indexed effect plus one parameter per observation
    f = Sum(1)
    f.add(Take(HOME), 0, 0)
    f.add(X(), 1, 0)
    return f


def take_product():
    f = Product(1)
    f.add(Take(HOME), 0, 0)
    f.add(Exp() @ Take(AWAY, W), 1, 0)
    return f


def take_two_axes():
    # two indexed effects on different feature axes: y[o, k]
    f = Sum(2)
    f.add(Take(HOME), 0, 0)
    f.add(-Take(COL[:4]), 1, 1)
    return f


def indexed():
    return {
        "Take": (Take(HOME), [U]),
        "Take (weight)": (Take(HOME, W), [U]),
        "Take (negative index)": (Take(HOME - 3), [U]),
        "Take (2 axes)": (Take((ROW, COL)), [M]),
        "Take (index on a grid)": (Take(HOME.reshape(3, 3)), [U]),
        "Affine @ Take": (2. * Take(HOME) + 1., [U]),
        "Sum of Take": (take_attack_defence(), [A, B, H]),
        "Exp @ Sum of Take": (Exp() @ take_attack_defence(), [A, B, H]),
        "Logistic @ Sum of Take": (
            Logistic() @ take_attack_defence(), [A, B, H]),
        "Poisson @ Exp @ Sum of Take": (
            Poisson(6) @ Exp() @ take_attack_defence(), [A, B, H]),
        "NegativeBinomial @ Exp @ Sum of Take": (
            NegativeBinomial(5, 2.) @ Exp() @ take_attack_defence(),
            [A, B, H]),
        "Take, same param": (take_same_param(), [A]),
        "Exp @ Take, same param": (Exp() @ take_same_param(), [A]),
        "Logistic @ Take, same param": (
            Logistic() @ take_same_param(), [A]),
        "Poisson @ Exp @ Take, same param": (
            Poisson(4) @ Exp() @ take_same_param(), [A]),
        "Product of Take": (take_product(), [A, B]),
        "Exp @ Product of Take": (Exp() @ take_product(), [A, B]),
        "Take on two feature axes": (take_two_axes(), [A, V[:2]]),
        "Exp @ Take on two feature axes": (
            Exp() @ take_two_axes(), [A, V[:2]]),
        "Take and X": (take_and_grid(), [A, P]),
        "Poisson @ Exp @ (Take and X)": (
            Poisson(4) @ Exp() @ take_and_grid(), [A, P]),
        "Collapse of Take": (
            Collapse(Exp() @ take_attack_defence()), [A, B, H]),
        "Collapse of Take (dist axes)": (
            Collapse(Poisson(4) @ Exp() @ take_attack_defence(),
                     False, True), [A, B, H]),
        "Collapse of Take (feature axes)": (
            Collapse(Poisson(4) @ Exp() @ take_attack_defence(),
                     True, False), [A, B, H]),
        "Linear @ Exp @ Sum of Take": (
            Linear([1.]) @ Exp() @ take_attack_defence(), [A, B, H]),
        "Take @ Exp (gather from a grid)": (
            Exp() @ Take(HOME) @ Exp() @ X(), [A]),
        "MarkovMatrix of Take": (
            MarkovMatrix(steps=6, size=3) @
            [Exp() @ take_attack_defence(), Exp() @ take_same_param()],
            [A, B, H]),
    }


# scores of 9 matches, including the four low scores of Dixon-Coles
GX = np.array([0, 0, 1, 1, 2, 3, 0, 1, 4])
GY = np.array([0, 1, 0, 1, 2, 1, 3, 1, 0])
SA = rng.normal(0, .2, 9)
SB = rng.normal(0, .2, 9)


def score_model(foo, shape=H):
    # the score function of the Take-based rates of the two teams
    home = Sum(1)
    home.add(Take(HOME), 0, 0)
    home.add(-Take(AWAY), 1, 0)
    home.add(Vector(VENUE), 2, 0)
    away = Sum(1)
    away.add(Take(AWAY), 0, 0)
    away.add(-Take(HOME), 1, 0)
    away.add(Vector(-VENUE), 2, 0)
    third = Sum(1)
    third.add(Scalar(), 3, [])
    return foo @ [home, away, third]


SCORES = {
    "DiagonalInflatedPoisson": (DiagonalInflatedPoisson(GX, GY),
                                [SA, SB, .3]),
    "DixonColes": (DixonColes(GX, GY), [SA, SB, .1]),
    "BivariatePoisson": (BivariatePoisson(GX, GY), [SA, SB, -1.2]),
    "DiagonalInflatedPoisson (delta per match)": (
        DiagonalInflatedPoisson(GX, GY), [SA, SB, P]),
    "DixonColes @ Take": (score_model(DixonColes(GX, GY)),
                          [A, B, H, .1]),
    "BivariatePoisson @ Take": (score_model(BivariatePoisson(GX, GY)),
                                [A, B, H, -1.2]),
    "DiagonalInflatedPoisson @ Take": (
        score_model(DiagonalInflatedPoisson(GX, GY)), [A, B, H, .3]),
}

ELEMENTARY = {
    "X": (X(), [U]),
    "Scalar": (Scalar(), [.7]),
    "Vector": (Vector(V), [.7]),
    "Vector (element-wise)": (Vector(V), [U]),
    "Vector (broadcast v)": (Vector(V), [np.outer(U, V)]),
    "Constant": (Constant(V), [U]),
    "Linear": (Linear([1., 2.]), [U, V]),
    "Linear @ Exp": (Linear([2.]) @ Exp(), [U]),
    "Exp @ Linear": (Exp() @ Linear([1., -1.]), [U, V]),
    "Quadratic": (Quadratic(.3, 2.), [U, V]),
    "Quadratic (s per entry)": (Quadratic(.3, np.array([1., 2., .5])), [U]),
    # dense precision coupling two parameters of different shapes (3 + 2x3)
    "QuadraticForm (cross terms)": (
        QuadraticForm(_spd(9), [.2, np.array([.1, -.1, 0.])]),
        [U, np.outer(V[:2], U)]),
    "RandomWalk": (RandomWalk(.7), [U, V]),
    "RandomWalk (2 axes, axis 0, s per step)": (
        RandomWalk(np.array([[.5], [2.]]), axis=0),
        [np.outer(U, V), np.outer(V, U)]),
    "Exp": (Exp(), [U]),
    "Log": (Log(), [U]),
    "Logistic": (Sigmoid("logistic"), [U]),
    "ArcTan": (Sigmoid("arctan"), [U]),
    "Poisson": (Poisson(size=6), [U]),
    "Poisson (censor)": (Poisson(size=6, normalised=True), [U]),
    "Poisson (truncate)": (
        Poisson(size=6, normalised=True, tail="truncate"), [U]),
    "Poisson (drop)": (Poisson(size=6, normalised=True, tail="drop"), [U]),
    "LogNegativeBinomial": (LogNegativeBinomial(size=6, r=2.), [U]),
    "NegativeBinomial": (NegativeBinomial(size=6, r=2.), [U]),
    "Affine": (2. * Exp() + 1., [U]),
    "MarkovMatrix": (MarkovMatrix(size=5), [U, V]),
    "MarkovVector": (MarkovVector(size=5), [U, V]),
    # non-uniform skew: the cross derivative H12 used to be wrong
    "MarkovMatrix (skew)": (
        MarkovMatrix(size=4, steps=6,
                     skew=np.random.RandomState(1).uniform(.5, 1.5, (4, 4))),
        [U, V]),
    "MarkovVector (skew)": (
        MarkovVector(size=4, steps=6,
                     skew=np.random.RandomState(2).uniform(.5, 1.5, 7)),
        [U, V]),
}


def composite():
    f1, f2 = home_away(True)
    g1, g2 = home_away(False)
    p1, p2 = home_away(True)

    prod = Product(2)
    prod.add(X(), 0, 0)
    prod.add(X(), 1, 1)

    prod_exp = Product(2)
    prod_exp.add(Exp(), 0, 0)
    prod_exp.add(Exp() @ X(), 1, 1)

    return {
        "Sum (attack/defence)": (attack_defence(), [A, B, H]),
        "Exp @ Sum": (Exp() @ attack_defence(), [A, B, H]),
        "Linear @ Sum": (Linear([1.]) @ attack_defence(), [A, B, H]),
        "Collapse": (Collapse(Exp() @ attack_defence()), [A, B, H]),
        "Product": (prod, [U, V]),
        "Product of Exp": (prod_exp, [U, V]),
        "Poisson @ Exp @ Sum": (
            Poisson(6) @ Exp() @ attack_defence(), [A, B, H]),
        "Poisson (censor) @ Exp @ Sum": (
            Poisson(6, normalised=True) @ Exp() @ attack_defence(),
            [A, B, H]),
        "same param, two axes": (same_param_two_axes(), [A]),
        "Exp @ same param": (Exp() @ same_param_two_axes(), [A]),
        "Logistic @ same param": (
            Logistic() @ same_param_two_axes(), [A]),
        "Poisson @ Exp @ same param": (
            Poisson(4) @ Exp() @ same_param_two_axes(), [A]),
        "MarkovMatrix model": (
            MarkovMatrix(steps=18, size=4) @ [Exp() @ f1, Exp() @ f2],
            [A, B, H]),
        "MarkovVector model": (
            MarkovVector(steps=18, size=4) @ [Exp() @ g1, Exp() @ g2],
            [A, B, H]),
        "CollapseMatrix @ Product": (
            CollapseMatrix() @ product_of_poissons(), [A, B, H]),
        # custom conditions: over / under 2.5 goals
        "CollapseMatrix (over/under) @ Product": (
            CollapseMatrix([(1, 1, -2.5, 1), (1, 1, -2.5, -1)]) @
            product_of_poissons(), [A, B, H]),
        "CollapseMatrix @ MarkovMatrix": (
            CollapseMatrix() @ MarkovMatrix(steps=18, size=4) @
            [Exp() @ p2, Exp() @ p1], [A, B, H]),
    }


# count processes: 40 hourly counts, 12 hourly bins with 30 event times
COUNTS = rng.poisson(3, 40)
COUNTS2 = rng.poisson(3, (2, 20))
EVENTS = np.sort(rng.uniform(0, 12, 30))
ETA = rng.normal(-.3, .3, 12)


def count_models():
    def scalar(k):
        f = Sum(1)
        f.add(Scalar(), k, [])
        return f

    seasonal = Sum(1)
    seasonal.add(Take(np.arange(40) % 4), 0, 0)
    seasonal.add(Ingarch(COUNTS), [1, 2], 0)
    return {
        "Ingarch": (Ingarch(COUNTS), [.3, .5]),
        "Ingarch (u0 estimated)": (
            Ingarch(COUNTS, estimate_init=True), [.3, .5, .2]),
        "Ingarch (2 series)": (Ingarch(COUNTS2), [.3, .5]),
        "Ingarch (b > 1)": (Ingarch(COUNTS[:15]), [.2, 1.3]),
        "Sum of Take and Ingarch": (seasonal, [A[:1].repeat(4) + 1, .3, .5]),
        "Poisson @ Exp @ (Take and Ingarch)": (
            Poisson(8) @ Exp() @ seasonal, [A[:1].repeat(4) + 1, .3, .5]),
        "NegativeBinomial @ Exp @ (Take and Ingarch)": (
            NegativeBinomial(8, 2.) @ Exp() @ seasonal,
            [A[:1].repeat(4) + 1, .3, .5]),
        "Hawkes": (Hawkes(EVENTS, 12), [ETA, -1., -.2]),
        "Hawkes (scalar eta)": (Hawkes(EVENTS, 12, width=1.), [-.3, -1., -.2]),
        "Hawkes (bins of width 2)": (Hawkes(EVENTS, 6, width=2.),
                                     [ETA[:6], -1., .3]),
        "Hawkes @ Sum": (
            Hawkes(EVENTS, 12) @ [
                Sum(1).add(Take(np.arange(12) % 3), 0, 0),
                scalar(1), scalar(2)],
            [np.array([-.2, -.5, .1]), -1., -.2]),
        "HawkesBinned": (HawkesBinned(COUNTS),
                         [rng.normal(.5, .2, 40), -1., -.2]),
        "HawkesBinned (2 series)": (HawkesBinned(COUNTS2),
                                    [rng.normal(.5, .2, (2, 20)), -1., -.2]),
        "HawkesBinned @ Sum": (
            HawkesBinned(COUNTS) @ [
                Sum(1).add(Take(np.arange(40) % 4), 0, 0),
                scalar(1), scalar(2)],
            [np.array([.5, .6, .4, .7]), -1., -.2]),
    }


class Test(unittest.TestCase):

    def check(self, cases):
        for name, (foo, params) in cases.items():
            for use_eval in (True, False):
                with self.subTest(name, use_eval=use_eval):
                    self.assertEqual(
                        derivative_errors(foo, params, use_eval=use_eval,
                                          rtol=1e-4, atol=1e-6), [])

    def test_elementary(self):
        self.check(ELEMENTARY)

    def test_composite(self):
        self.check(composite())

    def test_indexed(self):
        self.check(indexed())

    def test_scores(self):
        self.check(SCORES)

    def test_count_models(self):
        self.check(count_models())

    def test_score_probabilities_sum_to_one(self):
        # the three joint distributions are normalised on a large grid
        gx, gy = np.meshgrid(np.arange(30), np.arange(30), indexing="ij")
        a, b = np.full(gx.size, .3), np.full(gx.size, -.2)
        for foo, c in ((DiagonalInflatedPoisson, .5), (DixonColes, .1),
                       (BivariatePoisson, -1.)):
            total = np.exp(foo(gx.ravel(), gy.ravel())([a, b, c]).values).sum()
            self.assertAlmostEqual(total, 1., places=8, msg=foo.__name__)


if __name__ == "__main__":
    unittest.main()

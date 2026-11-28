# Changelog

## Unreleased

### Added
- Parameter names and labels (`add_param(..., name=, labels=)`, taken from
  the index of a pandas Series), `summary()` with standard errors,
  p-values and confidence intervals, and `get_params(labeled=True)`.
- `predict(model, se=True)`: predictions of any function of the
  parameters with delta-method standard errors.
- `simulate()`: data simulated from the fitted model, ready for
  `fit(**...)` (parametric bootstrap).
- `IdentifiabilityError` and `identifiability()`: name the parameters along
  which the objective is flat when a constraint is missing.
- A warning for separated data in logistic models.
- `LogLikelihood`: fit models that return the log-likelihood of each
  observation.
- `FirstOrderStatistic`: the smallest of several latent values wins and
  only the winner and the winning value are observed (auctions, races,
  competing risks), optionally with a latent common factor per
  observation. Documented in `docs/first_order_statistic.md`.
- `func.Poisson(size, normalised=True, tail=...)`: probabilities instead of
  the unnormalised lambda^x / x!, with a censored ("size - 1 or more"),
  truncated or dropped tail.
- `func.tennis.ServeSet`: set score probabilities with a serve advantage
  (separate point probabilities on serve and on return, serve alternating
  between games and in the tie-break, averaged over who serves first).
- Notebooks in `docs/notebooks`, one per example: theory, model graph,
  fit, predictions and charts that check the fit (`pip install
  "maxlike[notebooks]"`), executed in CI.
- `func.QuadraticForm(Q, u)`: Gaussian prior `1/2 (p - u)' Q (p - u)`
  with any precision matrix `Q`, coupling entries of one parameter or of
  several, with an exact sparse (or diagonal) Hessian. `Quadratic` is now
  the diagonal case.
- `func.RandomWalk(s, axis)`: Gaussian random-walk penalty along a time
  axis (a `QuadraticForm` with a second-difference `Q`), for parameters
  that change over time (dynamic team strengths).

- Example and notebook on dynamic football strengths
  (`docs/examples/football_dynamic.py`): attack and defence per team and
  round, the step size chosen by one-round-ahead forecasts.
- Runnable examples in `docs/examples`: football goals, football score
  distribution and betting markets, calibration to market 1X2
  probabilities, tennis, and a race; `tests/examples_test.py` runs them.
- Observation-indexed models: `func.Take(index)` gathers one parameter
  entry per observation, so data listed one row per observation need no
  grid of all the feature combinations. It works with every likelihood,
  with compositions, constraints and regularization, and the same
  parameter can be gathered twice (Bradley–Terry).
- `preprocessing.prepare_index` and `prepare_observations` build the index
  arrays and labels from a DataFrame with one row per observation.
- Sparse Newton system for observation-indexed models with 500 or more
  free parameters (`mle.sparse_hess` forces the choice): the Hessian is a
  `scipy.sparse` matrix, solved by `maxlike.linalg.SymmetricSolver`.
  `std_error()` computes only the diagonal of the inverse. Attack/defence
  model with 5 000 teams and 100 000 rows on one thread: 10 s and 0.3 GB,
  against 130 s and 4.6 GB on the grid.
- `func.DiagonalInflatedPoisson`, `func.DixonColes` and
  `func.BivariatePoisson`: log-probability of an observed football score
  (x, y) from the two log rates and one shape parameter (draw inflation,
  Dixon-Coles rho, common-shock mean), with exact derivatives that stay
  elementwise in the observations. Fit them with `LogLikelihood`
  (see `docs/studies/football`).
- `docs/studies/football`: a study of football score models on real match
  results, out of sample (loader, walk-forward comparison of nine model
  families plus two combinations, executed notebook). The data are read
  from a local folder and are not part of the repository. Includes a
  comparison with bookmaker odds (`docs/studies/football/market.py`).
- Count processes with a dynamic intensity (`func.count_process`):
  `Ingarch` (log-linear Poisson autoregression, the recursion on
  `log(1 + n)` with a persistence term), `Hawkes` (log-likelihood of event
  times under an exponential-kernel Hawkes process, O(n) recursion, log
  parameters so that alpha >= 0 and beta > 0) and `HawkesBinned` (the
  hourly-count approximation of the same process), all with exact first
  and second derivatives. They compose with `Take` / `Sum` baselines and
  with `Poisson`, `NegativeBinomial` and `LogLikelihood`. Simulators that
  continue a path from its last state: `simulate_ingarch`,
  `simulate_hawkes` (Ogata thinning), `simulate_hawkes_counts`.
  Synthetic study in `docs/studies/counts` (constant / seasonal / INGARCH /
  Hawkes against Poisson / negative binomial).

### Changed
- A subclass of a concrete `Func` inherits the methods it does not
  define (`grad`, `hess`, ...), instead of getting unimplemented ones.

### Fixed
- The convergence test no longer divides by the objective; refitting from
  the optimum no longer raises a ConvergenceError.
- Newton steps that would decrease the objective (Hessian not negative
  definite) are damped Levenberg-Marquardt style.
- The cross second derivative of `MarkovMatrix` with a non-uniform `skew`
  was wrong.

### Performance
- `MarkovMatrix` and `MarkovVector` are vectorised (2x to 4x faster).
- `MaxLike.graph()` and `Func.graph()` build the computation graph of a
  model. Export it as Graphviz DOT or Mermaid text, or render it with the
  optional extra `pip install "maxlike[graph]"`.

### Performance
- Likelihood intermediates are cached within a Newton step, and tensor
  contractions use einsum. Large models run 1.3x to 2.9x faster; results
  are unchanged.

## 2.4.0

### Compatibility
- Works with current Python (3.10–3.13), NumPy (including 2.x) and SciPy.
- Python 3.9 and older are no longer supported.
- Minimum versions: NumPy 1.21, SciPy 1.7 and pandas 1.3.
- The Gaussian copula now uses a closed-form bivariate normal CDF based on
  Owen's T function, replacing `scipy.stats.mvn.mvnun`, which was removed
  from SciPy.
- The `six` dependency was removed.

### Fixes
- AIC/BIC no longer count fixed parameters as degrees of freedom.
- `std_error()` works for models without constraints.
- `fit(method="broyden", verbose=...)` no longer raises `NameError`.
- A successful Newton fit now sets `converged = True`.
- `akaike_information_criterion` is the new name of the AIC method;
  `akaine_information_criterion` is kept as an alias.

### Packaging and CI
- Licensed under the GNU GPL v3 or later.
- Packaging moved to `pyproject.toml`.
- CI moved from Travis to GitHub Actions; releases are published to PyPI
  from GitHub.

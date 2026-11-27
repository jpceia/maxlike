# Studies

Longer analyses that use MaxLike on real data. Unlike the examples in
`docs/examples`, they need data that are not part of the repository.

| Study | Question | Files |
|---|---|---|
| [Football scores](football/score_models.ipynb) | Which model of the two goal counts forecasts best out of sample, on real match results (no odds)? Is the draw probability inflated, and is the scoring rate dynamic inside a match? Models: Poisson, Dixon-Coles, draw inflation, bivariate Poisson, negative binomial, Gaussian copula, dynamic strengths, two halves, in-match intensity on goal minutes, two combinations, a calibrated mixture, and seven copula families (Gaussian, Frank, AMH, Clayton, Gumbel, survival Clayton and Gumbel) on static and dynamic bases. Walk-forward by season, paired bootstrap, reliability charts. | [`football/data.py`](football/data.py) (loader and cross-checks), [`football/score_models.py`](football/score_models.py) (`main()`), [`football/score_models.ipynb`](football/score_models.ipynb) |

Running the football study:

```bash
export SPORTS_DATA=/path/to/sports-data/football   # soccerbot/, football-data/, oddsportal/, bookiebacker/
python docs/studies/football/data.py               # data checks
python docs/studies/football/score_models.py       # about 20 minutes; results cached in $FOOTBALL_CACHE; score_models.copula_main() adds the copula comparison, about 10 more
```

The offline checks of the study (synthetic data) are in
`tests/football_study_test.py`; the score functions it uses are tested against
finite differences in `tests/derivatives_test.py`. The notebook is committed
executed, and is not run in CI because it needs the data.

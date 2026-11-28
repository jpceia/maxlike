# Studies

Longer analyses that use MaxLike on real data. Unlike the examples in
`docs/examples`, most of them need data that are not part of the repository (the count models study runs on simulated data).

| Study | Question | Files |
|---|---|---|
| [Football scores](football/score_models.ipynb) | Which model of the two goal counts forecasts best out of sample, on real match results (no odds)? Is the draw probability inflated, and is the scoring rate dynamic inside a match? Models: Poisson, Dixon-Coles, draw inflation, bivariate Poisson, negative binomial, Gaussian copula, dynamic strengths, two halves, in-match intensity on goal minutes, two combinations, a calibrated mixture, and seven copula families (Gaussian, Frank, AMH, Clayton, Gumbel, survival Clayton and Gumbel) on static and dynamic bases. Stage 2a compares the models with bookmaker odds (`football/market.py`): information test against the closing market, score models calibrated to de-margined 1X2 / over-under / handicap odds, and half-time prediction. Walk-forward by season, paired bootstrap, reliability charts. | [`football/data.py`](football/data.py) (loader and cross-checks), [`football/score_models.py`](football/score_models.py) (`main()`), [`football/score_models.ipynb`](football/score_models.ipynb) |
| [Count models](counts/count_models.py) | How much of the over-dispersion of hourly counts do the dynamics explain, and how much is left for the negative binomial? Grid constant / seasonal / INGARCH / Hawkes x Poisson / negative binomial on simulated bursty counts, and a no-memory control. Synthetic data only. | [`counts/count_models.py`](counts/count_models.py) (`main()`) |

Running the football study:

```bash
export SPORTS_DATA=/path/to/sports-data/football   # soccerbot/, football-data/, oddsportal/, bookiebacker/
python docs/studies/football/data.py               # data checks
python docs/studies/football/score_models.py       # about 20 minutes; results cached in $FOOTBALL_CACHE; score_models.copula_main() adds the copula comparison, about 10 more; `market.market_main()` adds the odds study, about 30 more (needs the football-data odds columns)
```

The offline checks of the study (synthetic data) are in
`tests/football_study_test.py`; the score functions it uses are tested against
finite differences in `tests/derivatives_test.py`. The notebook is committed
executed, and is not run in CI because it needs the data.

Running the count models study (synthetic data, about 10 seconds):

```bash
python docs/studies/counts/count_models.py
```

Its checks are in `tests/count_process_test.py`.

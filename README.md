# bootstrap-confidence-intervals

Bootstrap confidence intervals for a statistic you can compute, in three styles: percentile, basic
(reflected) and the normal approximation, all from the same resampling draws. The demo is a
coverage study, because the only honest question about an interval method is how often it contains
the truth.

## Layout

```
bootci/ci.py       bootstrap_samples, percentile_ci, basic_ci, normal_ci, bootstrap_mean_ci,
                   difference_in_means_ci
tests/test_ci.py   10 tests, including determinism by seed and the textbook normal formula
demo.py            the coverage study whose output is below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
skewed data (exponential, true mean 1.0), n=30, 300 simulated samples
nominal coverage 95 percent
style         coverage  misses  mean width
percentile       0.897      31       0.677
basic            0.877      37       0.677
normal           0.897      31       0.697

== same study on well behaved normal data (true mean 0)
style         coverage
percentile       0.927
basic            0.917
normal           0.930

== difference in means, two synthetic groups
  estimate 2.222, 95 percent CI [1.776, 2.663], excludes zero: True
```

`python -m pytest -q`:

```
10 passed in 0.11s
```

## What the numbers say

- On skewed data (exponential, true mean 1.0, n=30, 300 simulated samples) all three styles
  undercover against a nominal 95 percent: percentile 0.897, basic 0.877, normal 0.897. Mean widths
  are nearly identical (0.677, 0.677, 0.697), so this is a miss on placement, not on size.
- On normal data the same study gives 0.927, 0.917 and 0.930, still slightly under nominal, which is
  what you expect at n=30 with 1000 resamples and 300 replications: the simulation itself carries
  about plus or minus 1.3 points of noise.
- The basic interval is the worst of the three on skewed data, which matches the theory: reflection
  around the point estimate misbehaves when the sampling distribution is asymmetric.
- The difference in means example (150 rows per group, true difference 2.0) gives an estimate of
  2.222 with a 95 percent interval of [1.776, 2.663] that excludes zero.

## Limits

- The mean and the difference in means are the only statistics with convenience wrappers; anything
  else goes through `bootstrap_samples` with your own function, one Python call per resample.
- No BCa, no studentized bootstrap, no block bootstrap for time series, no stratified resampling.
- 1000 to 2000 resamples is enough for a demo and thin for a real decision. Coverage numbers here
  come from 300 replications, so treat differences under about 2 points as noise.
- The normal interval uses an erf approximation (A&S 7.1.26, good to about 1.5e-7) rather than a
  table.

# Temporal backtests over few groups

Many modular models forecast one group at a time: an event, a season, a site,
a batch. Only a handful of past groups exist. A backtest replays the model at
past forecast origins and compares its claims with what was realised. With few
groups, the backtest is easy to leak into and easy to overfit.

Generic leave-future-out guidance is in `arviz-diagnostics`
(`references/model_evaluation.md`, "Grouped and temporal uncertainty"). This
reference adds the rules for modular pipelines with few groups.

## Contents

- One group per forecast origin
- Burn-in: the first groups are training-only
- Date-filtered inputs
- Scoring: core and tails, separately
- Backtests set a floor
- Leakage checklist

## One group per forecast origin

Each replay has one origin and one target group. At origin t:

1. Every module runs `measure` on groups before t only.
2. The joint group-level model is refitted on groups before t.
3. The composed simulator forecasts group t.
4. Each module's `check` and the composed check score group t.

Score all target groups this way and pool the `check` records. Never score a
group with any quantity measured on that group or a later one, including
spreads, correlations, shrinkage targets and hyperparameters.

When a group has internal time (a sequence of updates within the group),
replay each within-group update from the information available at that update,
with the same rules.

## Burn-in: the first groups are training-only

A measured quantity needs some past groups before it exists, and more before
it is stable. A between-group spread exists from two groups but is poorly
determined for several more.

- Claims at early origins carry the estimation uncertainty of every measured
  spread: a posterior over the standard deviation, or a predictive t with
  G − 1 degrees of freedom from G past groups. A plug-in spread makes the
  earliest scored groups too narrow.
- Set the burn-in length by when that predictive distribution is stable
  (adding a group no longer moves its quantiles materially), not by when an
  estimate first exists. Declare the length in config with that reason.
- Burn-in groups are training data only. They are never scored.
- Do not add a special mechanism for the first scored group (a hand-set value
  that applies only while data are short). Extend the data back further, or
  pool across comparable series, so the ordinary measurement works from the
  first scored group.
- Report the number of scored groups with every backtest result.

## Date-filtered inputs

Every input carries the date it became available, which can differ from the
date it describes.

- Filter every input by availability date ≤ origin. That includes inputs that
  look static: reference tables, published constants, lookup lists.
- Use the vintage available at the origin when data are revised later. If old
  vintages are lost, record that in the register and treat the input's backtest
  as optimistic.
- A cited value from a source published after the origin is unavailable at
  that origin. Use the earlier edition or mark the replay as leaking.
- Defaults count. A default value measured on all groups leaks into every
  replay; measure it per origin or cite it.

Make the filter a single function every module calls, and test it by feeding a
record dated after the origin and asserting it is ignored.

## Scoring: core and tails, separately

A coverage figure alone hides compensating errors: a core too narrow and tails
too wide can produce nominal 90% coverage. Report, for each module and for the
composed output, in the same order every time:

1. **Core:** the share of PITs inside the central 50% interval (0.50). For
   Gaussian claims, median |z| as well (0.674).
2. **Tails:** shares outside the central 80% and 95% intervals (0.20, 0.05),
   each with its effective sample size and minimum detectable rate (below).
3. **Scale and bias:** `mean_z`, `mean_z2`, `z_var` and `ms_ratio`.
4. **Split:** the same figures by the main covariate the model conditions on
   (for example, units the model rates as certain against uncertain). Errors
   often concentrate in one stratum.

Show per-group results as well as pooled ones. With few groups, one bad group
dominates the pooled tail rate; the reader needs to see which.

### Effective sample size and minimum detectable tail rate

Units in a group share errors, so N units are worth fewer independent trials.
For a statistic such as the tail indicator, the effective sample size is the
design effect form

n_eff = N / (1 + (n − 1)·ρ*)

with n the mean group size and ρ* the within-group correlation of the
statistic itself (the ANOVA ICC of the indicator, modular-checks.md). ρ* for
the tail indicator differs from ρ for z; estimate it directly.

Report next to every tail rate the rate that would have failed the test, and
the smallest true rate the backtest detects with 80% power. A pass with small
n_eff is weak evidence: the backtest could not have seen moderate
overconfidence.

Tested: exact one-sided binomial test of a 5% nominal tail at α = 0.05.

| n_eff | Observed rate that fails | True rate detected with 80% power |
|---|---|---|
| 8 | 0.375 | 0.46 |
| 12 | 0.25 | 0.32 |
| 20 | 0.20 | 0.26 |
| 40 | 0.125 | 0.16 |

```python
import numpy as np
from scipy import stats


def tail_detection(p0: float, n_eff: float, alpha=0.05, power=0.8):
    """Rejection threshold and smallest true tail rate detected with `power`.

    One-sided exact binomial test of H0: rate <= p0 on floor(n_eff) trials.
    """
    n = int(np.floor(n_eff))
    k = int(stats.binom.isf(alpha, n, p0)) + 1      # smallest k with P(X >= k) <= alpha
    grid = np.linspace(p0, 1, 2001)
    detected = grid[stats.binom.sf(k - 1, n, grid) >= power]
    return k / n, detected[0] if detected.size else np.nan
```

A proper scoring rule (log score, CRPS) can complement these. It mixes core,
tails and sharpness into one number, so report it alongside the breakdown.

## Backtests set a floor

The backtest asks one question: is the model overconfident on groups it did
not see? Tail rates above nominal beyond sampling error fail. Rates at or
below nominal pass, with the strength of the pass stated as the minimum
detectable rate.

- Do not tune parameters to maximise a backtest score. With few groups, the
  winning setting fits their idiosyncrasies and the next group falsifies it.
- Judge a change by whether the model is calibrated to the information
  available at each origin.
- A failed backtest points to a module. Read the component table
  (modular-checks.md) before changing anything; fix the module whose row
  departs. A scale on the composed output is a correction
  (corrections-and-fallbacks.md).
- Some surprises are unpredictable from the information at the origin. The
  model should be wide enough there, without forecasting the surprise.
- Re-run the backtest after every change to a module, and record the result in
  the workflow log, including changes that made it worse.

## Leakage checklist

- [ ] Every module's `measure` takes the origin and is tested against a future
      record.
- [ ] Hyperparameters, spreads and correlations are refitted per origin.
- [ ] Burn-in declared in config with its reason; burn-in groups unscored.
- [ ] Every input has an availability date; revised data use the vintage at
      the origin.
- [ ] Cited values postdate no origin they are used at, or the leak is
      recorded.
- [ ] Any value chosen after looking at backtest results is marked judgement
      in the register, with the date it was chosen.
- [ ] Number of scored groups reported with every result.

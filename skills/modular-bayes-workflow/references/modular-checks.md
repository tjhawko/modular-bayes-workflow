# Modular checks

Check each module on its own first, then the composition. An end-to-end check
alone cannot separate a correct model from two wrong modules whose errors
cancel.

The order:

1. Per-module SBC: is each module's inference correct under its own model?
2. Per-module predictive check: does each claim match its own realised
   quantity on held-out groups?
3. Component calibration table: do module errors cancel, inflate, or share a
   group-level term?
4. Pipeline SBC compared with per-module SBC and a reference cut
   computation: does the propagation code compute what it claims?
5. End-to-end temporal backtest (temporal-backtests.md).

## Contents

- Per-module SBC
- Per-module predictive checks
- The component calibration table
- Pipeline SBC against per-module SBC
- Tests

## Per-module SBC

Follow the SBC procedure in `pymc-modeling` (`references/model-testing.md`,
"Scoped simulation-based calibration"). Talts et al. (2018) give the method;
Modrák et al. (2025) show that the choice of test quantities decides what SBC
can detect. Include data-dependent quantities such as the log likelihood, which
catch a module that returns its prior.

Modular specifics:

- **Condition on upstream inputs at their generating values.** In each SBC
  replicate, simulate the upstream outputs, then fit the module with those
  values fixed. This isolates the module. Ranks should be uniform if the
  module's code and inference are correct.
- **Draw inferred parameters from the module's own prior.** SBC uniformity
  holds only when the generating parameters come from the prior the module
  fits with. Fixed inputs (upstream outputs, covariates, shared group-level
  effects the module conditions on) can come from any distribution; drawing
  them from the joint group-level model keeps replicates realistic.
- **Use the module's own simulator for data, plus an independent
  implementation where practical.** A shared bug in simulator and likelihood
  passes SBC.
- **Non-MCMC modules.** For a closed-form, bootstrap or asymptotic estimator,
  the same procedure is a coverage simulation: draw the generating θ over the
  plausible range, simulate, and check that the stated uncertainty covers θ at
  the nominal rates. Without a prior there is no exact SBC uniformity to test.
  A group bootstrap with fewer than about 20 groups undercovers; prefer a
  hierarchical posterior or t intervals there.

Judge rank ECDFs against the simultaneous band of Säilynoja et al. (2022). The
shape names the fault: ranks piled at both ends mean a posterior too narrow; a
central hump, too wide; a slope, biased.

## Per-module predictive checks

Each module's claim is a forecast of its realised quantity. Check it against
that quantity, on groups the module did not see.

- Use in-sample PPCs (see `pymc-modeling`, `references/predictive-checks.md`)
  to criticise the observation model during development.
- For calibration, refit `measure` at each forecast origin and compare the
  claim with the realised values of the next group only. This is the temporal
  backtest applied to one module. See temporal-backtests.md for origins and
  burn-in.
- Record each comparison with `check`: one row per unit, with group, z, PIT and
  interval flags. These rows feed the component table.

**Attribute inherited error.** Score each downstream module twice: once with
upstream inputs at their realised values (oracle inputs, where the upstream
quantity is observed), and once with propagated upstream draws as in
production. The oracle score measures the module itself. The difference
between the two measures the error it inherits from upstream.

A latent module with no realised quantity of its own gets SBC only. Its
predictive check happens through the nearest downstream module that observes
it; record that dependency in the register.

## The component calibration table

One row per module, computed from `check` records on held-out groups. It finds
errors that cancel in the composed output.

| Column | Definition | Calibrated value | What a departure means |
|---|---|---|---|
| `mean_z` | Mean of z = (realised − claimed mean) / claimed sd | 0 | Bias in the claimed mean |
| `mean_z2` | Mean of z² | 1 | Above 1: claim too narrow or biased. Below 1: too wide |
| `z_var` | Centred variance of z | 1 | As `mean_z2` with bias removed. Biased down by about ρ/G under clustering (G groups) |
| `inside_50%` | Share of PITs inside the central 50% interval | 0.50 | Core too wide (above) or too narrow (below). Valid for any claim family |
| `median_abs_z` | Median of \|z\| | 0.674 for a Gaussian claim (standard normal upper quartile) | As `inside_50%`, for Gaussian claims only |
| `outside_80%`, `outside_95%` | Share of PITs outside the central interval | 0.20, 0.05 | Tails too thin (above) or too heavy (below) |
| `ms_ratio` | Mean squared error over mean claimed variance | 1 | As `mean_z2`, weighted towards high-variance units |
| `group_shared` | Within-group correlation of z (one-way ANOVA ICC) | `implied_shared` | See below |
| `implied_shared` | Mean of claimed group-level variance over claimed total variance | — | The correlation the claim itself implies |
| `var_share` | Heuristic share of the composed output's variance from this module | — | Which modules matter; see below |

Report each row with its units, its groups, and a group-bootstrap interval for
every column.

`mean_z2` and `ms_ratio` differ when the claim's errors depend on the claimed
scale: `ms_ratio` is dominated by the units with the widest claims.

**Cancelling errors** show up as one module with `mean_z2` above 1 and another
below 1 while the composed output looks calibrated. That composed result is an
accident of the current mix of units and will fail when the mix changes. Fix
both modules.

**Cross-module correlation.** Correlate the group means of z between modules,
over the groups they share. A positive correlation means two modules miss in
the same direction in the same groups, a shared effect that the joint
group-level model should own. A negative one is a cancelling error at group
level. With G groups, a correlation has a standard error of roughly
1/√(G − 1), so read only large values.

**Group-shared term.** A claim that correctly includes a shared group-level
effect with variance τ² over unit variance σ² still produces within-group z
correlation τ²/(τ² + σ²). Compare `group_shared` with `implied_shared`, the
value the claim itself implies. A group-level term missing from the claim
shows as `mean_z2` above 1 together with `group_shared` above
`implied_shared`. A double-counted term shows as `mean_z2` below 1 with
`group_shared` below `implied_shared`. Fit the term in the joint group-level
model (module-contract.md).

The estimator is the one-way ANOVA intraclass correlation,
(MSB − MSW) / (MSB + (n₀ − 1)·MSW), with n₀ the adjusted mean group size. It
is invariant to the scale and the common bias of z. Its standard deviation is
roughly ρ√(2/G), so with few groups only large differences from
`implied_shared` mean anything. An estimator built from the mean of squared
group means instead reads a scale error as a group term: for pairs of
independent z with scale s = 1.3, it returns 0.69 in expectation where the true
correlation is 0.

**Variance share.** Rerunning the composition with module m's draws frozen at
their per-unit mean gives share_m = 1 − Var_frozen / Var_full. This is a
heuristic. It is not a variance decomposition and can be negative when modules
interact. For a decomposition, compute Sobol first-order and total indices
(Sobol' 2001) by nested simulation: outer draws of module m, inner draws of the
rest. Treat jointly drawn inputs, such as the shared group-level effects, as
one input; Sobol indices assume independent inputs.

Tested: these functions were run on simulated records (output below).

```python
import numpy as np
import pandas as pd


def anova_icc(z: pd.Series, group: pd.Series) -> float:
    """One-way ANOVA intraclass correlation: (MSB - MSW) / (MSB + (n0 - 1) MSW)."""
    g = z.groupby(group)
    n_g, means = g.size(), g.mean()
    N, G = len(z), len(n_g)
    msb = (n_g * (means - z.mean()) ** 2).sum() / (G - 1)
    msw = ((z - group.map(means)) ** 2).sum() / (N - G)
    n0 = (N - (n_g ** 2).sum() / N) / (G - 1)
    return (msb - msw) / (msb + (n0 - 1) * msw)


def _row(d: pd.DataFrame, intervals) -> dict:
    z = (d["realised"] - d["mean"]) / d["sd"]
    row = {
        "mean_z": z.mean(),
        "mean_z2": (z ** 2).mean(),
        "z_var": z.var(ddof=1),
        "median_abs_z": z.abs().median(),
        "inside_50%": d["pit"].between(0.25, 0.75).mean(),
        "ms_ratio": ((d["realised"] - d["mean"]) ** 2).mean() / (d["sd"] ** 2).mean(),
        "group_shared": anova_icc(z, d["group"]),
        "implied_shared": (d["sd_group"] ** 2 / d["sd"] ** 2).mean(),
    }
    for level in intervals:
        lo, hi = (1 - level) / 2, (1 + level) / 2
        row[f"outside_{level:.0%}"] = ((d["pit"] < lo) | (d["pit"] > hi)).mean()
    return row


def component_table(records, intervals=(0.80, 0.95), n_boot=500, seed=0):
    """One row per module, with group-bootstrap 90% intervals.

    records columns: module, group, realised, mean, sd, sd_group, pit.
    `mean` and `sd` summarise the module's claim; `sd_group` is the part of
    the claimed sd that is shared within a group (0 if none); `pit` is the
    claim's CDF at the realised value.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for module, d in records.groupby("module"):
        groups = d["group"].unique()
        point = _row(d, intervals)
        by_group = {g: d[d["group"] == g] for g in groups}
        boot = []
        for _ in range(n_boot):
            pick = rng.choice(groups, size=len(groups), replace=True)
            # Relabel so a group drawn twice counts as two groups.
            sample = pd.concat(by_group[g].assign(group=i) for i, g in enumerate(pick))
            boot.append(_row(sample, intervals))
        boot = pd.DataFrame(boot)
        row = {"module": module, "units": len(d), "groups": len(groups)}
        for key, value in point.items():
            row[key] = value
            row[f"{key}_lo"], row[f"{key}_hi"] = boot[key].quantile([0.05, 0.95])
        rows.append(row)
    return pd.DataFrame(rows).set_index("module")


def cross_module_correlation(records) -> pd.DataFrame:
    """Correlation between modules of group-mean z, over groups they share."""
    z = (records["realised"] - records["mean"]) / records["sd"]
    group_means = z.groupby([records["group"], records["module"]]).mean().unstack("module")
    return group_means.corr()
```

Tested output, on simulated records (12 groups of 200 units, NumPy seed 1, 200
bootstrap replicates):

| Module | Simulated as | `mean_z2` | `median_abs_z` | `group_shared` (90% interval) | `implied_shared` |
|---|---|---|---|---|---|
| a | error sd 1.3 × claim | 1.70 | 0.88 | 0.00 (0.00, 0.00) | 0 |
| b | error sd 0.7 × claim | 0.48 | 0.46 | 0.00 (0.00, 0.00) | 0 |
| c | shared variance 0.5, claimed correctly | 0.95 | 0.65 | 0.51 (0.26, 0.63) | 0.5 |
| d | shared variance 0.5, missing from claim | 1.54 | 0.84 | 0.34 (0.18, 0.44) | 0 |

Modules a and b would cancel in a sum. Module c is calibrated: its
`group_shared` matches `implied_shared`. Module d shows the missing group term:
`mean_z2` above 1 and `group_shared` above `implied_shared`.

## Pipeline SBC against per-module SBC

Pipeline SBC simulates the whole generative chain from the joint prior, runs
every module with propagated draws exactly as in production, and ranks the
generating values.

Under a cut, the downstream distribution is the cut distribution. It is not the
Bayesian posterior of the joint model, so SBC uniformity is not guaranteed for
downstream quantities, and uniformity does not show that nothing was lost. In
the linear-Gaussian case the cut's ranks are uniform even though feedback is
discarded. Upstream quantities are inferred from upstream data alone, so their
ranks stay uniform under a cut; a departure there is a bug.

Read pipeline SBC as a ladder:

| Per-module SBC | Pipeline, upstream fixed at generating values | Pipeline, upstream propagated | Reading |
|---|---|---|---|
| Uniform | Departs | — | Interface bug: units, alignment, draw pairing |
| Uniform | Uniform | Upstream ranks depart | Bug in the upstream module as run in the pipeline |
| Uniform | Uniform | Downstream ranks piled at both ends | Check against the reference cut computation; plug-in means and broken pairing are the usual cause |
| Uniform | Uniform | Uniform | No fault detected under the assumed model |

Two further checks complete the picture:

- **Against a reference cut computation.** On the same simulated datasets,
  compute the cut distribution independently: Plummer's (2015)
  multiple-imputation / two-stage nested MCMC, or an analytic cut in a
  conjugate case. The pipeline's downstream quantiles should match it within
  Monte Carlo error. This is the test of the propagation code.
- **Against the joint fit.** Where a joint fit is feasible, compare the width
  and calibration of cut and joint downstream distributions on simulated data.
  Information lost by cutting shows as width. A large loss is a reason to
  reconsider the cut.

SBC checks computation under the assumed model. It says nothing about whether
the model fits real data; that is the job of the predictive checks and the
backtest.

## Tests

Tests confirm that the code does what the register says. They do not pin
fitted values, which change whenever data arrive.

**Realisation tests.** For each measured or cited input, perturb it by a known
amount and check that the draws move as the contract says.

```python
from dataclasses import replace

import numpy as np
import pytest


def test_measured_sd_reaches_draw(module, state, inputs):
    base = module.draw(state, inputs, upstream=None, rng=np.random.default_rng(0))
    widened = replace(state, group_sd=state.group_sd * 2)
    moved = module.draw(widened, inputs, upstream=None, rng=np.random.default_rng(0))
    # Draw variance = group_sd**2 + unit_sd**2 in this module, so doubling
    # group_sd gives this analytic variance ratio.
    expected = (4 * state.group_sd**2 + state.unit_sd**2) / (state.group_sd**2 + state.unit_sd**2)
    observed = moved.var(axis=0).mean() / base.var(axis=0).mean()
    # Tolerance: Monte Carlo SE of a variance ratio at the test's draw count.
    assert observed == pytest.approx(expected, rel=4 * np.sqrt(2 / base.shape[0]))
```

Also check that the realised spread of draws equals the declared input within
Monte Carlo error. A quantity can reach the code and be overwritten later.

**Switch tests.** For every config switch, assert that toggling it changes the
output. A switch that changes nothing is a silent no-op.

**SBC as a test.** Run a short SBC (tens of replicates) in continuous
integration to catch gross failures; run the full version before releases.
Keep failed replicates in the record.

**Contract tests.** `draw` and `claim` agree on the same inputs; `measure`
ignores records dated after the origin (feed it a future record and assert the
state is unchanged).

## Sources

- Talts, S., Betancourt, M., Simpson, D., Vehtari, A. and Gelman, A. (2018).
  Validating Bayesian inference algorithms with simulation-based calibration.
  arXiv:1804.06788.
- Modrák, M., Moon, A. H., Kim, S., et al. (2025). Simulation-based
  calibration checking for Bayesian computation: the choice of test quantities
  shapes sensitivity. *Bayesian Analysis* 20, 461–488. doi:10.1214/23-BA1404.
- Sobol', I. M. (2001). Global sensitivity indices for nonlinear mathematical
  models and their Monte Carlo estimates. *Mathematics and Computers in
  Simulation* 55, 271–280. doi:10.1016/S0378-4754(00)00270-6.
- Säilynoja, T., Bürkner, P.-C. and Vehtari, A. (2022). Graphical test for
  discrete uniformity and its applications in goodness-of-fit evaluation and
  multiple sample comparison. *Statistics and Computing* 32, 32.
  doi:10.1007/s11222-022-10090-6.
- Plummer, M. (2015). Cuts in Bayesian graphical models. *Statistics and
  Computing* 25, 37–43. doi:10.1007/s11222-014-9503-z.

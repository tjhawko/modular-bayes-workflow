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
4. Pipeline SBC compared with per-module SBC: does composition preserve
   calibration?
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
- **Simulate the shared group-level effects from the joint model's prior**
  when the module takes them as inputs, so replicates have the group structure
  the module will meet.
- **Use the module's own simulator for data, plus an independent
  implementation where practical.** A shared bug in simulator and likelihood
  passes SBC.
- **Non-MCMC modules.** For a closed-form or bootstrap estimator, rank the
  generating value among the module's stated uncertainty draws. The same
  uniformity test applies; non-uniform ranks mean the stated uncertainty is
  wrong.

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

A latent module with no realised quantity of its own gets SBC only. Its
predictive check happens through the nearest downstream module that observes
it; record that dependency in the register.

## The component calibration table

One row per module, computed from `check` records on held-out groups. It finds
errors that cancel in the composed output.

| Column | Definition | Calibrated value | What a departure means |
|---|---|---|---|
| `z_var` | Variance of z = (realised − claimed mean) / claimed sd | 1 | Above 1: claim too narrow. Below 1: too wide |
| `median_abs_z` | Median of \|z\| | 0.674 (standard normal upper quartile) | Core too narrow or too wide, separately from the tails |
| `outside_80%`, `outside_95%` | Share of PITs outside the central interval | 0.20, 0.05 | Tails too thin (above) or too heavy (below) |
| `ms_ratio` | Mean squared error over mean claimed variance | 1 | As `z_var`, weighted towards high-variance units |
| `group_shared` | Within-group correlation of z | 0 | A group-level term missing from the claim, or double-counted |
| `var_share` | Share of the composed output's predictive variance from this module | — | Which modules matter; a large share with a bad row is the first fix |

`z_var` and `ms_ratio` differ when the claim's errors depend on the claimed
scale: `ms_ratio` is dominated by the units with the widest claims.

**Cancelling errors** show up as one module with `z_var` above 1 and another
below 1 while the composed output looks calibrated. That composed result is an
accident of the current mix of units and will fail when the mix changes. Fix
both modules.

**Group-shared term.** If z for units in a group are equicorrelated with
correlation ρ and unit variance, the group mean of z has expected square
ρ + (1 − ρ)/n_g. The estimator below inverts that. A positive ρ means the
module omits a shared group-level effect; fit it in the joint group-level
model (module-contract.md). A positive ρ also means the effective sample size
for every other column is close to the number of groups.

**Variance share.** Rerun the composition with module m's draws replaced by
their per-unit mean. Then share_m = 1 − Var_frozen / Var_full for the composed
output. Shares need not sum to 1 when modules interact.

Tested: this function was run on simulated records (output below).

```python
import numpy as np
import pandas as pd


def component_table(records: pd.DataFrame, intervals=(0.80, 0.95)) -> pd.DataFrame:
    """One row per module.

    records columns: module, group, realised, mean, sd, pit.
    `mean` and `sd` summarise the module's claim; `pit` is the claim's CDF
    at the realised value.
    """
    rows = []
    for module, d in records.groupby("module"):
        z = (d["realised"] - d["mean"]) / d["sd"]
        by_group = z.groupby(d["group"])
        n_g = by_group.size()
        # Equicorrelated unit-variance z: E[mean_g^2] = rho + (1 - rho) / n_g.
        multi = n_g > 1
        rho = ((by_group.mean()[multi] ** 2 - 1 / n_g[multi])
               / (1 - 1 / n_g[multi])).mean()
        row = {
            "module": module,
            "units": len(d),
            "groups": d["group"].nunique(),
            "z_var": z.var(ddof=1),
            "median_abs_z": z.abs().median(),
            "ms_ratio": ((d["realised"] - d["mean"]) ** 2).mean() / (d["sd"] ** 2).mean(),
            "group_shared": rho,
        }
        for level in intervals:
            lo, hi = (1 - level) / 2, (1 + level) / 2
            row[f"outside_{level:.0%}"] = ((d["pit"] < lo) | (d["pit"] > hi)).mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("module")
```

Tested output, on simulated records (12 groups of 200 units, NumPy seed 1): a module whose true error sd
is 1.3 times its claim gives `z_var` 1.70 and `median_abs_z` 0.88; one at 0.7
times gives 0.48 and 0.46; a calibrated module with a shared term of 0.5 gives
`z_var` 0.95 and `group_shared` 0.46. The first two would cancel in a sum.

Report the table with the number of units and groups in every row. Uncertainty
in each column should be computed with groups as the sample size when
`group_shared` is above 0; a group bootstrap is the simplest way.

## Pipeline SBC against per-module SBC

Pipeline SBC simulates the whole generative chain from the joint prior, runs
every module with propagated draws exactly as in production, and ranks the
generating values of downstream quantities.

Read it as a ladder:

| Per-module SBC | Pipeline, upstream fixed at generating values | Pipeline, upstream propagated | Reading |
|---|---|---|---|
| Uniform | Departs | — | Interface bug: units, alignment, draw pairing |
| Uniform | Uniform | Ends piled up | Upstream uncertainty dropped (plug-in, broken pairing) |
| Uniform | Uniform | Mild departure | Expected cost of cutting feedback; size it against the joint model on simulated data |
| Uniform | Uniform | Uniform | Composition preserves calibration under the assumed model |

Under a cut, the downstream "posterior" is the cut distribution. It is not the
Bayesian posterior of the joint model, so its ranks need not be uniform even
with correct code. A departure is a measurement of feedback lost by cutting,
to compare with the joint fit where one is feasible. A large departure is a
reason to reconsider the cut.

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
- Säilynoja, T., Bürkner, P.-C. and Vehtari, A. (2022). Graphical test for
  discrete uniformity and its applications in goodness-of-fit evaluation and
  multiple sample comparison. *Statistics and Computing* 32, 32.
  doi:10.1007/s11222-022-10090-6.
- Plummer, M. (2015). Cuts in Bayesian graphical models. *Statistics and
  Computing* 25, 37–43. doi:10.1007/s11222-014-9503-z.

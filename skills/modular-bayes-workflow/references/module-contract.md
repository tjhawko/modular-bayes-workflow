# The module contract

A module is a unit that can be fitted, checked and replaced on its own. Its
contract fixes what it consumes, what it produces, and how it will be judged.
The contract does not depend on the inference library: a PyMC model, a numpyro
model and a closed-form NumPy estimator all meet it the same way.

## Contents

- The four operations
- Basis of every quantity
- Joint for the shared group-level effects, modular for the process
- Propagating upstream draws
- When to cut feedback
- Modules outside PyMC
- Interface checklist

## The four operations

| Operation | Input | Output | Rule |
|---|---|---|---|
| `measure` | Data available before the forecast origin; config | Fitted state (posterior draws, or estimates with their uncertainty) | Uses only groups and records dated before the origin |
| `claim` | Fitted state; inputs for the target units | The predictive distribution of the module's realised quantity | Stated explicitly: a family with parameters, quantiles, or draws |
| `draw` | Fitted state; inputs; upstream draws; a random generator | Draws with a leading sample dimension aligned to upstream | Consistent with `claim`: same distribution when given the same inputs |
| `check` | The claim; the realised value | One record per unit: group, z, PIT, interval flags | Runs only once the realised value exists |

The **realised quantity** is the observable the module's claim is about. Name
it before writing the module. A module whose output is never observed (a
latent component) is checked through SBC and through the realised quantity of
the nearest downstream module that observes it. Record that in the register.

A minimal Python shape:

```python
from dataclasses import dataclass
from typing import Protocol
import numpy as np


@dataclass(frozen=True)
class Claim:
    mean: np.ndarray        # per target unit
    sd: np.ndarray
    draws: np.ndarray       # (sample, unit); used for PIT when not Gaussian


class Module(Protocol):
    name: str
    realised: str           # name of the observed quantity this module claims

    def measure(self, data, origin) -> "State": ...
    def claim(self, state, inputs) -> Claim: ...
    def draw(self, state, inputs, upstream: np.ndarray, rng: np.random.Generator) -> np.ndarray: ...
    def check(self, claim: Claim, realised: np.ndarray, groups: np.ndarray) -> "CheckRecords": ...
```

`measure` takes the origin explicitly. Filtering inside the module by a global
"today" leaks future data into backtests.

## Basis of every quantity

Every number a module uses, other than the data, has exactly one basis.

| Basis | Meaning | Required with it |
|---|---|---|
| **measured** | Estimated by the code from data dated before the origin | The groups it was estimated on; its calibration status |
| **cited** | Taken from a published source | Citation beside the value; the source's date; the population it describes |
| **judgement** | An analyst's choice | Reasoning beside the value; a sensitivity run over a plausible range; a review date |
| **correction** | Fitted to the composed model's past misses | What it compensates for; the suspected cause; a removal test. See corrections-and-fallbacks.md |

Order of preference: measured, cited, judgement. A correction is interim.
Prefer removing or replacing a mis-specified quantity over adding a new
mechanism to offset it. A judgement value that has enough past groups behind it
becomes measured; move it.

A measured spread enters the claim with its estimation uncertainty: a
posterior over the standard deviation, or a predictive t with G − 1 degrees of
freedom when it is estimated from G groups. A plug-in estimate from few groups
makes early claims too narrow.

Priors are quantities too. A prior elicited from a source is cited; one chosen
by hand is judgement. See `prior-elicitation` for elicitation itself.

## Joint for the shared group-level effects, modular for the process

Units in the same group (one event, season, site or batch) often share an
error. When several modules each carry such a group-level effect, fit those
effects together:

1. Build one small hierarchical model whose data are the past groups' realised
   group-level deviations for every module.
2. Estimate the effects' spreads, their correlation matrix, and which module
   owns each shared component. With few groups, use a prior on the correlation
   (an LKJ prior, for example) and report its posterior width.
3. In the simulator, draw the shared effects jointly, once per simulation.
   Pass each module its slice.
4. Run the modular process on top: combinatorial counting, sequential
   updating, thresholds and other steps that need not be differentiable.

Why: when each module measures its own shared term, the same group-level
movement appears in two modules (double-counted) or in neither (dropped), and
the correlation between modules is never measured. The composed output is then
miscalibrated in a way no single module check reveals, and a correction gets
fitted to cover it.

Stay modular when:

- a step is non-differentiable or combinatorial and cannot sit inside the
  joint model;
- sequential updating must run fast (many updates per hour, per unit);
- modules draw on heterogeneous data sources with different coverage or
  trust;
- a well-specified module needs protection from a misspecified one (cut the
  feedback, below).

The joint group-level model is itself a module: it has a contract, SBC, and a
row per quantity in the register.

## Propagating upstream draws

Downstream modules consume upstream uncertainty in one of two ways.

**Simulation only.** The downstream module has no fitted parameters that
depend on upstream output. Pass the upstream draw array; downstream draw `s`
uses upstream draw `s`. Keep the sample index aligned through every step.
Shuffling, sorting or resampling one module's draws independently destroys
the joint structure.

**Fitted downstream.** The downstream module is fitted on data that include
upstream outputs. Fit it once per upstream draw for a subset of `M` upstream
draws, then pool the downstream draws across fits. This is the multiple
imputation pattern (Rubin 1987), and the multiple-imputation / two-stage nested
MCMC approximation to the cut distribution described by Plummer (2015). Each inner fit must pass its own
diagnostics. Choose `M` by checking that the pooled downstream quantiles are
stable when `M` doubles; record `M` in the run manifest.

Pitfalls:

- Plugging in upstream posterior means drops upstream variance. Pipeline SBC
  shows this as ranks piled at both ends (posterior too narrow).
- Different draw counts across modules. Run every module at the same draw
  count, or thin the longer arrays to the shortest. Resampling with replacement
  duplicates draws and understates Monte Carlo error; if it cannot be avoided,
  record it in the run manifest. Keep the pairing fixed thereafter.
- Shared random generator state. Spawn independent child generators per module
  (`np.random.SeedSequence.spawn`) so a change in one module's draw count does
  not change another's draws.

## When to cut feedback

A full joint model lets downstream data update upstream parameters. A cut stops
that flow: upstream parameters are inferred from upstream data only (Plummer
2015; Jacob et al. 2017).

Cut when:

- the downstream module is suspected misspecified and would bias upstream
  parameters that are well identified by their own data;
- the upstream module is reused by several downstream modules and must mean
  the same thing in each;
- the joint model is computationally out of reach.

Keep feedback when downstream data carry trustworthy information about
upstream parameters. Cutting discards it. The effect on downstream uncertainty
has no fixed sign: check it on simulated data, comparing cut and joint fits
where the joint is feasible.

A cut distribution is not a Bayesian posterior of the joint model. Pipeline
SBC ranks for downstream quantities are therefore not guaranteed uniform, and
uniform ranks do not show that nothing was lost. Upstream ranks stay uniform
under a cut. Test the propagation code against a reference cut computation,
and measure information lost by cutting as width against the joint fit. See
modular-checks.md.

## Modules outside PyMC

The contract is library-free.

- **numpyro or Stan.** `measure` runs inference and returns draws. Diagnose
  them with ArviZ after conversion (`arviz-diagnostics`). SBC follows the same
  procedure.
- **NumPy simulators and closed-form estimators.** `measure` returns point
  estimates with their sampling uncertainty (asymptotic, bootstrap or t
  intervals). State which in the register. A group bootstrap with fewer than
  about 20 groups undercovers; prefer a hierarchical posterior or t intervals.
  Check the stated uncertainty with a coverage simulation (modular-checks.md).
  A point estimate with no uncertainty is a modelling choice; record its basis
  as judgement until a check shows its uncertainty is negligible against the
  claim's spread.
- **Mixed pipelines.** Convert draws at module boundaries into one array
  convention (sample dimension first, named unit dimension). Check alignment by
  unit identifiers. Equal lengths do not prove alignment.

## Interface checklist

- Units of every input and output declared and checked at the boundary.
- Unit identifiers carried with every array; joins by identifier.
- Sample dimension aligned across modules; draw counts recorded.
- Each module's realised quantity named, with its source and as-of date.
- Every quantity has one basis and a register row.
- `measure` takes the origin as an argument.

## Sources

- Plummer, M. (2015). Cuts in Bayesian graphical models. *Statistics and
  Computing* 25, 37–43. doi:10.1007/s11222-014-9503-z.
- Jacob, P. E., Murray, L. M., Holmes, C. C. and Robert, C. P. (2017). Better
  together? Statistical learning in models made of modules. arXiv:1708.08719.
- Rubin, D. B. (1987). *Multiple Imputation for Nonresponse in Surveys*.
  Wiley.

---
name: modular-bayes-workflow
description: >-
  Build, check and document Python Bayesian models (PyMC, ArviZ) made of separately fitted modules
  composed by simulation (modular Bayes, cutting feedback). Use when a forecast
  or estimate comes from a pipeline of sub-models whose draws feed one another;
  when deciding what to fit jointly and what to keep modular; when propagating
  upstream posterior draws into downstream modules; when checking calibration
  of a multi-part model, module by module and then composed; when running
  temporal backtests over few groups or events; when a scale or shift fitted to
  past misses is proposed; or when writing an assumptions register for a
  simulation pipeline. Python: PyMC first, also numpyro and plain NumPy
  simulators.
license: MIT
metadata:
  version: "0.1.0"
---

# Modular Bayesian workflow

A modular model splits one predictive problem into modules. Each module is
fitted on its own data and states a predictive distribution for a quantity
that is later observed. A simulator composes the modules by passing draws
downstream. The composed output inherits every module's errors, and errors in
opposite directions can cancel in an end-to-end check. This skill covers what
generic Bayesian workflow guidance leaves out for that structure: the contract
each module meets, how draws cross module boundaries, how to check modules
before the composition, and how to keep the model honest when only a few
groups (events, seasons, sites) are available for checking.

## Defer to the PyMC Labs skills for generic practice

Use these skills, when installed, for anything inside a single module.

| Task inside one module | Skill and reference |
|---|---|
| Likelihoods, priors, parameterisation, fitting | `pymc-modeling` (`references/workflow.md`) |
| Simulated-data experiments, SBC procedure, test layers | `pymc-modeling` (`references/model-testing.md`) |
| Posterior predictive checks, prediction graphs | `pymc-modeling` (`references/predictive-checks.md`) |
| Prior elicitation, prior predictive, sensitivity | `prior-elicitation` (`references/elicitation.md`) |
| R-hat, ESS, MCSE, divergences, PIT plots | `arviz-diagnostics` (`references/diagnostics.md`) |
| LOO, grouped and temporal validation, scores | `arviz-diagnostics` (`references/model_evaluation.md`) |

Without those skills, read Gelman et al. (2020) for the same ground.

## Route to the references

| When working on | Reference |
|---|---|
| Declaring a module, basis of each quantity, what to fit jointly, propagating draws, cutting feedback | [Module contract](references/module-contract.md) |
| Module SBC and PPC, the component calibration table, pipeline SBC, tests | [Modular checks](references/modular-checks.md) |
| Backtests over few groups, forecast origins, burn-in, date filters | [Temporal backtests](references/temporal-backtests.md) |
| A fitted scale or shift on the composed output; missing inputs | [Corrections and fallbacks](references/corrections-and-fallbacks.md) |
| Assumptions register, run manifest, workflow log | [Documentation](references/documentation.md) |

Code snippets in the references are illustrative unless marked tested.
Values in angle brackets (`<0.xx>`, `<n>`) are placeholders.

## Design principle: joint for the shared group-level effects, modular for the process

Several modules often carry an effect shared by every unit in a group (one
event, season or site). Fit those group-level effects together, in one small
hierarchical model on past groups. The joint fit measures their spreads, their
correlations, and which module owns each shared part. The simulator then draws
the shared effects jointly, once per simulation, and runs the modular process
on top: combinatorial counting, fast sequential updates, any step that need
not be differentiable.

Composing separately measured shared terms double-counts some and drops
others, and leaves their correlation unmeasured. Corrections creep in at that
gap.

Stay modular when a step is non-differentiable or combinatorial, when
sequential updating must be fast, when modules use heterogeneous data sources,
or when a good module needs protection from a misspecified one (cutting
feedback, Plummer 2015; Jacob et al. 2017).

## Core rules

1. **Every module meets one contract.** It declares `measure` (fit from data,
   out of sample for the group it serves), `claim` (its stated predictive
   distribution for a realised quantity), `draw` (samples for downstream
   modules) and `check` (claim against realisation). Every quantity it uses
   has a **basis**: measured, cited, judgement or correction.
2. **Prefer measured, then cited, then judgement.** A cited value carries its
   source beside it. A judgement value lives in config with its reasoning and
   a sensitivity run.
3. **Prefer the cause to a correction.** A scale or shift fitted to residuals
   of the composed output is a correction. Out-of-sample recalibration is
   legitimate statistics; this skill treats it as interim because it hides
   which module is wrong. Name it, record what it compensates for, propagate
   its uncertainty, track the cause, and replace it with a fix in the module
   the evidence names.
4. **Check modules alone, then the composition.** Run SBC and a predictive
   check per module against its own realised quantity. Build the component
   calibration table. Only then score end to end.
5. **Propagate draws, never point estimates.** Downstream modules consume
   upstream draws index by index. Plug-in means understate uncertainty.
6. **Backtests use one group per forecast origin and past-only inputs.** The
   first groups are training-only. Every input is filtered by the date it
   became available. Measured spreads carry their estimation uncertainty.
7. **Backtests set a floor.** The model must not be overconfident. Report the
   core and the tails separately. Do not tune parameters to backtest scores.
8. **Missing inputs raise.** Avoid fallbacks. Where one is unavoidable, it
   logs loudly and is counted in the run manifest.
9. **Tests check that inputs reach draws.** Realisation tests and SBC replace
   tests that pin fitted values.
10. **The register comes from the code.** One row per quantity, generated, so
    it cannot drift from what runs.

## The loop

Adapted from the ten-step loop of bayes-workflow-r (Moreh 2026, MIT), which
follows Gelman et al. (2020).

| Step | Action | Detail |
|---|---|---|
| 1 | Decompose: name the modules, each module's realised quantity, the interfaces and units, and the shared group-level effects | module-contract.md |
| 2 | Declare the contract and the basis of every quantity | module-contract.md |
| 3 | Priors and prior predictive per module | `prior-elicitation` |
| 4 | Fit each module (PyMC, numpyro or a NumPy estimator) | `pymc-modeling` |
| 5 | Diagnose each module's computation | `arviz-diagnostics` |
| 6 | Check each module: SBC, then its claim against its own realised quantity on held-out groups | modular-checks.md |
| 7 | Compose: propagate draws; compare pipeline SBC with per-module SBC | modular-checks.md |
| 8 | Build the component calibration table; look for cancelling errors | modular-checks.md |
| 9 | Temporal backtest of the composed output: core, tails, floor | temporal-backtests.md |
| 10 | Fix the module the evidence names; update register and log; repeat | corrections-and-fallbacks.md |

Steps 6 to 9 send work back to steps 1 to 4. A failed component check names
the module to revise.

## Gates

Do not make the claim on the left until the check on the right has run and
passed. Say so plainly when it has not.

| Claim | Check that must pass first |
|---|---|
| A module is ready to compose | Contract declared; every quantity has a basis and, for cited values, a source |
| A module's posterior is usable | Computation diagnostics pass (see thresholds below) |
| A module is calibrated | Module SBC ranks lie within a simultaneous ECDF band, and the module's claim passes its own predictive check on held-out groups |
| The composition is correct | Pipeline SBC compared with per-module SBC; downstream draws match a reference cut computation; component table reviewed for cancelling and shared errors |
| A forecast is reportable | Temporal backtest with past-only inputs; tail rates not above nominal beyond sampling error, each reported with its effective sample size and minimum detectable rate |
| A correction is acceptable for now | Register row naming what it compensates for, the suspected cause, and the test that will show it can be removed |
| A run is valid | Run manifest shows every fallback that fired; none fired unrecorded |

Thresholds and their sources:

- **R-hat below 1.01 and bulk and tail ESS above 400.** Vehtari et al. (2021)
  recommend these for rank-normalised split R-hat with four chains (ESS of 100
  per chain). They screen; they do not certify.
- **SBC and PIT uniformity.** Judge ECDFs against the simultaneous band of
  Säilynoja et al. (2022) at the stated level (95% by convention). Pointwise
  bands overstate departures across many ranks.
- **Tail rates.** Compare the rate outside a central interval with its nominal
  rate using an exact binomial test on the effective sample size
  N / (1 + (n − 1)·ρ*), where ρ* is the within-group correlation of the tail
  indicator. Report the minimum detectable rate beside each result; with few
  groups a pass is weak evidence (temporal-backtests.md).
- **Core.** The share of PITs inside the central 50% interval is 0.50 for any
  calibrated claim. For a Gaussian claim, median |z| is 0.674 (the standard
  normal upper quartile). Larger means a core too narrow.
- **Variance of z.** Under calibration its sampling SE is about
  √(2/(n−1) + κ/n), with κ the excess kurtosis of z (0 for Gaussian z) and n
  the effective sample size.

State any other threshold with its source, or with the calculation behind it.

## The workflow log

Keep `workflow-log.md` in the project, one dated entry per pass round the loop
(format adapted from bayes-workflow-r). Three lines: what changed and in which
module; which check ran and what it showed; what comes next. Record every
correction added or removed, and every fallback that fired. See
[Documentation](references/documentation.md) for the format and the register.

## Sources

- Gelman, A., Vehtari, A., Simpson, D., et al. (2020). Bayesian workflow.
  arXiv:2011.01808.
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
- Jacob, P. E., Murray, L. M., Holmes, C. C. and Robert, C. P. (2017). Better
  together? Statistical learning in models made of modules. arXiv:1708.08719.
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B. and Bürkner, P.-C.
  (2021). Rank-normalization, folding, and localization: an improved R-hat for
  assessing convergence of MCMC. *Bayesian Analysis* 16, 667–718.
  doi:10.1214/20-BA1221.
- Moreh, C. (2026). bayes-workflow-r. github.com/CGMoreh/bayes-workflow-r (MIT).

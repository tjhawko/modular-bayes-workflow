# Corrections and fallbacks

Both are ways a pipeline produces output that its modules do not justify. A
correction recalibrates the composed output against past results. A fallback substitutes a
value when an input is missing. Each hides a fault the checks should expose.

## Contents

- What counts as a correction
- Why this skill prefers a cause to a correction
- Rules for an interim correction
- Replacing a correction
- Fallbacks
- The run manifest

## What counts as a correction

A correction is a quantity fitted to residuals of the composed output, as
opposed to a module's own realised quantity. Typical forms:

- a scale on the composed predictive spread, fitted so backtest coverage hits
  nominal;
- a shift on the composed mean, fitted to the average past error;
- a per-stratum inflation chosen after seeing which strata missed;
- a floor or cap on a module's spread, set from backtest tails.

A measured quantity becomes a correction when it is re-estimated on composed
residuals. The test: would the value change if a different module's error
changed? If yes, it is a correction.

The joint group-level model's spreads and correlations are not corrections.
They are fitted to the modules' own realised group-level deviations, each
owned by a module.

## Why this skill prefers a cause to a correction

Out-of-sample recalibration of a forecast is statistically legitimate:
conformal prediction (Vovk et al. 2005) and ensemble model output statistics
(Gneiting et al. 2005) are established methods. This skill takes a design
stance: in a modular model, fix the cause in the module the evidence names,
because a recalibration of the composed output hides which module is wrong.

- It absorbs every module's error at once, including errors that cancel. The
  component table stops showing them.
- It is fitted on few groups, so it carries the idiosyncrasies of those
  groups into the next one.
- It holds only while the mix of errors holds. When a module improves, the
  correction over-adjusts.
- It double-counts uncertainty that a module later learns to claim.
- It records no cause, so the cause is never fixed.

## Rules for an interim correction

A correction may stand while its cause is investigated, under these rules:

1. **Named.** It has its own config key and register row with basis
   `correction`. It never hides inside a module's measured parameter.
2. **States what it compensates for.** The register row names the symptom (for
   example, "composed 95% tail rate <0.xx> over <n> scored groups") and the
   suspected cause (for example, "group-level effect of module B fitted
   separately from module C's").
3. **Measured out of sample, with its uncertainty.** Estimated per origin from
   earlier groups only, like every other measured quantity. A correction
   fitted on few groups propagates its own estimation uncertainty into the
   claim (a posterior over the scale, for example), the same as any measured
   spread.
4. **Tracked.** It links to an open work item for the cause.
5. **Removable.** The register names the test that will show it can go: the
   component-table row or backtest figure that should return to calibrated
   when the cause is fixed.
6. **Reported.** Every backtest is reported with and without it.

## Replacing a correction

1. Read the component table. Find the module rows that depart, and their
   `var_share`.
2. Check `group_shared` against `implied_shared`. `group_shared` above the
   implied value together with `mean_z2` above 1 means a group-level effect is
   missing from the claim or fitted in isolation. Check the cross-module
   correlation matrix for the module that shares it. Move the effect into the
   joint group-level model (module-contract.md).
3. Check for cancelling rows. Fix both modules; fixing one alone makes the
   composed result worse until the other is fixed.
4. Prefer removing or replacing the mis-specified quantity over adding a new
   mechanism to offset it.
5. Remove the correction in the same change that fixes the cause. Re-run the
   backtest without it. Record both results in the workflow log.

## Fallbacks

A fallback is a second path taken when the first one's input is missing: a
default spread when a module has too few groups, a prior mean when a measured
value is absent, an all-rows estimate when a filter returns nothing.

Fallbacks are harmful because:

- they run silently, so a broken input looks like a working one;
- the fallback path is rarely tested or calibrated;
- an all-rows or global fallback often leaks future data into backtests;
- a chain of fallbacks makes the effective rule for a quantity unknowable.

The rule: one rule per quantity, and a missing input raises.

```python
def group_spread(history, origin):
    past = history[history["date"] < origin]
    if past["group"].nunique() < MIN_GROUPS:   # MIN_GROUPS: config, with reason
        raise InsufficientHistory(f"{past['group'].nunique()} groups before {origin}")
    return estimate_spread(past)
```

Where a fallback is unavoidable (a live run cannot stop for one missing
input):

- it logs at warning level or above, naming the quantity, the units affected
  and the value used;
- it increments a counter written to the run manifest;
- it has a register row and a test that exercises it;
- the run summary reports the count; a backtest with any fallback fired is
  reported as such.

## The run manifest

Each run writes a manifest beside its outputs. A run without one is invalid.

A schema with placeholders (JSON once the placeholders are filled):

```text
{
  "run_id": "<timestamp>-<short-hash>",
  "code_version": "git commit hash",
  "config_hash": "sha256 of the resolved config",
  "origin": "<YYYY-MM-DD>",
  "inputs": [{"name": "input_a", "vintage": "<YYYY-MM-DD>", "rows": <n>}],
  "seeds": {"root": <seed>},
  "draws": {"module_a": <n>, "module_b": <n>, "imputations": <M>},
  "corrections_active": [{"name": "composed_scale", "value": <x.xx>}],
  "fallbacks_fired": [{"name": "spread_default", "count": <n>, "units": ["<unit_id>", "..."]}],
  "switches": {"joint_group_effects": true}
}
```

Validate the manifest at the end of each run: every switch value resolved to
the type declared (a YAML `on`/`off` read as a boolean is a known trap), every
correction listed, every fallback counted.

## Sources

- Vovk, V., Gammerman, A. and Shafer, G. (2005). *Algorithmic Learning in a
  Random World*. Springer.
- Gneiting, T., Raftery, A. E., Westveld, A. H. and Goldman, T. (2005).
  Calibrated probabilistic forecasting using ensemble model output statistics
  and minimum CRPS estimation. *Monthly Weather Review* 133, 1098–1118.
  doi:10.1175/MWR2904.1.

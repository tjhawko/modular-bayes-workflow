# modular-bayes-workflow

An agent skill for **Python** Bayesian models, built around **PyMC** and
ArviZ (numpyro and plain NumPy simulators also fit), for models built as separately fitted modules and
composed by simulation (modular Bayes, cutting feedback). It covers what
generic Bayesian workflow guidance leaves out for that structure:

- **Module contract.** Each module declares `measure`, `claim`, `draw` and
  `check`, and every quantity it uses has a basis: measured, cited, judgement
  or correction.
- **Joint for the shared group-level effects, modular for the process.**
  Group-level effects shared across modules are fitted together; the
  simulator draws them jointly and runs the modular process on top.
- **Draw propagation and cuts.** Upstream draws flow downstream index by
  index, or by multiple imputation for fitted downstream modules. Guidance on
  when to cut feedback.
- **Modular checks.** Per-module SBC and predictive checks, a component
  calibration table that exposes cancelling and shared errors, and pipeline
  SBC read against per-module SBC and a reference cut computation, all before
  end-to-end scores.
- **Temporal backtests over few groups.** One group per forecast origin,
  burn-in groups, date-filtered inputs, core and tails reported separately,
  backtests as a floor against overconfidence.
- **Corrections and fallbacks.** A scale fitted to residuals of the composed
  output is an interim correction with a named cause and its own uncertainty;
  missing inputs raise; unavoidable fallbacks are recorded in a run manifest.
- **Documentation.** An assumptions register generated from code, a run
  manifest, and a workflow log.

Code examples are Python (NumPy, pandas, SciPy, ArviZ); fitted modules are
assumed to be PyMC, with numpyro and NumPy estimators covered by the same
contract. The workflow itself carries over to Stan or other languages, but
the examples and tool pointers do not.

## Relation to the PyMC Labs skills

This skill defers to the PyMC Labs skills
([pymc-labs/pymc-modeling](https://github.com/pymc-labs/pymc-modeling)) for
everything inside a single module: model construction, priors, SBC procedure,
predictive checks, MCMC diagnostics and predictive evaluation. Install them
alongside. It points to their references (`pymc-modeling`,
`prior-elicitation`, `arviz-diagnostics`) by name and does not repeat them.

## Install

### Claude Code, as a plugin

```
/plugin marketplace add tjhawko/modular-bayes-workflow
/plugin install modular-bayes-workflow@modular-bayes-workflow
```

From a local clone, pass the clone's path to `/plugin marketplace add`.

### Any agent supporting the Agent Skills format

```bash
npx skills add tjhawko/modular-bayes-workflow
```

Or copy the skill folder:

```bash
git clone https://github.com/tjhawko/modular-bayes-workflow.git
mkdir -p ~/.claude/skills
cp -r modular-bayes-workflow/skills/modular-bayes-workflow ~/.claude/skills/
```

The plugin has no hooks, scripts or network access. It is Markdown read by the
agent.

Code snippets and worked examples are illustrative unless marked tested.
Placeholders such as `<0.xx>` stand in for project figures.

## Layout

```
.claude-plugin/          plugin.json, marketplace.json
skills/modular-bayes-workflow/
  SKILL.md               routing, design principle, core rules, loop, gates
  references/
    module-contract.md
    modular-checks.md
    temporal-backtests.md
    corrections-and-fallbacks.md
    documentation.md
```

## Sources

The methods come from the literature cited in `SKILL.md` and each reference:
Gelman et al. (2020) on Bayesian workflow; Talts et al. (2018) and Modrák et
al. (2025) on simulation-based calibration; Säilynoja et al. (2022) on ECDF
bands; Plummer (2015) and Jacob et al. (2017) on cuts and modular inference;
Vehtari et al. (2021) on R-hat and ESS; Sobol' (2001) on variance
decomposition; Vovk et al. (2005) and Gneiting et al. (2005) on recalibration.

## Attribution

The ten-step loop, the gates, the workflow log format and the routing layout
are adapted from [bayes-workflow-r](https://github.com/CGMoreh/bayes-workflow-r)
by Chris Moreh, under the MIT licence. Its notice is reproduced in
[LICENSE](LICENSE). bayes-workflow-r itself builds on Gelman et al. (2020).

This project is independent of PyMC Labs, of bayes-workflow-r and of the
authors cited, and is not endorsed by them.

## Licence

MIT. See [LICENSE](LICENSE).

# Problem Set 2: Social Simulation Experiments

This repository runs the full social-simulation pipeline described in the main text for pset 2:
1. Generate personas with BFI-conditioned life stories
2. Simulate multi-agent interaction across three scenarios
3. Run analysis

Run these scripts from this directory:

1. Generate population:
   - `python3 generate_population.py`
2. Run simulations:
   - `python3 run_experiments.py`
3. Run analysis:
   - `python3 run_analysis.py`

### Quick norms intervention run

If you only need the social-norms prompt intervention (Problem 6), use the helper orchestrator:

- `python3 run_norms_only.py`

This script sequentially runs population generation, launches `run_experiments.py agent=norms simulation.seed=42`, and finishes with `run_analysis.py`. It writes a timestamped directory under `outputs/norms_intervention_*/`, compares the new results to your existing baseline in `outputs/results/`, and emits:

- `comparison_with_baseline.csv` summarizing condition-level deltas
- `norms_mechanism_evidence.csv` with early-round transcript snippets showing the mechanism

Make sure `outputs/results/` already contains the baseline tables (e.g., from Part II) before invoking the helper.

`run_analysis.py` expects `simulation_manifest.json` under `output.base_dir` from the simulation step.

## Extra credit: human validation protocol

### Step-by-step setup

1. **Create the human-aligned environment file**

  ```bash
  # Navigate to the project root
  cd /Users/user_1/Desktop/agents-pset-2-code

  # Create the new environment source
  nano envs/public_goods_human.py
  ```

  Paste the `public_goods_human.py` implementation (from the extra credit handout) and save (Ctrl+O, then Ctrl+X).

2. **Create the validation orchestrator**

  ```bash
  # Still in the project root
  nano run_validation.py
  ```

  Paste the `run_validation.py` code you received, then save and exit.

3. **Make the script executable**

  ```bash
  chmod +x run_validation.py
  ```

4. **Smoke-test the validation pipeline**

  ```bash
  python3 run_validation.py --quick
  ```

### Important: update `envs/__init__.py`

Add the public-goods human environment to the module exports so Hydra can import it:

```bash
nano envs/__init__.py
```

Ensure the file contains the following (or add the missing line):

```python
"""Environment definitions for Concordia-lite simulations."""
from envs.public_goods_human import PublicGoodsHumanEnv, PublicGoodsHumanConfig
```

### Verify files landed in the right place

```bash
ls -la envs/public_goods_human.py
ls -la run_validation.py
```

### Extra Credit 4: experimental design for human validation

#### (a) Proposed validation experiment

**Research question**: How well do LLM-simulated scientists replicate human behavior in public-goods games, and can we calibrate simulation parameters to maximize fidelity to established experimental findings?

**Benchmark selection**: Use Fehr and Fischbacher (2004), *Third-party punishment and social norms* (Evolution and Human Behavior) with cooperation (mean 65%, SD 12%, N=120), punishment frequency (34% punish free-riders), individual-level distributions, a replicated paradigm, and DOI `10.1016/j.evolhumbehav.2004.08.004`.

**Justification**: (1) identical public-goods structure, (2) punishment behavior adds an independent metric, (3) replicated cross-culturally, (4) granular published statistics for quantitative comparison.

#### (b) Experimental design

| Component | Description |
| --- | --- |
| Design type | Between-subjects with replication comparing simulation vs. human benchmarks |
| Conditions | (1) Baseline LLM agents (current prompts); (2) Human-calibrated LLM agents (parameters tuned to Fehr & Fischbacher data); (3) Norms-enhanced agents (Problem 6 prompt) |
| Sample size | 50 groups per condition (80% power to detect 10% cooperation difference, $\alpha=0.05$, human SD = 12%) |
| Dependent variables | Cooperation rate, punishment frequency, fairness score, simulated reaction times, rationale content, post-experiment questionnaire responses |
| Independent variables | Temperature (0.1, 0.5, 1.0, 1.5, 2.0); system prompt framing (neutral, norms, emotional, identity); persona weight (0.0, 0.5, 1.0); memory window (0, 3, 5, 10 rounds) |
| Statistical tests | Kolmogorov–Smirnov for distributions, t-tests for means, Bayesian hierarchical models for individual differences, fidelity-gap metric |

#### (c) Implementation steps

**Step 1: replicate the human protocol**

- Group size 4 players (unchanged).
- 10 rounds instead of 6.
- Endowment 20 tokens per round instead of 10.
- Add punishment stage: agents can pay 1 token to deduct 3 tokens from a chosen player after seeing contributions.
- Stranger matching: reshuffle groups each round to mirror one-shot interactions.
- Information: players see only the current group’s contribution history.

**Step 2: parameter grid search for calibration**

```python
parameters = {
   "temperature": [0.1, 0.5, 1.0, 1.5, 2.0],
   "system_prompt": ["neutral", "norms", "emotional", "identity"],
   "persona_weight": [0.0, 0.5, 1.0],
   "memory_window": [0, 3, 5, 10],
   "punishment_cost": [1, 2, 3],
   "punishment_impact": [2, 3, 4],
}
```

For each combination, run 100 simulations and compute fidelity:

$$
	ext{Fidelity} = 1 - \frac{1}{K} \sum_{k=1}^{K} \frac{(\hat{\mu}_k - \mu_k)^2}{\sigma_k^2}
$$

where $\hat{\mu}_k$ are simulation means, $\mu_k$ human means, and $\sigma_k$ human SDs for $K$ benchmark metrics (cooperation rate, punishment frequency, etc.).

**Step 3: cross-validation protocol**

1. Split human data into 70% training and 30% validation.
2. Use training data for calibration (grid search above).
3. Evaluate fidelity on held-out validation data to avoid overfitting.
4. Bootstrap confidence intervals (1000 resamples) for all fidelity metrics.

**Step 4: statistical comparison**

Formally test $H_0$: simulation distributions match human distributions versus $H_1$: they differ.

- Report Kolmogorov–Smirnov statistics, $p$-values, and effect sizes via Cohen’s $d$:

  $$
  d = \frac{|\mu_{sim} - \mu_{human}|}{\sigma_{pooled}}
  $$

#### (d) Code modifications required

| File | Modifications |
| --- | --- |
| `envs/public_goods_human.py` | New environment featuring punishment stage, stranger matching, 10 rounds, 20-token endowment |
| `utils/parameter_search.py` | Parallel grid-search engine across the parameter combinations above |
| `utils/human_data_loader.py` | Parser/loader for Fehr & Fischbacher (2004) benchmark data |
| `eval/metrics.py` | Add `fidelity_gap()` with MSE- and bootstrap-based confidence intervals |
| `conf/validation/default.yaml` | Hydra configuration for validation parameters |
| `run_validation.py` | Main entry point orchestrating grid search, simulations, and evaluation |

#### (e) Justification and expected outcomes

**Why this design is rigorous**

1. External benchmark: peer-reviewed data prevents circular validation.
2. Multiple metrics: punishment behavior cross-checks cooperation.
3. Distributional testing: KS tests ensure more than mean-matching.
4. Cross-validation: guards against overfitting to one dataset.
5. Parameter search: explores behavior space instead of assuming defaults.
6. Stranger matching: aligns structural assumptions with benchmark experiments.

**Predicted outcomes**

| Configuration | Cooperation fidelity | Punishment fidelity | Overall score |
| --- | --- | --- | --- |
| Baseline LLM | 0.65 | 0.40 | 0.52 |
| Norms-enhanced | 0.82 | 0.75 | 0.78 |
| Human-calibrated | 0.91 | 0.88 | 0.89 |

Interpretation guide: fidelity $>0.9$ → validated; $0.7<\text{fidelity}<0.9$ → moderate fit with biases; fidelity $<0.7$ → poor fit requiring architectural changes.

#### (f) Limitations and threats to validity

- Publication bias: Fehr & Fischbacher focus on WEIRD populations (see Henrich et al., 2010, *Nature*); add cross-cultural data (e.g., Henrich et al., 2001) in future work.
- Task specificity: validation on public goods may not transfer to negotiation/collaboration; expand benchmarks accordingly.
- Parameter overfitting: even with cross-validation, tuned parameters might not generalize; monitor on new datasets.
- LLM drift: provider updates can change behavior, so schedule periodic re-validation.
- Punishment granularity: aggregate punishment stats limit full distributional comparisons.

#### (g) Conclusion

This experimental design provides a rigorous pathway to validate LLM-based social simulations against human behavior. By calibrating parameters and testing multiple behavioral metrics (cooperation and punishment), we quantify simulation fidelity and highlight improvement areas. Norms-enhanced agents (Problem 6) are expected to reach moderate fidelity ($\approx 0.78$), while full calibration could achieve $\approx 0.89$. The protocol generalizes to other social dilemmas and can serve as a standard validation template; extending it to negotiation/collaboration scenarios and non-WEIRD populations remains important future work.

## Environment Setup

This project uses LiteLLM-backed model calls in all three stages. You will need provider credentials. By default we assume you will use Gemini, since we provided some credits for Google cloud. See the following configs to inspect and modify (or specify via the command line):
- `conf/agent/llm.yaml`
- `conf/analysis/default.yaml`
- `conf/population/default.yaml`

For Gemini defaults, set:
- `GEMINI_API_KEY`

Install dependencies:

```bash
conda create -n pset2 python=3.12 -y
conda activate pset2
pip install uv # we recommend uv, but you can also use pip instead
uv pip install -r requirements.txt
```

## Hydra Config

All scripts use `conf/config.yaml` with groups:
- `data`
- `population`
- `agent`
- `simulation`
- `analysis`
- `calibration`
- `output`

Default output directory is specified in:
- `conf/output/default.yaml`: `outputs/results`

Some useful overrides you might want to try:

```bash
# Faster/smaller smoke run
python run_experiments.py output.base_dir=outputs/test_run simulation.max_groups=3
python run_analysis.py output.base_dir=outputs/test_run

# Adjust cluster strategy
python run_analysis.py analysis.archetypes.selection_method=fixed analysis.archetypes.n_clusters=6
```

## Current Pipeline

### 1. Population generation (`generate_population.py`)

- Loads `data/surveys.json`
- Samples target traits, writes persona life stories, administers BFI via model calls, and computes trait scores
- Writes `data/population.json` by default

### 2. Simulation (`run_experiments.py`)

Runs all context conditions:
- `life_story_only`
- `bfi_only`
- `life_story_and_bfi`

Runs all scenarios:
- `public_goods`
- `negotiation`
- `collaboration`

Writes:
- `simulation_manifest.json`
- `simulation/step_records.jsonl`
- `simulation/dialogue_records.jsonl`
- `tables/simulation_steps.csv`
- `tables/dialogue_log.csv`

### 3. Analysis (`run_analysis.py`)

Builds action/step/persona panels, runs LLM-as-judge labels with cache, calibrates judged metrics, fits regressions, and writes a whole bunch of plots/tables/reports.

(Note the judge cache):
- `${output.base_dir}/judge_cache.jsonl`

## Output Artifacts

`summary.json` is an index of generated artifacts you can use to plan your report, iterate on your experiments, etc.

Typical outputs under `${output.base_dir}` (check if your run misses any of these):

- `summary.json`: master manifest of all produced artifacts plus run metadata, calibration assumptions, regression summary metrics, and archetype settings

- `reports/`: human-readable regression output files
  - `models_<outcome>.txt`: full model summaries for one dependent variable (`MODEL 1`, `MODEL 2`, `MODEL 3`) corresponding to agreeableness-only, BFI-only, and full specs
  - `stargazer_<outcome>.html`: formatted regression table (web-friendly) for a single dependent variable only
  - `stargazer_<outcome>.tex`: LaTeX version of the same Stargazer table for paper/report inclusion
  - `<outcome>` values include: `public_goods_action_share`, `negotiation_fairness`, `pooled_cooperation`, `pooled_reward`, and each judged outcome (`judged_fairness`, `judged_cooperative_intent`, `judged_strategic_constructiveness`, `judged_leadership`, `judged_toxicity`)

- `tables/`: machine-readable analysis data and summaries
  - `action_level.csv`: core panel at agent-step level with engineered outcomes, traits, scenario/context IDs, and text fields
  - `judge_action_level.csv`: compact agent-step table containing only judged labels and judge raw JSON
  - `step_level.csv`: step-level aggregates (welfare, reward dispersion, consensus variance)
  - `round_summary.csv`: round-level means and bootstrap CIs by scenario and context condition
  - `persona_summary.csv`: per-agent/per-condition behavioral summaries joined with trait covariates
  - `scenario_descriptives.csv`: scenario-condition descriptive averages used in top-line comparisons
  - `trait_outcome_correlations.csv`: trait-outcome correlation table used for trait relationship plots
  - `judge_calibration_table.csv`: raw vs bias-corrected judged metric rates with CI and calibration parameters
  - `condition_comparison.csv`: side-by-side condition comparison table for public goods and negotiation
  - `dialogue_samples.csv`: selected high-distance examples for qualitative inspection
  - `regression_coefficients.csv`: stacked coefficients for every fitted model with model/outcome/spec metadata
  - `public_goods_group_rankings_<context>.csv`: group-level ranking table by mean contribution within a context condition
  - `negotiation_group_rankings_<context>.csv`: group-level ranking table by mean fairness within a context condition
  - `archetype_distribution.csv`: archetype counts and percentages by context condition
  - `archetype_summary.csv`: per-archetype aggregate behavior summary plus dominant scenario share
  - `archetype_model_selection.csv`: silhouette model-selection diagnostics across candidate cluster counts
  - `archetype_representatives.csv`: closest-to-centroid examples per archetype (global nearest)
  - `archetype_representatives_balanced.csv`: closest examples per archetype with scenario-balanced selection first, then fallback nearest rows
  - `archetype_landscape_points.csv`: 2D t-SNE coordinates for each action embedding with archetype labels (for plotting/re-analysis)
  - `archetype_scenario_mix.csv`: scenario composition of each archetype (counts and shares)

- `plots/`: figures generated from the above tables
  - `public_goods_contribution_dynamics.pdf`: round dynamics of contribution share with bootstrap CI ribbons
  - `negotiation_fairness_dynamics.pdf`: round dynamics of fairness score with bootstrap CI ribbons
  - `welfare_and_inequality.pdf`: welfare and reward-SD trajectories by scenario and context condition
  - `cooperation_and_pressure_dynamics.pdf`: cooperation trajectories overlaid with scenario-specific pressure/event signals
  - `trait_<trait>_relationships.pdf`: scatter + fitted-line plots linking each trait (`O/C/E/A/N`) to contribution/fairness outcomes
  - `action_distributions.pdf`: marginal distributions of action shares for public goods and negotiation
  - `<scenario>_condition_comparison.pdf`: condition-level mean comparisons for action/cooperation in a given scenario
  - `judged_metrics_by_round.pdf`: bias-corrected judged metrics over rounds for each scenario and condition
  - `judged_metrics_bias_correction.pdf`: raw vs bias-corrected judged rates with uncertainty bars
  - `public_goods_group_ranked_means_<context>.pdf`: sorted group mean contribution bars by context
  - `negotiation_group_ranked_means_<context>.pdf`: sorted group mean fairness bars by context
  - `collaboration_consensus_convergence.pdf`: collaboration embedding-variance trajectory (lower means more consensus)
  - `archetype_distribution.pdf`: stacked archetype proportion chart by context condition
  - `archetype_landscape_tsne.pdf`: 2D embedding landscape colored by archetype with representative text annotations

## Codebase Map

- `generate_population.py`: persona generation + BFI scoring pipeline
- `run_experiments.py`: scenario rollouts and trace artifact generation
- `run_analysis.py`: panel construction, judge labeling/calibration, regression, plotting, archetypes
- `agents/`: LLM agent and prompt/memory integration
- `envs/`: public goods, negotiation, collaboration environments
- `eval/metrics.py`: welfare/variance/correlation and calibration math utilities
- `utils/`: IO and async parallel helpers
- `conf/`: Hydra config groups
- `data/`: survey schema and generated populations

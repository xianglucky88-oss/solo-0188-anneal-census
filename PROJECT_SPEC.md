# Anneal Census 算法规格

把离散可枚举的模型先验和观测势能退火到目标后验，联合控制温度与粒子退化，估计证据及谱系质量。

## Finite target

One to sixteen Bernoulli variables form a normalized product prior. A bounded finite unary and pair potential tilts that prior. Temperature zero is the prior, and temperature one is the target.

## Annealing stage

Conditional ESS selects a temperature increment. Reweighting centers scores before normalization and adds the common scale back into the evidence increment. The run may resample based on effective sample size, then mutate with symmetric proposals and a Metropolis correction.

## Accounting

Stage records distinguish evidence, pre-resampling ESS, mutation attempts and distinct initial ancestors. A budget cutoff publishes only completed stages. Partial results refer to the reported temperature.

## Accuracy and cost

Seeded runs are reproducible under the declared runtime. The adaptive particle outputs are estimates. Exact enumeration scales exponentially with the variable count. Rare modes can be missed and a run can terminate before the target temperature.

## 断点恢复后精确续算退火粒子

`AnnealSession.advance(max_stages)` publishes only whole stages. The same stage engine drives `anneal`. A versioned checkpoint binds target and configuration to the last committed particle arrays, stage receipts and generator state. `encode_checkpoint`/`decode_checkpoint` work with bytes and `save_checkpoint`/`load_checkpoint` support local files via atomic replacement. The checksum detects accidental corruption. A failed in-process stage restores its starting random position before propagating the error. Checkpoint size includes the full stage ledger.

## 整批原尺度证据与同时置信区间

`Census` estimates evidence for several requests at once in linear units. A `Request` carries one `Target` plus the caller's finite lower and upper bounds on its potential energy; the bounds must enclose every potential score on the finite support, which fixes the natural-scale enclosure `[exp(lower), exp(upper)]` of the evidence.

A trial is eligible only when a `TrialPlan` was frozen before dispatch. The plan fixes the temperature table, the estimator identity and the complete proposal cost. Every worker may use a different table, but it must increase strictly, start above zero and end at the target temperature one; `dispatch` reserves the plan's whole cost from the batch allowance, so every proposal the table implies is covered before the worker starts. `TrialPlan.run` produces the eligible estimate as `exp` of the summed stage evidence increments, an unbiased natural-scale estimate starting from the prior; the same plan always reproduces the same estimate from its seed.

After every report, `publish` gives each request's evidence mean and interval. Each request's eligible trials are the longest dispatch-order prefix of complete reports, so out-of-order reports and resends leave estimates, intervals and stopping decisions unchanged for the same completed trials, and a completed trial may not be redelivered with a different estimate. Intervals are bounded empirical-Bernstein intervals scaled by the declared enclosure and applied to the request's pooled trials, so heterogeneous worker tables remain valid; the interval published after `n` eligible trials spends level `(1 - confidence) / (R·n·(n+1))` over `R` requests, so all requests' intervals cover their true values simultaneously with probability at least `confidence` at every publication. Before any trial completes, the deterministic enclosure is published.

Precision is judged by interval half-width. Once every request meets its required half-width the batch stops. If the allowance runs out first, the last published snapshot is kept with its intervals and with both the reserved and actually spent proposal counts; `round` stops dispatching once no needed trial fits the remaining allowance. A constant potential is exactly known from the bounds and needs no trial. Because the empirical-Bernstein radius scales with the declared enclosure width, useful half-widths require bounds that are close to the actual potential range.

## Module map

| Module | Responsibility |
| --- | --- |
| `annealcensus/anneal.py` | Drive the annealing schedule without publishing partial stages. |
| `annealcensus/benchmark.py` | Compare a complete or incomplete particle result to its actual target temperature. |
| `annealcensus/bits.py` | Enumerate the finite support and extract active variable indices. |
| `annealcensus/budget.py` | Keep stage and proposal budgets explicit and distinct. |
| `annealcensus/census.py` | Estimate a batch of request evidences in natural units with simultaneous intervals. |
| `annealcensus/config.py` | Particle and mutation controls for one reproducible annealing run. |
| `annealcensus/detailed_balance.py` | Verify symmetric proposal flows on a selected exact state pair. |
| `annealcensus/ess.py` | Effective sample size and monotone incremental weight degeneracy. |
| `annealcensus/evidence.py` | Combine repeated evidence estimates in linear, rather than logarithmic, units. |
| `annealcensus/exact.py` | Enumerate the finite reference target for independent posterior validation. |
| `annealcensus/genealogy.py` | Describe lineage collapse independently from present particle diversity. |
| `annealcensus/initial.py` | Start particles from the normalized reference with unique lineage IDs. |
| `annealcensus/kernel.py` | Metropolis mutation invariant for the current tempered target. |
| `annealcensus/ledger.py` | Separate the pre-resampling ESS, mutation work and evidence by stage. |
| `annealcensus/logs.py` | Stable log-space reductions for normalized and unnormalized masses. |
| `annealcensus/marginal.py` | Posterior bit, pair and cardinality measurements from weighted states. |
| `annealcensus/mode_mass.py` | Estimate hard-region mass while retaining the posterior conditioning domain. |
| `annealcensus/partition.py` | Independent exact decomposition by one selected binary feature. |
| `annealcensus/population.py` | Immutable particles with initial ancestor identities and normalized weights. |
| `annealcensus/potentials.py` | Binary energy with distinct pair factors and bounded finite coefficients. |
| `annealcensus/priors.py` | Product Bernoulli priors with exact support and independent sampling. |
| `annealcensus/proposal.py` | Single-bit and optional two-bit symmetric neighborhood proposals. |
| `annealcensus/randomness.py` | Derive reproducible random substreams for independently repeated estimates. |
| `annealcensus/replicas.py` | Repeat annealing on independent stable seeds and report actual completions. |
| `annealcensus/resample.py` | Systematic and stratified resampling in source-particle order. |
| `annealcensus/schedule.py` | Choose a temperature increase from conditional ESS via monotone bisection. |
| `annealcensus/sensitivity.py` | Exact thermodynamic score moments for small finite targets. |
| `annealcensus/stage.py` | Perform one atomic power update, optional resampling and kernel sweep. |
| `annealcensus/statistics.py` | Report where the annealing work was spent and whether resampling dominated. |
| `annealcensus/support_audit.py` | Exact mode reporting and a quantitative particle mode-coverage receipt. |
| `annealcensus/target.py` | Power-posterior targets with a normalized reference at zero temperature. |
| `annealcensus/verify.py` | Validate published stage transitions, weight normalization and lineage bookkeeping. |
| `annealcensus/weights.py` | Maintain normalized log weights and publish a distinct evidence increment. |
| `annealcensus/session.py` | Deterministic, stage-atomic execution with explicit cooperative suspension. |
| `annealcensus/checkpoint.py` | Versioned, checksummed checkpoints with atomic local publication. |
| `annealcensus/checkpoint_validation.py` | Validate restored particles, budget receipts and the supported RNG state. |

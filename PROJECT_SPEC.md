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

## 对照温度下改动前后证据的配对比较

`Batch` declares, for each of the two sides, finite trial scenarios with positive rational weights and strictly increasing control temperatures. `execute` drives the same stage engine and clamps every control temperature into an actually completed stage boundary, recording the cumulative log evidence and the state-aggregated normalized weights of each reached control; scenarios that stop early report the stop reason. Paused scenarios publish normal annealing checkpoints, and `execute_batch` never re-dispatches finalized or stopped trials, continuing unfinished ones on their remaining budget. `Ledger.submit` is idempotent: identical or older re-deliveries add no cost, scenario mass or pairing mass in any order, conflicting reports are rejected, and reconciliation separates new records, duplicates and budget usage. Once every scenario is final, `Ledger.evaluate` confirms per control temperature each side's completion list and its weight proportion in the original declaration. When both sides confirm, weights are normalized within each side's completed scenarios as exact rationals, and a fractional-mass comonotone pairing minimizes the variance of the original-scale evidence difference (after minus before); the published pairing masses, per-cell differences, mean, minimum variance, same-marginal independence variance and the two-sided average posterior over the caller-specified state set are verifiable. A temperature with no completed scenario on either side is reported pending, keeping one-sided results and the other completed temperatures. `handoff` encodes reports with the batch fingerprint and a checksum for a separate executor process.

## Module map

| Module | Responsibility |
| --- | --- |
| `annealcensus/anneal.py` | Drive the annealing schedule without publishing partial stages. |
| `annealcensus/benchmark.py` | Compare a complete or incomplete particle result to its actual target temperature. |
| `annealcensus/bits.py` | Enumerate the finite support and extract active variable indices. |
| `annealcensus/budget.py` | Keep stage and proposal budgets explicit and distinct. |
| `annealcensus/comparison.py` | Record scenario reports idempotently and publish paired per-temperature statistics. |
| `annealcensus/config.py` | Particle and mutation controls for one reproducible annealing run. |
| `annealcensus/coupling.py` | Pair two normalized rational marginals into the minimum-variance comonotone coupling. |
| `annealcensus/detailed_balance.py` | Verify symmetric proposal flows on a selected exact state pair. |
| `annealcensus/ess.py` | Effective sample size and monotone incremental weight degeneracy. |
| `annealcensus/evidence.py` | Combine repeated evidence estimates in linear, rather than logarithmic, units. |
| `annealcensus/exact.py` | Enumerate the finite reference target for independent posterior validation. |
| `annealcensus/genealogy.py` | Describe lineage collapse independently from present particle diversity. |
| `annealcensus/handoff.py` | Serialize batch-bound scenario reports for a separate executor process. |
| `annealcensus/initial.py` | Start particles from the normalized reference with unique lineage IDs. |
| `annealcensus/kernel.py` | Metropolis mutation invariant for the current tempered target. |
| `annealcensus/ledger.py` | Separate the pre-resampling ESS, mutation work and evidence by stage. |
| `annealcensus/logs.py` | Stable log-space reductions for normalized and unnormalized masses. |
| `annealcensus/marginal.py` | Posterior bit, pair and cardinality measurements from weighted states. |
| `annealcensus/mode_mass.py` | Estimate hard-region mass while retaining the posterior conditioning domain. |
| `annealcensus/paired.py` | Declare weighted before/after scenario batches and land runs on control temperatures. |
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

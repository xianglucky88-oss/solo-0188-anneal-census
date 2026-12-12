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

## Legal domains

A caller may supply a legal-state predicate (`legal=`), an explicit legal state set (`legal_states=`), or a prebuilt `Domain` (`domain=`) when constructing `Target`. The rule is evaluated over the enumerable finite support and the surviving states form the legal domain; domains are limited to the same one-to-sixteen Bernoulli width as the prior. An empty rule result is a distinct `EmptyDomainError`; an explicit empty `Domain` is allowed in a `Target` so its status can still be reported, but starting an annealing run or an exact reference on it raises.

## Legal-domain initialization

Particles start from the original prior restricted to the legal domain: each legal state receives a quantile bucket proportional to its original-prior share within the domain. The device issues exactly `particles` initialization quantiles, so a domain with vanishing prior mass costs no extra initialization attempts. Starting weights are normalized within the domain, so temperature zero is the prior conditioned on legality.

## Legal-domain kernel

At a fixed temperature every proposal stays on legal states. The default proposal mixes a domain-confined single/two-bit mask flip (illegal masks become self-loops, which keeps the proposal symmetric) with a uniform draw over the legal states. The mixture preserves the restricted tempered target and, while the global jump has positive probability, reaches every legal state with positive target mass. Turning off global jumps is rejected at run start unless the local flips connect the whole legal domain.

## Per-temperature delivery

Each completed temperature publishes a batch (`Result.deliveries`) carrying the weighted posterior sample, the cumulative log evidence with the original prior as its base, and the initial legal-domain prior mass as a separately listed term. `Result.log_evidence_conditional` is the chain evidence relative to the domain-conditioned starting reference; `Result.log_evidence` adds the domain term back. `Result.domain_status` separates `empty`, `tiny` (prior mass at or below `1e-12`), `restricted` and `unrestricted`.

## Stationed fixed-temperature processing

`station.Task` binds a state to a stable particle identity. A `Station` owns one legal region and admits only initialization and move tasks whose state lies in that region; anything else raises. Move outputs that leave the region are re-routed to the owning station. `initial_tasks` maps caller quantiles by prior share; `settled` runs the stationed kernel, and `merge`/`merge_batches` combine batches by stable identity so arrival order is irrelevant. When the caller fixes the same initial-state quantiles and the same per-identity move conditions, the merged stationed result equals `central_batch` on the same legal domain exactly.

## 断点恢复后精确续算退火粒子

`AnnealSession.advance(max_stages)` publishes only whole stages. The same stage engine drives `anneal`. A versioned checkpoint binds target and configuration to the last committed particle arrays, stage receipts and generator state. `encode_checkpoint`/`decode_checkpoint` work with bytes and `save_checkpoint`/`load_checkpoint` support local files via atomic replacement. The checksum detects accidental corruption. A failed in-process stage restores its starting random position before propagating the error. Checkpoint size includes the full stage ledger.

## Module map

| Module | Responsibility |
| --- | --- |
| `annealcensus/anneal.py` | Drive the annealing schedule without publishing partial stages. |
| `annealcensus/benchmark.py` | Compare a complete or incomplete particle result to its actual target temperature. |
| `annealcensus/bits.py` | Enumerate the finite support and extract active variable indices. |
| `annealcensus/budget.py` | Keep stage and proposal budgets explicit and distinct. |
| `annealcensus/config.py` | Particle and mutation controls for one reproducible annealing run. |
| `annealcensus/detailed_balance.py` | Verify symmetric proposal flows on a selected exact state pair. |
| `annealcensus/domain.py` | Enumerate caller-defined legal domains, prior shares and quantile sampling. |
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
| `annealcensus/station.py` | Station-owned fixed-temperature tasks merged by stable particle identity. |
| `annealcensus/support_audit.py` | Exact mode reporting and a quantitative particle mode-coverage receipt. |
| `annealcensus/target.py` | Power-posterior targets with a normalized reference at zero temperature. |
| `annealcensus/verify.py` | Validate published stage transitions, weight normalization and lineage bookkeeping. |
| `annealcensus/weights.py` | Maintain normalized log weights and publish a distinct evidence increment. |
| `annealcensus/session.py` | Deterministic, stage-atomic execution with explicit cooperative suspension. |
| `annealcensus/checkpoint.py` | Versioned, checksummed checkpoints with atomic local publication. |
| `annealcensus/checkpoint_validation.py` | Validate restored particles, budget receipts and the supported RNG state. |

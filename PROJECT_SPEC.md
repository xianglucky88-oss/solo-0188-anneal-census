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

## 汇报位、移动位与可分片退火

调用方通过 `BitRoles` 声明一小批只用于汇报的位（held）。这些位不出现在任何移动规则里，因此移动核在每个温度上保持原模型在这些位上的边缘分布；全量检查点仍为每个粒子保留全部位。其余移动位承载全部转移。

`TemperatureGrid` 固定调用方给出的递增候选温度。整批从零温开始，每腿选择仍满足条件 ESS 比例的最远候选；启用下限时可接受最近候选（标记为未达标），没有合格候选则报告 `stagnant`。

对外交换的 `Handoff` 只打包每个粒子需要移动的位、权重、身份和进度，汇报位由本地 held bank 按粒子身份恢复；接班检查点 `census_checkpoint` 则保留完整位、权重、证据和逐温度报告。每个实际完成温度交付全模型证据估计、同批粒子的全模型单点/成对共同激活概率与激活总数分布，逐粒子统计以当前温度给定移动位取值的完整模型条件联合分布（`conditional` 精确枚举）为准。

随机条件按稳定粒子身份寻址（`per_particle`），初态采用固定分位抽取（`quantile`），重采样在整批上唯一决策。因此固定候选温度、初态分位、移动规则和逐粒子随机条件后，`run_sharded` 分站分片或 `CensusSession` 从已完成温度续跑，其位状态、粒子权重、证据和各项报告与集中式 `run_census` 逐项一致。`Tolerances` 对证据、权重和概率的绝对误差上限做精确核对，并精确核对停止状态。

## 断点恢复后精确续算退火粒子

`AnnealSession.advance(max_stages)` publishes only whole stages. The same stage engine drives `anneal`. A versioned checkpoint binds target and configuration to the last committed particle arrays, stage receipts and generator state. `encode_checkpoint`/`decode_checkpoint` work with bytes and `save_checkpoint`/`load_checkpoint` support local files via atomic replacement. The checksum detects accidental corruption. A failed in-process stage restores its starting random position before propagating the error. Checkpoint size includes the full stage ledger.

## Module map

| Module | Responsibility |
| --- | --- |
| `annealcensus/anneal.py` | Drive the annealing schedule without publishing partial stages. |
| `annealcensus/benchmark.py` | Compare a complete or incomplete particle result to its actual target temperature. |
| `annealcensus/bits.py` | Enumerate the finite support and extract active variable indices. |
| `annealcensus/budget.py` | Keep stage and proposal budgets explicit and distinct. |
| `annealcensus/census.py` | Grid-driven mobile-bit annealing engine with per-temperature full-model reports. |
| `annealcensus/census_checkpoint.py` | Full-bit successor checkpoints preserving weights, evidence and reports. |
| `annealcensus/census_session.py` | Stage-atomic resumable census driver continuing from a completed temperature. |
| `annealcensus/conditional.py` | Exact full-model conditional joint distribution given the mobile-bit assignment. |
| `annealcensus/grid.py` | Fixed candidate temperatures and farthest-qualified, floor-or-stagnate selection. |
| `annealcensus/handoff.py` | Compact external records packing only mobile bits, weights, identity and progress. |
| `annealcensus/mobile_kernel.py` | Metropolis moves restricted to mobile bits, invariant for the full model. |
| `annealcensus/per_particle.py` | Identity-addressed deterministic random streams for shard-safe conditioning. |
| `annealcensus/preservation.py` | Lineage-wise held-bit invariance and held-marginal tracking audits. |
| `annealcensus/quantile.py` | Fixed-quantile initial draws identical centrally and across shards. |
| `annealcensus/role.py` | Caller-declared mobile versus held (report-only) bit roles. |
| `annealcensus/shard.py` | Shard deployment that reproduces the centralized census bit for bit. |
| `annealcensus/tolerance.py` | Fingerprints and exact tolerance checks for evidence, weights and probabilities. |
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

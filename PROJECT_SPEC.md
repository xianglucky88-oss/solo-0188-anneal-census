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

## 多批观测与分站续算

同一模型的观测按固定 `batch_id` 分批，每批携带固定清单中的 `ObservationItem`；每个清单项是长度 `2**width`、按二元状态掩码索引的有限对数似然表。清单未齐不得开始该批；相同 `item_id` 的相同内容重送只写入一次，已发布批的整批相同重送直接返回原 `SegmentDelivery`。

`RunDeclaration` 固定运行身份、种子与 RNG 标签、有效批序、粒子数、条件 ESS 选温、重采样阈值/方法、提议规则、扫描次数和阶段/提议整轮预算。运行入口为 `run_batches(model, batches, declaration)`；`BatchService` 配合 `MemoryBatchStore` 或 `FileBatchStore` 支持分站逐项到达、乱序等待、按声明顺序排水、按批身份读回和跨进程恢复。

执行路径先把模型原有势能作为内部 `__base__` 段从温度 0 退火到 1，再逐批处理。每批是一个局部 `[0,1]` 温度段：重权与条件 ESS 只使用本批分数增量；移动目标 `CompositeTemperedTarget` 在温度 `t` 下包含先验、模型势能、以前各批全部对数似然以及 `t` 比例的本批贡献。每完成一个局部温度就保存该步粒子状态、祖先次序、权重和阶段账；批到达局部温度 1 后才发布该批交付，其中包含条件证据变化、累计证据、对齐权重、后验、逐温度审计和 RNG 边界。未完成批只形成 `BatchProgress`，与上一份已发布交付分别查询。

启用 `exact_check` 时，每个完成温度都枚举完整状态全集，交付精确对数证据、精确状态质量、粒子状态质量、证据偏差、全状态误差、总变差和比特边际误差；粒子估计始终独立标记。`compare_run_records` 按调用方预先给出的绝对误差上限核对温度、停止状态、提议数、粒子状态、谱系、RNG 边界、单批/累计证据、权重和后验。已发布批以原子校验文件为提交点；发布后同项不同内容产生 `ConflictReport` 并保留原结果，未确认冲突暂停该批且上一份发布仍可读。恢复可从最后提交边界重建 RNG、粒子和预算计数并重算未发布批，逻辑预算按已交付轨迹核对，重送不重复累计证据或后验。

## Module map

| Module | Responsibility |
| --- | --- |
| `annealcensus/anneal.py` | Drive the annealing schedule without publishing partial stages. |
| `annealcensus/benchmark.py` | Compare a complete or incomplete particle result to its actual target temperature. |
| `annealcensus/bits.py` | Enumerate the finite support and extract active variable indices. |
| `annealcensus/budget.py` | Keep stage and proposal budgets explicit and distinct. |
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
| `annealcensus/observations.py` | Batch/item log-likelihood tables, composite tempered target, posterior and exact finite-state audits. |
| `annealcensus/declaration.py` | Immutable run declaration, effective batch order and model/batch fingerprints. |
| `annealcensus/trajectory.py` | Per-temperature stage records, published batch deliveries, progress and conflict records. |
| `annealcensus/batch_codec.py` | Canonical JSON, checksummed envelopes and atomic file publication. |
| `annealcensus/trajectory_codec.py` | Decode persisted batch trajectories and progress into typed objects. |
| `annealcensus/batch_engine.py` | One shared-RNG, shared-budget engine for base and ordered batch segments. |
| `annealcensus/batch_store.py` | In-memory and atomic JSON file stores for inputs, conflicts, progress and publications. |
| `annealcensus/batch_service.py` | Station ingestion, manifest completion, idempotent resend, conflict pause and recovery. |
| `annealcensus/batch_audit.py` | Caller-toleranced trajectory/lineage/evidence/posterior comparison and audit flattening. |
| `annealcensus/batch_demo.py` | End-to-end centralized, station, recovery and conflict demonstration. |

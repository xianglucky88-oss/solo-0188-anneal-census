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

## 分站合批的顺序无关批次重采样

`Config.resampling='batch'`（别名 `census`、`batch-census`、`order-independent`）启用 `annealcensus.batch` 的批次引擎；默认仍为 `systematic`，既有路径与结果保持不变。

- 以每次加权后的**全批粒子**为唯一输入，输出总数沿用本轮 `Config.particles`。
- 每个状态的抽中数 `n_s` 与每个初始谱系的抽中数 `n_a` 在每次抽取中都只取各自期望 `E_s=N·W_s`、`E_a=N·W_a` 的向下或向上取整值。
- 每个状态×谱系交叉组记录期望配额 `E_{s,a}=N·W_{s,a}`；抽取由一个记录在案的随机条件驱动：先按规范 `(state, lineage)` 序做系统网格（状态块连续，状态边际天然取整且单元无偏），再以最小改动的受控取整流修复谱系边际；大批次退化为带条件随机 tie-break 的下界环流。同一随机条件下算法是规范批次的纯函数。
- `Population.identities` 携带调用方可对照的稳定粒子身份；初始粒子为 `founder-######`，每个后代获得唯一 `stage-xxxx:child-######` 身份，`BatchDraw.offspring` 记录每个输出槽的来源身份与同源副本序号，因此同一初始谱系内的不同粒子仍可区分。
- 交换分片拼接顺序（四数组连同身份一起重排）不改变同一条件下的实际后代来源、重采样群体与均匀权后验；`BatchDraw` 保存 `condition` 与规范 `sources`，`replay_draw`/`replay_stage` 可逐位重放。
- 每个已发布 `Stage` 增加 `seq`、`stage_id`（`stage-0001` 形式）与 `trace`：`StageTrace` 含加权后、重采样后、移动后三个 `ShareSnapshot`（状态/谱系/交叉组的份额与计数，规范排序）以及批次 `BatchDraw` 回执。调用方在收到结果后再按状态或谱系查询份额。
- 检查点内嵌完整 trace 与 draw；保存前已提交阶段在恢复后仍可用同一 `stage_id` 核对三时点与后代来源，且续算结果与同种子连续执行逐项相等。旧版检查点（无 `seq/stage_id/trace`、无 `identities`）仍可解码、读取并续算；其历史阶段经 `replay_statuses` 明确标记为 `legacy_checkpoint`/不可重放，严格 `replay_stage` 抛出 `ReplayUnavailable`。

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
| `annealcensus/resample.py` | Systematic and stratified resampling in source-particle order; re-exports the batch engine. |
| `annealcensus/batch.py` | Order-independent batch controlled rounding, stable identities, three-point share snapshots, draw receipts and replay. |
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

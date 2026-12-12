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

## 阶段内接力与用量核算

`AnnealSession.advance(max_stages, max_proposals)` treats each call as one relay identified by a stable contiguous `relay_id`. A relay may suspend after any proposal inside an unfinished stage; the reweighted population, evidence increment, resampling decision and a resumable mutation cursor (including the exact generator position) are captured in a version 2 checkpoint so another process continues with the same target, initial seed and configuration without redoing any proposal. Published results still contain only whole stages, so readers always observe the posterior and cumulative evidence at the last completed temperature; money already drawn on the next temperature is reported separately through `AnnealSession.pending` and `proposals_used`.

Actual attempts in a relay never exceed that relay's allowance, and cumulative attempts across relays never exceed the original whole-run proposal budget. A new stage only opens when the remaining whole-round budget can cover a complete stage; otherwise the run keeps its prior whole-round budget stop state, and a zero-allowance relay still records an auditable zero-attempt receipt. After completion the full weights, genealogy, posterior and cumulative evidence are item-for-item identical to an uninterrupted run with the same seed. Version 1 whole-stage checkpoints remain decodable and produce the same results.

Each relay keeps a stable `Usage` record — allowance, actual proposals, acceptances, the completed-stage count with its cumulative attempts, and the separate cumulative attempts on the next stage — queryable by relay identity after later handoffs and across process boundaries at the same cut points.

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
| `annealcensus/kernel.py` | Metropolis mutation invariant and a resumable per-proposal mutation cursor. |
| `annealcensus/ledger.py` | Separate the pre-resampling ESS, mutation work and evidence by stage, with relay and pending-stage usage records. |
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
| `annealcensus/stage.py` | Perform one atomic power update, optional resampling and kernel sweep, resumable after any proposal. |
| `annealcensus/statistics.py` | Report where the annealing work was spent and whether resampling dominated, separating pending-stage spend. |
| `annealcensus/support_audit.py` | Exact mode reporting and a quantitative particle mode-coverage receipt. |
| `annealcensus/target.py` | Power-posterior targets with a normalized reference at zero temperature. |
| `annealcensus/verify.py` | Validate published stage transitions, weight normalization and lineage bookkeeping. |
| `annealcensus/weights.py` | Maintain normalized log weights and publish a distinct evidence increment. |
| `annealcensus/session.py` | Stage-atomic and mid-stage-relay execution with per-relay proposal allowances and stable usage records. |
| `annealcensus/checkpoint.py` | Versioned, checksummed checkpoints with atomic local publication and mid-stage relay state. |
| `annealcensus/checkpoint_validation.py` | Validate restored particles, pending stages, relay budget receipts and the supported RNG state. |

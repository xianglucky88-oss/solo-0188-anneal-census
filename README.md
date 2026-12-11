# Anneal Census

Anneal Census estimates normalizing evidence and posterior marginals for binary-state models. Exact finite enumeration can check the particle estimator on small models.

## Run locally

Use Python **3.11.2**. The library uses the standard library and runs offline. Run commands from the repository root.

```sh
python3 --version
python3 -m compileall -q annealcensus
python3 -m annealcensus.demo anneal
python3 -m unittest discover -s tests
```

## Python example

```python
from annealcensus import Config, Potential, Prior, Target, anneal

model = Target(Prior((0.4, 0.7)), Potential((1.0, -0.2), ((0, 1, 0.8),)))
run = anneal(model, Config(particles=500), seed=17)
print(run.reason, run.temperature, run.log_evidence)
```

## Workflows

| Command | Check |
| --- | --- |
| `python3 -m annealcensus.demo anneal` | 与小模型精确证据和边际对照 |
| `python3 -m annealcensus.demo constant` | 一个阶段的对数证据等于常数能量 |
| `python3 -m annealcensus.demo budgets` | 零提议时无阶段，阶段限制时返回合法部分结果 |
| `python3 -m annealcensus.demo lineages` | 谱系收缩可核验并保留规范化粒子质量 |
| `python3 -m annealcensus.demo batch` | 分片顺序无关的批次重采样：状态/谱系取整约束、三时点份额、抽取重放、检查点续算与旧档标记 |
| `python3 -m annealcensus.demo replicas` | 合并估计接近小模型的枚举值并报告离散度 |
| `python3 -m annealcensus.demo balance` | 双向流量、分块后验和温度矩满足数值关系 |
| `python3 -m annealcensus.demo checkpoint` | 拆分与恢复后粒子、随机游标、阶段与结果逐项等于同种子连续执行 |

See [PROJECT_SPEC.md](PROJECT_SPEC.md) for input contracts and limits.

## Order-independent batch resampling

`Config(resampling='batch')` (aliases `'census'`, `'batch-census'`,
`'order-independent'`) selects the station/merge-safe batch engine in
[`annealcensus/batch.py`](annealcensus/batch.py). It treats the complete
post-weighting batch as authoritative, keeps `Config.particles` total, and
rounds every state and every initial-lineage count to the floor or ceiling of
`N * share`; each `(state, lineage)` cross group records the exact quota
`N * weight`. A single recorded condition drives a canonical systematic cell
draw plus a minimum-change controlled-rounding repair over the state/lineage
margins, so the draw is a pure function of the canonically ordered batch and
the condition. Stable identity tokens (`Population.identities`) hand particles
to the caller; every offspring gets a unique identity and its source identity
is recorded in the `BatchDraw` receipt, keeping distinct particles inside one
initial lineage distinguishable.

Each published `Stage` carries a `StageTrace` with canonical share snapshots at
the **weighted**, **resampled** and **moved** time points and, for batch
stages, the full `BatchDraw` (sources, quotas, offspring provenance, random
condition). Use `verify_draw`, `replay_draw`, `replay_stage`,
`replay_result` and `replay_statuses` to audit and replay a draw by its
`stage_id`; `AnnealSession.stage(id)` / `AnnealSession.replay_stage(id)`
expose the same lookup after checkpoint reload. Batch receipts are embedded in
checkpoints; old (pre-batch) checkpoints still load and continue, while their
stages are reported as `legacy_checkpoint` / non-replayable and explicit
replay raises `ReplayUnavailable`.

```python
from annealcensus import Config, batch_anneal
from annealcensus.batch import replay_statuses, replay_stage

run = batch_anneal(model, Config(particles=256, resample_below=0.99,
                                 resampling='batch'), seed=7)
for status in replay_statuses(run):
    print(status['stage_id'], status['status'], status['matches'])
print(replay_stage(run.stages[0]).matches)
```

The workflow `python3 -m annealcensus.demo batch` checks the margin contracts,
shard-order invariance under two shuffles, three-point reconciliation, exact
checkpoint resume equality and legacy-checkpoint marking. The stdlib unittest
suite in `tests/test_batch_feature.py` covers the same contracts.

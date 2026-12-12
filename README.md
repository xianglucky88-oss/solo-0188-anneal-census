# Anneal Census

Anneal Census estimates normalizing evidence and posterior marginals for binary-state models. Exact finite enumeration can check the particle estimator on small models.

## Run locally

Use Python **3.11.2**. The library uses the standard library and runs offline. Run commands from the repository root.

```sh
python3 --version
python3 -m compileall -q annealcensus
python3 -m annealcensus.demo anneal
```

## Python example

```python
from annealcensus import Config, Potential, Prior, Target, anneal

model = Target(Prior((0.4, 0.7)), Potential((1.0, -0.2), ((0, 1, 0.8),)))
run = anneal(model, Config(particles=500), seed=17)
print(run.reason, run.temperature, run.log_evidence)
```

## Legal domains

A model may exclude states with an equality-style rule. The caller supplies the predicate, and the run starts from the original prior restricted to the legal domain:

```python
model = Target(Prior((0.1,) * 6), Potential((0, 5, 1, 0, 0, 2)),
               legal=lambda state: state.bit_count() % 2 == 0)
run = anneal(model, Config(particles=600), seed=23)
print(run.domain_status, run.log_domain_mass, run.log_evidence)
print(run.deliveries[-1])  # per-temperature batch with weighted posterior and evidence
```

`run.log_evidence` is measured against the original prior; `run.log_domain_mass` is listed separately and `run.log_evidence_conditional` excludes it. `run.domain_status` separates `empty`, `tiny`, `restricted` and `unrestricted`.

Fixed-temperature move work can also be split across stations that only accept their own region's tasks:

```python
from annealcensus.station import central_batch, initial_tasks, settled

tasks = initial_tasks(model.domain, model.prior, quantiles)          # one quantile per particle
central, _ = central_batch(model, model.domain, tasks, .7, config.proposal, config.sweeps, condition)
stationed, _ = settled(model, model.domain, tasks, .7, config.proposal, config.sweeps, condition, 3)
assert stationed == central                                           # same quantiles, same per-particle conditions
```

## Workflows

| Command | Check |
| --- | --- |
| `python3 -m annealcensus.demo anneal` | 与小模型精确证据和边际对照 |
| `python3 -m annealcensus.demo constant` | 一个阶段的对数证据等于常数能量 |
| `python3 -m annealcensus.demo budgets` | 零提议时无阶段，阶段限制时返回合法部分结果 |
| `python3 -m annealcensus.demo lineages` | 谱系收缩可核验并保留规范化粒子质量 |
| `python3 -m annealcensus.demo replicas` | 合并估计接近小模型的枚举值并报告离散度 |
| `python3 -m annealcensus.demo balance` | 双向流量、分块后验和温度矩满足数值关系 |
| `python3 -m annealcensus.demo checkpoint` | 拆分与恢复后粒子、随机游标、阶段与结果逐项等于同种子连续执行 |
| `python3 -m annealcensus.demo domain` | 等式约束合法域内证据、边际与逐温度批量 |
| `python3 -m annealcensus.demo stations` | 分站按稳定身份合并后与集中处理逐项一致 |
| `python3 -m annealcensus.demo tiny` | 极小先验质量合法域不空且可从零初始化 |

See [PROJECT_SPEC.md](PROJECT_SPEC.md) for input contracts and limits.

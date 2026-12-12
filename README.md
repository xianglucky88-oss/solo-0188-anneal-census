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

Selected-state differences are queried without letting a large constant mask
them: `Target.potential_difference(i, j)`, `exact.posterior_difference(target, i, j, temperature)`
and `benchmark.evidence_error(target, result)` (signed estimate minus the exact
reference at the reported temperature).

## Workflows

| Command | Check |
| --- | --- |
| `python3 -m annealcensus.demo anneal` | 与小模型精确证据和边际对照 |
| `python3 -m annealcensus.demo constant` | 一个阶段的对数证据等于常数能量 |
| `python3 -m annealcensus.demo budgets` | 零提议时无阶段，阶段限制时返回合法部分结果 |
| `python3 -m annealcensus.demo lineages` | 谱系收缩可核验并保留规范化粒子质量 |
| `python3 -m annealcensus.demo replicas` | 合并估计接近小模型的枚举值并报告离散度 |
| `python3 -m annealcensus.demo balance` | 双向流量、分块后验和温度矩满足数值关系 |
| `python3 -m annealcensus.demo precision` | 大常数偏移下一位模型的势能差、后验差与有符号证据偏差仍可复原 |
| `python3 -m annealcensus.demo checkpoint` | 拆分与恢复后粒子、随机游标、阶段与结果逐项等于同种子连续执行 |

See [PROJECT_SPEC.md](PROJECT_SPEC.md) for input contracts and limits.

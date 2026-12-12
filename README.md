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
from annealcensus import Config, Directions, Potential, Prior, Target, anneal

# A declared proposal may offer each direction with its own chance.
def asymmetric(state, width, temperature):
    return {state ^ (1 << bit): (3.0 if not state & (1 << bit) else 1.0) for bit in range(width)}

model = Target(Prior((0.4, 0.7)), Potential((1.0, -0.2), ((0, 1, 0.8),)))
run = anneal(model, Config(particles=500, proposal=Directions(asymmetric)), seed=17)
print(run.reason, run.temperature, run.log_evidence)
print(run.stayed, run.unoffered)          # attempts left in place, and attempts with no offered move
for (source, destination), move in run.directions.items():
    print(source, destination, move.attempted, move.accepted)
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
| `python3 -m annealcensus.demo directions` | 自定义方向提议的定向尝试与完成、单向流与可达性可核验 |

See [PROJECT_SPEC.md](PROJECT_SPEC.md) for input contracts and limits.

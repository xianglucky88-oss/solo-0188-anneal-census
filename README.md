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

## Workflows

| Command | Check |
| --- | --- |
| `python3 -m annealcensus.demo anneal` | 与小模型精确证据和边际对照 |
| `python3 -m annealcensus.demo constant` | 一个阶段的对数证据等于常数能量 |
| `python3 -m annealcensus.demo budgets` | 零提议时无阶段，阶段限制时返回合法部分结果 |
| `python3 -m annealcensus.demo lineages` | 谱系收缩可核验并保留规范化粒子质量 |
| `python3 -m annealcensus.demo replicas` | 合并估计接近小模型的枚举值并报告离散度 |
| `python3 -m annealcensus.demo balance` | 双向流量、声明式非对称提议的一步质量去向、分块后验和温度矩满足数值关系 |
| `python3 -m annealcensus.demo checkpoint` | 拆分与恢复后粒子、随机游标、阶段与结果逐项等于同种子连续执行 |

See [PROJECT_SPEC.md](PROJECT_SPEC.md) for input contracts and limits.

## Declared proposals

The default `Proposal` is the original symmetric single-bit rule with an
optional uniform second bit. A caller may instead declare the complete
probabilities actually used for each state and temperature:

```python
from annealcensus import Proposal

ring = Proposal(transitions={
    0: {1: 0.9, 2: 0.1},   # 00 sends .9 to 01, .1 to 10
    1: {0: 0.5, 3: 0.5},
    3: {1: 0.5, 2: 0.5},
    2: {0: 0.5, 3: 0.5},
})
```

Rows may also be full probability vectors, and `transitions` may be a callable
`(state, width, temperature) -> row`. The kernel applies the Metropolis-
Hastings ratio `q(target -> source) / q(source -> target)`, so asymmetric
directions stay reversible; a move whose reverse direction has zero declared
probability is not accepted. `detailed_balance.audit_moves` reports the exact
one-step mass destination at a fixed temperature beside actual proposal and
acceptance counts, and separates target states the sample has not visited from
states unreachable from the chain's start.

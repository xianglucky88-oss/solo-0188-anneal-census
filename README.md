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
| `python3 -m annealcensus.demo balance` | 双向流量、分块后验和温度矩满足数值关系 |
| `python3 -m annealcensus.demo checkpoint` | 拆分与恢复后粒子、随机游标、阶段与结果逐项等于同种子连续执行 |

## 多温度副本交换

`annealcensus/replica_exchange.py` 提供相邻温度交换的最低费用排程、确定性集中回放和乱序/重送回报核对。输入契约、边界概率规则与梯度定义见 [REPLICA_EXCHANGE.md](REPLICA_EXCHANGE.md)，可运行示例见 `examples/replica_exchange_example.json` 与 `examples/replica_exchange_reports_example.json`：

```sh
python3 -m unittest -v tests.test_replica_exchange
python3 -m annealcensus.replica_exchange plan -i examples/replica_exchange_example.json
python3 -m annealcensus.replica_exchange run -i examples/replica_exchange_example.json -o /tmp/rexchange.json
python3 -m annealcensus.replica_exchange reconcile -i examples/replica_exchange_example.json -r examples/replica_exchange_reports_example.json
```

See [PROJECT_SPEC.md](PROJECT_SPEC.md) for input contracts and limits.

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
| `python3 -m annealcensus.demo batches` | 多批观测按声明顺序续算；分站到达、整批重发、跨进程读回、冲突保留和有限状态审计一致 |

## Multi-batch observation streams

An `ObservationItem` is one binary-state log-likelihood table of length `2**width`.
An `ObservationBatch` has a stable batch id and an ordered, unique item manifest.
A `RunDeclaration` fixes `run_id`, seed/RNG label, `batch_order`, particle count,
conditional-ESS schedule, resampling rule, proposal/mutation controls and the shared
stage/proposal budget.

```python
from annealcensus import (
    Config, ObservationBatch, ObservationItem, Prior, Potential, RunDeclaration,
    Target, run_batches,
)
from annealcensus.schedule import Schedule

model = Target(Prior((0.4, 0.7)), Potential((1.0, -0.2), ((0, 1, 0.8),)))
batch_1 = ObservationBatch("batch-1", (
    ObservationItem("likelihood-a", (0.0, -0.4, -0.2, 1.7)),
))
batch_2 = ObservationBatch("batch-2", (
    ObservationItem("likelihood-b", (0.2, 0.0, -0.3, 1.1)),
    ObservationItem("likelihood-c", (0.0, 0.1, 0.0, 0.6)),
))
declaration = RunDeclaration(
    "multi-batch-run", seed=17, batch_order=("batch-1", "batch-2"),
    config=Config(particles=500, schedule=Schedule(fraction=0.8)), exact_check=True,
)
record = run_batches(model, (batch_1, batch_2), declaration)
print(record.reason, record.cumulative_log_evidence)
print(record.get_batch("batch-1").log_evidence_increment)
print(record.get_batch("batch-2").posterior.bits)
```

The model's original potential is first annealed as the internal `__base__` segment.
For each observation batch, all earlier effects are locked at full coefficient while
the current batch is annealed over its local `[0, 1]` temperature path; mutation
therefore always uses the composite distribution required at the reached temperature.
Each published `SegmentDelivery` contains its stage trace, every post-step particle
state and lineage, aligned weights/posterior, batch evidence change, cumulative
evidence and RNG boundary. With `exact_check=True`, every completed temperature also
contains the full finite-state exact mass, exact evidence reference and independently
reported particle bias.

For station ingestion and process replacement, use the atomic JSON store:

```python
from annealcensus import BatchService, FileBatchStore

service = BatchService(model, declaration, FileBatchStore("./batch-store"))
service.register_batch(batch_1.plan())
service.submit_item("batch-1", batch_1.items[0])
# A later process can reopen the same directory and read published batches by id.
recovered = BatchService(model, declaration, FileBatchStore("./batch-store"))
receipt = recovered.submit_batch(batch_1)  # identical redelivery -> original result
print(receipt.status, recovered.read_batch("batch-1").cumulative_log_evidence)
```

Publication is the commit point. Identical item/batch redelivery is idempotent.
Different content for a published item produces a conflict report and leaves the
published delivery untouched; a conflict before publication pauses that batch, while
the previous published delivery remains readable. Unfinished batch progress is exposed
separately through `BatchService.progress(...)` and is never listed as published.

`compare_run_records(expected, actual, AcceptanceTolerances(...), width=...)` checks
temperature/stop state, proposal counts, exact particle states and lineage, RNG
boundaries, and caller-specified absolute limits for batch/cumulative evidence,
weights and posterior measurements. `verify_batch_record(model, record, batches)`
recomputes declaration/model fingerprints, initial particles/RNG boundary and validates
every segment ledger and shared budget. The regression suite covers the central,
out-of-order station, in-process recovery and real-subprocess paths:

```sh
python3 -m unittest discover -s tests -v
```

See [PROJECT_SPEC.md](PROJECT_SPEC.md) for input contracts and limits.

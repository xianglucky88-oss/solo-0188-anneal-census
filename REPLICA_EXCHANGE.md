# 多温度副本交换排程与一致性核对

本目录新增 `annealcensus/replica_exchange.py`，用 Python 标准库实现题目中的三件事：

1. 开跑前求满足相邻温度匹配、轮次预算和每对最低尝试次数的最低总费用排程；
2. 按固定随机条件做集中逐轮回放，严格处理有理接受概率与交换分位边界；
3. 接收乱序、重送的分站回报，按轮去重、确认并核对梯度和每个初始副本的逐轮温度。

运行测试：

```sh
python3 -m unittest -v tests.test_replica_exchange
```

运行示例：

```sh
python3 -m annealcensus.replica_exchange plan \
  --input examples/replica_exchange_example.json

python3 -m annealcensus.replica_exchange run \
  --input examples/replica_exchange_example.json \
  --output /tmp/rexchange-result.json
```

分站回报文件可以是 JSON 数组，或 `{"reports": [...]}`：

```sh
python3 -m annealcensus.replica_exchange reconcile \
  --input examples/replica_exchange_example.json \
  --reports /tmp/reports.json
```

退出码：`0` 成功；`2` 输入结构无效；`3` 无可行排程；`4` 概率或交换分位不完整；`5` 回报与集中运行不一致。

## 规范 JSON 输入

完整示例见 `examples/replica_exchange_example.json`。主要字段如下。

```json
{
  "temperatures": [0.0, 0.5, 1.0],
  "target_temperature": 1.0,
  "observations": [[1, 0], [0, 1]],
  "pairs": [
    {"pair": [0, 1], "cost": 2, "minimum_attempts": 2},
    {"pair": [1, 2], "cost": 3, "minimum_attempts": 2}
  ],
  "rounds": [
    {
      "allowed_pairs": [[0, 1], [1, 2]],
      "budget": 10,
      "costs": {"0-1": 2, "1-2": 3}
    }
  ],
  "initial_states": [0, 1, 0],
  "initial_replica_ids": ["alpha", "beta", "gamma"],
  "move_rules": "identity",
  "random_sequences": [[], [], []],
  "acceptance_probabilities": {
    "0-1": {"0|1": "2/3", "1|0": "3/4"}
  },
  "exchange_quantiles": {"0:0-1": "1/10", "0:1-2": "9/10"}
}
```

约定：

- 解析器同时接受文档中的英文字段和常见中文字段别名，例如 `温度`、`目标温度`、`观测`、`相邻温度对`、`轮次`、`允许尝试交换的相邻温度对`、`费用上限`、`最少尝试次数`、`初态`、`单温移动规则`、`分温度随机序列`、`有理接受概率`、`交换分位`。回报对象中的 `轮次` 按轮号解释。
- 温度按数组顺序编号为 `0..K-1`；`pair` 使用温度下标或温度值。标准相邻边 ID 为 `"left-right"`，方向固定为温度下标升序。
- 状态优先使用整数位掩码，观测第 `j` 列对应第 `j` 位；也接受 `[1,0]`、`"10"` 等二进制表示。
- 概率和分位可用整数、小数、`"a/b"`、`{"numerator":1,"denominator":2}` 或 `[1,2]`。所有比较都转成 `Fraction`，因此 `q == p` 时拒绝。
- `random_sequences[t]` 是温度 `t` 自己的逐轮序列；第 `r` 项可以是一个标量，也可以是该轮移动规则消费的若干抽取值。交换后副本身份移动到新温度，但下一轮仍使用当前温度的序列。
- `exchange_quantiles` 还支持每轮嵌入的 `rounds[r].exchange_quantiles`、按边的序列、与排程尝试顺序对齐的扁平列表，以及 `{"round": r, "pair": e, "quantile": q}` 记录列表。

内置单温规则包括：

- `"identity"`：状态不变；
- `{"type": "flip_bit", "bit": 0}`：翻转固定位；
- `{"type": "flip_random_bit"}`：从该温度该轮序列取一个位选择；
- `{"type": "toggle_mask", "mask": 3}`；
- `{"type": "table", "table": {"0": 1, "1": 0}}`。

Python API 也可传入可调用规则：

```python
def move(temperature, state, draws):
    bit = draws.bit_choice(state.bit_length() or 1)
    return state ^ (1 << bit)
```

## 排程算法

每轮枚举允许边集合中的所有匹配（空集也允许），并过滤超过本轮费用上限的选项。由于费用非负，最优解中每条边恰好选择其最低次数：若某边多选一次，删除该次尝试仍满足所有下限、匹配和预算，且费用不会增加。

随后用混合进制计数状态做精确动态规划：

- 正向层记录每轮后各边已选次数的可达状态；
- 反向计算每个状态到运行结束的最小缩放整数费用，并保存字典序最小的最优匹配选项；
- 从初态重建唯一确定的字典序最小最优排程。

该算法对小规模温度/轮次是精确的；随机小例已与枚举所有轮次匹配组合的暴力实现核对。

## 执行与梯度

每轮严格按以下顺序执行：

1. 所有温度分别用自己的随机序列执行单温移动，得到 `moved_states`；
2. 按排程处理本轮互不共享温度的交换；
3. 用两端移动后的有序状态 `(state[left], state[right])` 查有理概率；
4. 当且仅当 `quantile < probability` 时接受；
5. 接受时同时交换两端状态和初始副本 ID；
6. 记录轮次终态、每个初始副本当前温度和交换明细。

指定温度 `target_temperature` 在每个已完整定案轮次的终态为 `s_r`。对第 `j` 个观测位：

```text
observed_mean[j] = mean_n observations[n][j]
sampled_mean[j]  = mean_{confirmed r} bit_j(s_r[target])
gradient[j]      = observed_mean[j] - sampled_mean[j]
```

缺少任一实际适用概率或交换分位时，`run`/`check` 返回 `status="incomplete"` 和全部已检测问题，不会把该轮当作确认轮。

## 分站回报

`ReportLedger` 以轮号为幂等键：

- 同一轮相同回报重送只产生 duplicate receipt，不重复计数；
- 同一轮不同的已定案回报触发 `ReportConflict`；
- 缺少交换决定或目标温度状态的回报保存在 pending，不进入梯度；
- `compare_reports(result, reports, shuffle=True, duplicate=1)` 会把乱序、重送回报送入账本，并逐轮核对目标状态、`replica_temperatures` 和最终梯度。

# Scatter

在昇腾 NPU 上按索引写入张量并聚合重复位置。

## 昇腾实现

Scatter 把 `updates` 沿指定的 `dim` 写入目标张量。多个更新落到同一位置时，可以选择与该位置的原值求和、求积、取最小值或最大值。

- 覆盖写入复用 PyTorch 的 NPU Scatter。加法、最小值和最大值使用设备原子操作，并限制每次启动的工作块数。
- 乘法和 INT64 归约先在设备上稳定排序索引，再用二分查找定位相同目标的更新区间，按原先的顺序归约。
- 通过移动目标轴和连续视图统一处理不同维度，将更新区域写回输出副本，保留未涉及位置的原值。

## 接口

`scatter(data, dim, indices, updates, reduce=None)` 返回与 `data` 同形状、同类型的张量。数据支持 FP16、BF16、FP32、INT32、INT64。索引支持 INT32、INT64，取值范围为 `[0, data.size(dim))`。归约模式为 `None`、`"add"`、`"multiply"`、`"amin"` 或 `"amax"`。

## 使用

在已配置 CANN、PyTorch、torch_npu 和 Triton-Ascend 的昇腾 Linux 环境中，从仓库根目录安装。

```bash
python -m pip install --no-deps .
```

```python
import torch
import torch_npu
from ascend_scatter import scatter

data = torch.tensor([[10.0, 20.0, 30.0]], device="npu")
indices = torch.tensor([[1, 1]], device="npu", dtype=torch.int32)
updates = torch.tensor([[2.0, 3.0]], device="npu")
y = scatter(data, 1, indices, updates, reduce="add")  # [[10, 25, 30]]
```

[算子入口](ascend_scatter/operator.py) · [归约内核](ascend_scatter/kernel.py) · [索引排序](ascend_scatter/sorting.py)


## 接口来源

算子接口来自 CANN Bench。仓库保留原始接口定义和随附许可。 [接口定义](spec/proto.yaml) · [上游版本](https://gitcode.com/cann/cann-bench/tree/be5b09b86dd25b9315d60c7d2ad9c6613d11d913/tasks/level2/scatter) · [许可证](LICENSE)

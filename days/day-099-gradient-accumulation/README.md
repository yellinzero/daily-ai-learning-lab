# Day 99 · 同一批故事分几次算梯度

把 [Day 98](../day-098-data-parallel) 的首批 16 条故事分给两个 CPU 进程，每个进程先读 4 条，再读 4 条。每轮做一次前向和反向，两轮结束只做一次 AdamW 更新。对照程序额外用单进程一次处理 16 条，检查分批算出的梯度和更新后的参数。

## 运行

在仓库根目录准备或校验 [Day 83](../day-083-transformer-training) 的 TinyStories 数据，然后运行双进程示例。

```bash
uv run --extra gate3 python days/day-083-transformer-training/story_data.py
lab=days/day-099-gradient-accumulation
uv run --extra gate3 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  "$lab/accumulate.py" --micro-size 4
```

终端打印 JSON。也可以直接查看[这次双进程的参考输出](reference.json)。实验会另外保存整批梯度副本用于核对，因此不用于测量显存峰值。

## 怎样看结果

先读 [accumulate.py](accumulate.py) 的 `accumulate`。在两次 `backward()` 之间找一找，哪些量会保留，哪些量重新计算。再用 `run` 对照三种算法。

- `ranks` 按进程排列。每个进程的 `rounds` 依次记录故事编号、有效目标数和损失总和。参考运行中，进程 0 的两轮分别有 475、452 个目标，进程 1 有 485、467 个。
- `increment` 是本轮新算出的梯度分量，取共享词表中 `once` 那一行的第一项。`grad` 是反向传播返回后的读数。把四个增量相加再除以 2，检查是否接近两个进程最后的 `grad`。比较每轮的 `weight` 和更新后的 `after`。
- `baseline_loss` 来自一次读完 16 条故事的对照模型。`loss` 来自按有效目标等权的累积组。`max_gradient_error` 和 `max_parameter_error` 分别比较裁剪前的梯度和更新后的参数，程序沿用 Day 98 的容差逐项检查。
- `equal_micro_logged_loss` 和 `equal_micro_max_gradient_error` 来自另一组。该组对每个微批的平均损失赋予相同权重再反向传播，记录日志时仍按所有有效目标取平均。两组日志相同，参考运行中的梯度最大绝对误差分别约为 0.00000019 和 0.00172。

## 改变每轮故事数

把命令里的 `--micro-size 4` 换成 `--micro-size 3`。各进程改为分三轮读 3、3、2 条，仍在最后一轮同步。先预测哪种算法会让最后两条故事中的目标权重偏大，再对照结果。

单进程可以直接运行 `uv run --extra gate3 python "$lab/accumulate.py" --micro-size 4`。每次更新仍有 16 条故事，这次需要在一个进程里连续做四次反向传播。

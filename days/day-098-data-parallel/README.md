# Day 98 · TinyStories 单进程与 DDP 对照

用 [Day 83 的 TinyStories 模型](../day-083-transformer-training) 做同一组训练更新。先核对不同进程读到的故事、第一次更新的损失与梯度，再比较每秒完成的有效目标数。

[data_parallel.py](data_parallel.py) 实现分布式训练，从建立通信组、划分故事到同步梯度和更新参数。本例中各进程的有效目标数可能不同，`update` 用整批有效目标数计算每步反向传播所用的损失。

[benchmark.py](benchmark.py) 调用这套训练代码，并为实验额外做两件事。它复制首步前的参数，用单进程更新一次来核对 DDP 的结果。它还让不同进程数的实验采用相同的样本顺序和补齐长度，方便比较耗时。[report.py](report.py) 根据计时记录生成报告和图。

[首步和逐步损失记录](results/reference/first-step-trace.json) · [带图计时报告](results/reference/REPORT.md) · [九次计时记录](results/reference/runs.json)

## 配置和复现

在仓库根目录安装依赖并准备 Day 83 的数据。已有文件时，数据程序核对缓存后直接复用。

```bash
uv sync --extra gate3
uv run --extra gate3 python days/day-083-transformer-training/story_data.py
```

## 先跟踪两个进程怎样完成一次更新

沿用 Day 83 的数据、词表和 `StoryTransformer`。预设每次更新合计 16 条故事，双进程各拿 8 条。以下命令记录首批数据、预测、梯度、参数，也保存全部 42 步各自的损失总和和目标数，以及训练前后的验证结果。

`python -m torch.distributed.run` 调用 PyTorch 的启动命令 `torchrun`，在本机启动指定数量的训练进程。两个进程随后加入同一个通信组。CPU 实验选用 Gloo，它是 PyTorch 用来执行进程间通信的库。汇总目标数量和梯度时，两边都能拿到同一份结果。

```bash
lab=days/day-098-data-parallel
uv run --extra gate3 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  "$lab/benchmark.py" --threads 2 --trace \
  --output "$lab/results/local/first-step-trace.json"
```

先看 `benchmark.py` 中的 `run` 怎样串起实验，再沿下表在训练源码与 JSON 之间对照。

| 要核对的计算 | 源码位置 | 打开 JSON 看什么 |
|---|---|---|
| 两个进程怎样分故事 | `data_parallel.py` 的 `make_dataloader` | `first_step.ranks` 中各进程的 `story_ids`，两个列表各有 8 条 |
| 输入、目标和预测分数怎样对应 | `data_parallel.py` 的 `make_batch`、`summed_loss` | 进程 0 的 `trace.input_tokens` 从 BOS 起，`trace.target_tokens` 从 `once` 起。`input_shape` 是 8 × 127，`score_shape` 是 8 × 127 × 4,096 |
| 每个目标怎样贡献同样的梯度权重 | `data_parallel.py` 的 `update` | 两边的 `targets` 是 927 和 952，`trace.global_targets` 都是 1,879。各进程用自己的 `loss_sum` 乘以 2 / 1,879 做反向传播 |
| 梯度怎样变成一次参数更新 | `data_parallel.py` 的 `update`，由 `benchmark.py` 的 `trace_first_update` 记录 | `local_gradient` 是同步前的本地梯度。`synced_gradient` 和 `clipped_gradient` 对应 `.grad` 裁剪前后，`weight_before` 和 `weight_after` 对应 AdamW 更新前后 |
| 与单进程更新是否一致 | `benchmark.py` 的 `compare_first_step` | `first_step` 有整批损失、梯度最大误差和参数最大误差。单进程参考模型用相同的起始参数，读两边合起来的 16 条故事 |
| 短跑中模型怎样变化 | `benchmark.py` 的 `run` 汇总 `training_history` 并调用 `evaluate` | 每步用 `loss_sum / targets` 得到整批平均交叉熵。验证集在训练前和第 42 步之后各测一次 |

**动手观察。** 用 `--warmup 1 --steps 2` 先跑三步，把首步 `local_gradient` 两项加起来再除以 2。检查它是否等于两边的 `synced_gradient`，再看梯度裁剪和 AdamW 更新发生在什么位置。

## 再比较单进程、双进程和四进程的速度

跑普通计时时省去 `--trace`。追踪运行用于读取中间量，吞吐报告使用独立计时的数据。下面的 CPU 配置把每组的 PyTorch 计算线程总数都设为 4。每次先更新 6 步热身，再计时 36 步，三组都用相同的故事顺序和补齐长度。

```bash
lab=days/day-098-data-parallel
results="$lab/results/local"

uv run --extra gate3 python "$lab/benchmark.py" \
  --threads 4 --output "$results/p1.json"

uv run --extra gate3 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  "$lab/benchmark.py" --threads 2 --output "$results/p2.json"

uv run --extra gate3 python -m torch.distributed.run --standalone --nproc-per-node=4 \
  "$lab/benchmark.py" --threads 1 --output "$results/p4.json"

uv run python "$lab/report.py" --runs "$results"/p*.json --output "$results/report"
```

用不同的输出文件名可记录多次重复实验。参考报告中每种配置测了三次，三轮依次使用 1→2→4、2→4→1、4→1→2 的运行顺序。可以用 `--steps 2 --warmup 1` 先检查流程。程序会拒绝覆盖已有的 JSON。

有 NVIDIA GPU 时，可以加 `--device cuda`，让每个进程各用一张 GPU，并通过 NVIDIA 的通信库 NCCL 汇总数据。CPU 和 CUDA 的结果各自成组生成报告。参考报告来自 CPU 实测。

## 重建参考报告

以下命令只读取实验记录，生成 Markdown 和吞吐图。重建报告本身不需要下载语料、加载模型或训练。

```bash
lab=days/day-098-data-parallel
uv run python "$lab/report.py" --runs "$lab/results/reference/runs.json" \
  --output "$lab/results/local/rebuilt-report"
```

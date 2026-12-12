# Phase 4 Gate · Tiny Transformer 与 KV 缓存

## 开始前请先阅读

- 挑战代码在 `challenge.py`，需要补全的检查在 `checks.py`。
- 完整参考实现在 `reference_solution.py`，检查的写法与容许误差见 `reference_checks.py`。完成对应任务后可逐项对照。
- 两组实验的默认配置在 `config_example.py`，记录和结论写入 `report.md`。

**本 Gate 要求完成手写多头注意力、模型正确性检查、KV 缓存及其验证，以及两组模型训练的对照报告。**

## 自查目标

用同一个 TinyStories 教学项目串起完整过程。训练时，模型根据每个位置之前的真实 Token 预测下一个 Token。生成时，程序先处理提示词并选出第一个新 Token，再把选出的 Token 追加到输入末尾，继续预测。需要解释这两条路径里模型读到的输入、损失用到的目标，以及使用缓存后哪些计算可以复用。

本练习给出 Day 83 已实现的分词、词表、数据划分、Embedding、绝对位置表、归一化、残差、前馈层和词表输出层。训练循环、验证、结果保存、绘图和选词程序也已提供。注意力与缓存的核心计算由学习者实现。

## 使用的框架与接口

在 `daily-ai-learning-lab/gates/phase-04-tiny-transformer/` 完成练习。

```text
phase-04-tiny-transformer/
├── README.md                 题目与验收标准
├── challenge.py              待补全的注意力和缓存
├── checks.py                 待补全的正确性检查
├── reference_solution.py     注意力和缓存的参考实现
├── reference_checks.py       检查的参考实现
├── framework.py              复用 Day 83/84 的模型与生成入口
├── config_example.py         两组实验配置
├── experiment.py             训练、验证、报告数据和加载续写
├── benchmark.py              固定输入的缓存计时
├── report.md                 实验报告模板
├── tests/                    参考实现的离线测试
└── results/                  当次实验结果
```

B 是故事数，T 是输入位置数，D 是每个位置的向量维度，H 是注意力头数，V 是词表大小。每头维度为 D/H。

## Tasks

### Task 1 · 独立实现多头注意力

补全 `ManualAttention.project(x)` 和 `ManualAttention.attend(q, k, v, causal_mask, padding_mask=None)`。

- `project` 接收 `(B,T,D)`，返回分头后的 Q、K、V，各为 `(B,H,T,D/H)`。使用框架提供的 Q/K/V 权重和偏置。
- `attend` 接收分头后的 Q、K、V，完成缩放点积、掩码、Softmax、加权汇总、多头合并和输出层。返回 `(B,查询位置数,D)`。因果掩码是 `(查询位置数,Key 位置数)`，PAD 掩码是 `(B,Key 位置数)`，两种掩码中的 `True` 均表示屏蔽。缓存模式下查询位置可能只有一个。
- 可以使用 PyTorch 的张量运算、`F.linear`、`nn.Linear` 和自动微分。核心计算使用自己实现的路径。`nn.MultiheadAttention` 和 `scaled_dot_product_attention` 只用于对照。

### Task 2 · 用证据检查训练计算

补全 `attention_equivalence(model_class)` 和 `training_invariants(model_class)`。检查失败时抛出断言错误，通过后返回可写入 JSON 的结果。

1. 固定模型参数、输入、掩码和传回的上游梯度，对照 Day 83 的注意力输出、输入梯度和 Q/K/V、输出层的权重及偏置梯度。报告最大绝对误差和选用的容许误差。至少使用两个头和有右侧 PAD 的样本。
2. 手工写一批变长故事，核对 BOS、EOS、目标右移、PAD 和输出形状。检查增加右侧 PAD 后，有效位置的词表分数和有效目标的平均损失是否一致。
3. 分别只修改同一篇故事的后文、同批另一篇故事，比较哪些词表分数应该保持一致。再验证一次实际训练更新会改变注意力权重。说明每个检查能发现哪种错误。

### Task 3 · 实现并验证 KV 缓存

补全 `TinyTransformer.forward_cached(ids, cache=None)` 与 `cache_parity(model_class)`，缓存路径用于单条无 PAD 的续写。

- **先处理提示词（Prefill）。** 把整段提示词一次交给模型。返回每个输入位置的词表分数，并按 Block 顺序保存各层的 K 和 V。每层的 K、V 形状都是 `(1, H, 已处理位置数, D/H)`。
- **再逐个处理新 Token（Decode）。** 每次只传一个新 Token，位置编号接在前文之后。只为它计算 Q、K、V，用它的 Q 读取前文和它自己的 K、V。返回这个位置的词表分数和追加了新 K、V 的缓存。
- **检查缓存是否正确。** 用同一个模型和同一串输入，每轮对照「重算整个前缀」和「复用缓存」得到的整份词表分数。核对实际查到的位置编号、每层缓存的形状和长度，以及旧位置的 K、V 有没有变。分别检查遇到 EOS、生成数量达到上限、输入位置用完时怎样停止。位置用完时，仍可用最后一组分数选出一个 Token，但无法再输入它预测下一词。
- **比较耗时和缓存大小。** 用训练后选出的同一个模型，在同一设备上，让两种方式处理同样的提示词和后续 Token。分别记录处理提示词和后续 Token 的用时，再记录最后保存的 K、V 占多少字节。

### Task 4 · 比较两种模型并完成报告

只改变 Block 数。默认比较 1 个和 2 个 Block，两组共享同一份词表、数据子集、样本顺序、训练轮数和批大小，因此处理的有效目标 Token 总数相同。其余模型维度和训练参数按同一份配置设置。

| 设置 | 默认值 |
|---|---|
| 最大输入长度、输入向量维度 | 128、64 |
| 注意力头数、前馈中间维度 | 4、128 |
| 词表上限 | 2,048 |
| 训练、验证、测试故事数 | 1,024、128、128 |
| 训练轮数、批大小、学习率 | 2、8、0.001 |

使用 Day 83 已划分的 TinyStories 数据。各集合按原顺序取符合位置长度的故事，词表沿用 Day 83 的训练集建表规则。运行记录中保存数据来源和校验值、实际样本数和有效目标数。

对照两组参数量、训练耗时、验证损失曲线和固定提示词的续写。每组选出验证损失最低的权重，再根据验证损失从两组中选出一个模型做最终测试。解释观察到的变化和实验条件。续写样例可以帮助定位现象，结合损失与可比较的样例再得出结论。

## 运行方式

在 `daily-ai-learning-lab` 仓库根目录安装 PyTorch 依赖并准备或复用 Day 83 的数据：

```bash
uv sync --extra gate3
uv run --extra gate3 python gates/phase-04-tiny-transformer/challenge.py --stage prepare
```

默认使用 `config_example.py`。如需调整参数，将它复制为同目录的 `config.py`。希望使用已有的其他数据目录时，给准备和训练命令都传入 `--data-dir`。

补全相应任务后，先运行正确性检查，再训练：

```bash
uv run --extra gate3 python gates/phase-04-tiny-transformer/challenge.py --stage check
uv run --extra gate3 python gates/phase-04-tiny-transformer/challenge.py --stage train
```

训练命令加 `--quick` 可用少量样本检查流程。正式对照用同一份配置完成两组训练，并在报告里注明实际预算。

训练后，比较缓存耗时并用选定的模型续写：

```bash
uv run --extra gate3 python gates/phase-04-tiny-transformer/challenge.py --stage benchmark --tokens 20 --repeats 5
uv run --extra gate3 python gates/phase-04-tiny-transformer/challenge.py --stage generate --cache --prompt "once upon a time, there was a little girl named lily."
```

计时时在提示词后输入固定的 Token ID，两种路径逐轮使用一样的输入。程序先热身，再记录多次计时的中位数。K/V 字节数只统计各层实际保存的 K、V 数值。续写时只用词表已有的 Token，`--tokens` 设置新增 Token 上限，省略 `--cache` 时使用重算完整前缀的方式。

挑战结果默认在 `results/challenge/`。`checks.json` 保存检查结果，`metrics.json` 保存两组设置、训练记录、所有固定提示词续写和最终测试，`loss.png` 是对照图，`best.pt` 是选定模型，`benchmark.json` 保存计时。指定 `--output` 可以把本次记录放到另一个目录。

完成练习后，把命令中的 `challenge.py` 换为 `reference_solution.py` 可运行完整参考实现，参考结果默认在 `results/reference/`。验收以你自己实现的代码、检查和报告为准。 参考实现的离线测试可用下列命令运行。

```bash
uv run --extra gate3 python -m unittest discover -s gates/phase-04-tiny-transformer/tests -v
```

## 最终提交物

- 已完成的 `challenge.py` 和 `checks.py`。
- 检查记录、缓存耗时与数据量、两组模型的训练指标、选定模型和验证曲线。
- 填写完的 `report.md`，说明每项检查的理由、比较条件、能从结果支持的结论和仍需验证的解释。

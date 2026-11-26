# Day 83/84 · 用 TinyStories 训练并生成短故事

Day 83 沿一批故事解释切分、BOS/EOS、移位、PAD、两种注意力掩码、有效目标损失、参数更新和验证选择。Day 84 加载同一个模型，追踪下一词选择、输入追加、EOS 停止及真实续写。

这个项目把训练和生成放在同一份代码中。建议先看实际结果，再按下面的步骤学习数据处理、模型计算、参数更新和逐 Token 生成。模型从随机参数开始训练，不加载现成大模型。

## 先看训练结果

在 GitHub 中阅读 [带图的参考报告](results/tinystories-reference/REPORT.md)。下载项目后，也可以直接用浏览器打开 [REPORT.html](results/tinystories-reference/REPORT.html)：图片已经嵌入 HTML，单个文件可以离线阅读，不依赖外部服务。

报告按问题解释实际结果，而不只是罗列数字：

1. 训练与验证损失怎样变化，是否对未参与更新的故事也有改善。
2. Transformer 与词频统计、相邻 Token 统计相比，预测是否更好。
3. 同一个故事开头采用不同温度时，下一 Token 的概率怎样变化。
4. 生成前几步选出了什么，输入怎样随着选词变长。
5. 续写为何停止、有多少机械重复，以及全部十二份原始续写的具体表现。

参考报告还附有针对三份贪心解码结果预先编写的阅读说明，引用原文指出语法、角色和情节衔接问题。这些说明只对应当前参考输出，不会自动套用到你重新训练产生的故事。

**报告由固定程序生成，不调用大模型或外部 API，不需要 API Key。** 训练完成时会自动生成图表和报告。安装项目依赖后，也能只用公开的三个 JSON 记录重建参考报告，无需模型权重、训练语料或网络：

```bash
uv run python days/day-083-transformer-training/reporting.py --results days/day-083-transformer-training/results/tinystories-reference
```

重新训练后，把 `--results` 换成自己的结果目录即可。图表使用系统字体。

## 怎样学习这个项目

先看上面的参考报告，知道模型最后要完成什么任务，再按以下顺序读代码。第 1–4 步对应 Day 83 的训练过程，第 5 步对应 Day 84 的生成过程，第 6 步帮助核对和解释结果。每一步都包含阅读位置、动手操作和需要能够回答的问题，不必从文件第一行读到最后一行。

代码注释中的 B、T、D、V 分别表示故事数、输入位置数、向量维度、词表大小。看见形状时，先把每一维对应到这些含义，再看具体数值。

### 1. 先运行不需要下载数据的小型检查

安装好项目依赖后，在仓库根目录运行：

```bash
uv run --extra gate3 python days/day-083-transformer-training/test_experiment.py
```

这四项检查使用临时创建的小模型和两条短序列，不下载 TinyStories，也不需要训练好的权重。终端显示 `OK`，表示被检查的计算关系成立，不表示正式模型已经学会写故事。

打开 [test_experiment.py](test_experiment.py)，先看 `setUp` 准备了哪两条序列，再看每个 `test_...` 函数的说明。暂时不必弄懂所有断言写法；先记住要核对的四件事：输入目标是否错开、能否提前读取答案、参数能否通过训练改变、保存加载与生成停止是否正确。

**应能回答：** 为什么检查计算是否正确，与评估故事写得好不好，需要分开进行？

### 2. 用两句文字理解输入和正确目标

读 [story_data.py](story_data.py) 的 `tokenize`、`load_data`、`collate`，先跳过网络读取和文件校验部分。使用下面两句教学文本，在纸上写出切分后的 Token：

```text
A：lily found a red ball.
B：tom ran.
```

它们只用于演示数据处理，正式训练使用筛选出的完整短故事。按代码给每句加 BOS、EOS，然后分别去掉末尾、去掉开头，得到输入 X 和正确目标 Y。最后在较短的 X、Y 末尾分别添加 PAD。

本例 A、B 补齐后均为七个位置，有效目标共 11 个，包括两个 EOS，不包括三个 PAD。

**动手观察：** 在 `test_shift_padding_and_loss` 中找到对 X、Y 的断言。该检查使用两条更短的数字 ID 序列，补齐后形状为 2 × 3，有五个有效目标；它与上面的两句文字不是同一批数据，但移位和填充规则相同。可以在 `collate` 返回前临时打印 `x`、`y` 和它们的 `shape`，再只运行这一项检查：

```bash
uv run --extra gate3 python days/day-083-transformer-training/test_experiment.py StoryChecks.test_shift_padding_and_loss
```

对照 `setUp` 中的两条原始序列和打印结果，确认各列 X、Y 的对应关系。观察后删除临时打印即可。

**应能回答：** 为什么 BOS 属于输入、EOS 属于最后一个目标？为什么要每句先移位，再补 PAD？UNK 替代了哪些词，又损失了什么信息？

### 3. 跟踪一次前向计算

先读 [model.py](model.py) 的 `StoryTransformer.__init__` 和 `StoryTransformer.forward`，弄清 ID 怎样查词向量、加位置向量、依次经过多个 Block，最后变成词表分数。再读 `Block.forward`，查看两次归一化和残差相加。

按正式模型的配置，上面两句教学文本的形状依次是：

```text
输入 ID：            2 × 7
词向量与位置相加：   2 × 7 × 128
每个 Block 的输出：  2 × 7 × 128
最终词表分数：       2 × 7 × 4096
```

这里的 2 是故事数，7 是本批输入位置数；4096 表示每个位置都要给整个词表打分。第 1 步的检查故意使用更小的结构，数值不同，但各维度的含义相同。

**动手观察：** 阅读 `test_future_padding_and_other_story_cannot_change_valid_prefix`。它只修改后面的输入，再比较前面位置的输出；把这项操作与 `forward` 中的因果掩码对应起来。同时找到输入 PAD 掩码，确认它排除的是被读取的 Key/Value 列，不是把 PAD 查询位置的输出全部设为零。

**应能回答：** 为什么输入里已经有完整文本，模型仍不能提前读取答案？两次残差分别把哪两个向量相加？输入查表和输出打分为什么引用同一个参数对象？

注意力内部的 Q/K/V 投影、分头、Softmax 和汇总由 PyTorch 的 `MultiheadAttention` 完成。这里先理解调用所需的输入、掩码与输出，不要求从库的源码开始阅读。

### 4. 理解参数更新，再完成一次正式训练

读 [train.py](train.py) 的 `run`。先找到训练循环中的清梯度、前向计算、交叉熵、`backward()`、梯度裁剪和 `optimizer.step()`，再读 `evaluate` 和保存 `best.pt` 的条件。

**动手观察：** 回到 `test_shift_padding_and_loss`，比较框架交叉熵与只对有效目标取平均的计算；再看 `test_short_story_can_be_learned`，观察反复训练两条小序列后损失是否下降。前者检查损失算得对不对，后者检查反向传播和优化器是否真正生效，都不能代替独立测试集的评估。

理解这些步骤后，按下文“先准备数据”和“训练”运行正式实验。完成后打开自己结果目录中的 `REPORT.html`，对照 `train.py` 找到训练曲线、验证选择和最终测试分别来自哪一步。无需让自己的每个数值与参考结果完全一致；先检查记录和计算是否正确，再解释差异。

**应能回答：** 为什么 `backward()` 后参数还没有更新？忽略 PAD 时，平均损失的分母是什么？为什么按验证损失保存模型，最后还要使用测试集？

### 5. 加载同一个模型，观察文字怎样逐步生成

读 [generate.py](generate.py) 的加载过程，再读 [model.py](model.py) 的 `generate`。重点看 `model(ids)[0, -1]` 为什么只取最后位置的分数，以及选出的 ID 怎样追加到下一轮输入。

**动手比较：** 使用下文“生成”的命令，固定同一份 `best.pt`、同一个提示词和随机种子，分别设置 `--temperature 0`、`--temperature 0.7`、`--temperature 1`。比较输出的措辞、重复和停止原因，再查看报告中的前五步记录：只要没有选中 EOS 并继续生成，下一轮输入就比本轮多一个位置。

修改温度只改变选词方法，不重新训练模型。单独运行 `generate.py` 会把这次续写显示在终端，不会自动改写训练报告中预先固定的十二份样例。

**应能回答：** 为什么训练时使用原文作为后续输入，生成时却追加模型自己选出的词？为什么选中 EOS 与达到数量上限不能当作同一种结束？生成时有没有改变参数？

### 6. 把图表与测量对应起来

先读 [train.py](train.py) 的 `statistical_baselines`，理解为什么要与只看词频、只看前一个 Token 的方法比较。再对照报告，找到相同测试目标上的交叉熵和准确率。实际续写还要另行检查语法、角色与情节，不能只看一个分数。

想了解图表怎样产生时，再读 [analyze.py](analyze.py) 的 `make_report`，以及 [reporting.py](reporting.py) 的 `read_records`、`plot_results`、`build_report`。它们先整理测量记录，再按固定规则绘图和写解释，不调用大模型。HTML 排版可以最后再看，不影响理解模型训练。

**动手验证：** 使用上方的 `reporting.py` 命令，从参考 JSON 重新生成报告，不需要模型权重或训练数据；再运行 `test_reporting.py`，查看它怎样在禁止联网、缺少模型权重的条件下检查报告，并阻止把旧样例的阅读说明套在新输出上。

**学完后应能说明：** 一篇故事怎样变成目标和损失，损失怎样推动参数更新；训练好的模型怎样逐步选词；哪些证据说明预测改善，哪些问题仍要直接阅读续写才能判断。

## 先准备数据

在 `daily-ai-learning-lab` 仓库根目录运行：

```bash
uv run --extra gate3 python days/day-083-transformer-training/story_data.py
```

程序从 [TinyStories 官方数据](https://huggingface.co/datasets/roneneldan/TinyStories) 的固定版本按需读取文本，按官方结束分隔符取故事记录。选择正文长 20–127 个词/标点 Token 的记录，保留记录全文，不截断正文；规范化后在三组之间去重。

- 官方 train 中取 50,000 篇，作为训练集。
- 官方 valid 中取 1,000 篇，其中前 500 篇作为验证集，后 500 篇作为测试集。
- 三份 JSONL 合计 27.02 MB，保存在 `data/tinystories/`；同目录 `manifest.json` 记录来源版本、选取规则、数量、字节数与 SHA-256。

首次运行上面的命令会准备数据，已有数据时会检查并复用本地文件。为了筛出足够短的故事，需要顺序扫描比最终子集更多的原文，因此网络读取量大于最终保存的 27 MB；达到需要数量后关闭连接，不保存全量数据。

**数据、下载缓存和模型权重均由 Git 忽略，不提交到仓库。** 仓库只保留下载和处理程序、来源说明、小型测量记录与报告。`gate3` 是项目现有的 PyTorch 可选依赖名称，本实验复用它。

## 训练

```bash
uv run --extra gate3 python days/day-083-transformer-training/train.py
```

默认 CPU 四线程、6,000 步、每批 16 篇故事，结果写入 `results/local-tinystories/`。支持 `--device mps`、`--device cuda`，须本机确实具备对应设备；小模型在 GPU 上不一定更快。

再次运行请指定新目录，程序不会覆盖已有实验：

```bash
uv run --extra gate3 python days/day-083-transformer-training/train.py --output days/day-083-transformer-training/results/local-second
```

训练程序自动生成：

| 文件 | 内容 |
|---|---|
| `best.pt` | 验证损失最低的模型、结构、词表、优化器和数据来源 |
| `metrics.json` | 数据量、UNK 比例、配置、训练/验证曲线、测试指标 |
| `samples.json` / `samples.md` | 三个固定提示词、四种选择方法的全部十二份续写与停止原因 |
| `generation_analysis.json` | 固定提示词的首步概率、教学批次的 X/Y、重复统计 |
| `REPORT.md` | 按问题解释结果，嵌入训练、测试、选词及生成检查图表 |
| `REPORT.html` | 相同内容的独立 HTML，图片嵌入文件，可直接用浏览器离线打开 |
| `figures/*.png` | 五张根据实际记录绘制的图，不含模拟成绩 |

[参考运行报告](results/tinystories-reference/REPORT.md) · [全部参考续写](results/tinystories-reference/samples.md) · [原始记录](results/tinystories-reference/metrics.json)

## 生成

训练完成后，加载同一个 `best.pt`：

```bash
uv run --extra gate3 python days/day-083-transformer-training/generate.py --checkpoint days/day-083-transformer-training/results/local-tinystories/best.pt --temperature 0.7 --count 100 --seed 84
```

默认提示词为 `once upon a time, there was a little girl named lily.`，与报告一致。可用 `--prompt 'one day, tom found a small dog.'` 更换。

- `--temperature 0` 是本程序使用贪心解码的约定，不会除以零。
- `--temperature 1` 按原始有效候选的概率采样。
- `--temperature 0.8 --top-k 20` 从最高分的二十个候选中采样。

生成时屏蔽 PAD/BOS/UNK，保留 EOS。EOS 停止、新增上限、输入长度上限分别记录；实际新增数包含可能选出的 EOS，但展示文字时隐藏 EOS。达到长度上限不等于故事自然结束。

模型最多输入 128 Token，不自动裁掉旧内容，也不使用 KV 缓存。提示词必须在词表中；未知词会明确报错。生成不更新模型参数。

## 实现依据与教学选择

- 模型连接依据 [GPT-2 官方代码](https://github.com/openai/gpt-2/blob/master/src/model.py)：Pre-Norm、可学习位置 Embedding、最终 LayerNorm、输入输出权重绑定。
- 注意力、损失和优化分别使用 [MultiheadAttention](https://docs.pytorch.org/docs/2.15/generated/torch.nn.MultiheadAttention.html)、[CrossEntropyLoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html) 和 [AdamW](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html)。
- 数据研究背景见 [TinyStories 论文](https://arxiv.org/abs/2305.07759)。数据由 GPT-3.5/GPT-4 生成，使用简单英语故事；本实验只用筛选的小型子集，不声称复现论文结果。

本实验把词语和标点切成 Token，统一小写，词表为训练集最常见的 4,092 项及 PAD/BOS/EOS/UNK。它不是 GPT-2 的字节级 BPE。词级生成直接选择词表中的完整词，能减少字符拼写问题，但不保证语法、叙事或事实正确。

模型有 3 个 Block、每块 4 个头、d_model=128、d_ff=512、输入上限 128，共 1,135,744 个独立参数。AdamW 学习率 0.001、权重衰减 0.01、梯度裁剪阈值 1，无 Dropout。这些是教学实验的明确配置，不是最优配置的推导。

## 检查与报告

```bash
uv run --extra gate3 python days/day-083-transformer-training/test_experiment.py
uv run python days/day-083-transformer-training/test_reporting.py
uv run --extra gate3 python days/day-083-transformer-training/analyze.py --results days/day-083-transformer-training/results/local-tinystories
```

检查移位、EOS/PAD、有效目标均值、PAD 分数梯度、未来不可见、同批文本独立、保存重载、实际学习和生成不改参数。报告使用预先固定的提示词和选择设置，全部输出均保留；重复率和 EOS 停止率不作为综合质量评分。

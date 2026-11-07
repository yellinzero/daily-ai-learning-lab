# Phase 3 Gate · 字符级 RNN、LSTM 与长序列对照实验

## 开始前请先阅读

- [Gate 3 Challenge](https://github.com/yellinzero/daily-ai-learning-lab/blob/main/gates/phase-03-char-rnn/challenge.py) 是需要补全的**挑战代码**，其中的核心函数保留为空实现。
- [Gate 3 参考答案](https://github.com/yellinzero/daily-ai-learning-lab/blob/main/gates/phase-03-char-rnn/reference_solution.py) 提供完整实现，用于完成练习后核对。
- [Gate 3 实验配置](https://github.com/yellinzero/daily-ai-learning-lab/blob/main/gates/phase-03-char-rnn/config_example.py) 集中设置模型大小、训练次数、学习率、生成温度等参数。
- [Gate 3 交互入口](https://github.com/yellinzero/daily-ai-learning-lab/blob/main/gates/phase-03-char-rnn/interact.py) 用于加载训练好的模型并续写文本，使用方法见[交互续写](#交互续写)。
- [Gate 3 报告模板](https://github.com/yellinzero/daily-ai-learning-lab/blob/main/gates/phase-03-char-rnn/report.md) 用于记录四组实验的结果与分析。

请先独立完成 Challenge，再查看参考答案。

**本 Gate 要求完成两种可训练的模型、四组对照实验、交互续写、训练曲线、生成样例和实验报告。**

## 自查目标

把 Phase 3 的知识接成一条完整路径：

```text
文本
  → 每个字符对应一个 ID
  → 按长度切成输入和右移一位的目标
  → Embedding 查表
  → RNN 或 LSTM 逐步更新状态
  → 每个位置输出词表分数
  → 交叉熵 loss
  → BPTT 求梯度
  → 更新参数
```

完成后，应能解释每一步的数据从哪里来，以及序列变长以后，loss、梯度传播和续写结果发生了什么变化。

## 开始前：什么是字符级下一字符预测

这次要做一个**逐个字符阅读文本，并预测下一个字符的小程序**。先用基础 RNN 实现，再把中间的状态更新方式换成 LSTM，观察两种模型怎样学习。

例如，用 `hello` 组成一条训练样本：

```text
依次输入：h  e  l  l
正确答案：e  l  l  o
```

程序读到 `h` 后预测下一个字符，答案是 `e`；继续读入真实的 `e`，预测下一字符，答案是 `l`。每个位置都给出一个预测，最后把这些位置的交叉熵取平均，得到这次训练的 loss。

刚开始，参数是随机初始化的，预测通常不准。程序反复执行“预测 → 计算 loss → 反向传播 → 更新参数”，逐渐提高真实下一字符的概率。训练后给它一个开头，让它把自己选出的字符接着输入，就能续写文本。

## 使用的参考库与骨架

本 Gate 使用 PyTorch 保存张量、组装模型和自动计算梯度，使用 Matplotlib 绘制实验曲线。

配套代码位于 `daily-ai-learning-lab/gates/phase-03-char-rnn/`。在 `challenge.py` 中完成核心函数，在 `report.md` 中填写实验报告。

```text
phase-03-char-rnn/
├── README.md          题目、接口、运行步骤和完成标准
├── challenge.py       核心函数骨架与运行入口
├── reference_solution.py  完整参考实现
├── config_example.py  默认配置示例
├── config.py          本地实验配置（从示例复制，不纳入 Git）
├── experiment.py      实验调度、评估、记录与绘图
├── interact.py        加载模型，输入开头并查看续写
├── data/              训练文本与来源
├── results/           实验结果
└── report.md          实验报告模板
```

框架已提供数据划分、模型层初始化、实验调度、评估、结果保存、绘图和终端交互入口。

需要自行实现的部分：

```text
encode(text, stoi)
decode(ids, itos)
get_batch(split_ids, batch_size, T, *, generator, device)
RNNLM.step(x_t, h_prev)
CharacterLM.forward(X, state=None, retain_states=False)
train_step(model, X, Y, optimizer, clip=1.0)
generate(model, prefix, new_chars, stoi, itos, seed, temperature=1.0)
LSTMLM.step(x_t, h_prev, c_prev)
state_gradients(model, X, Y)
```

根据已学内容独立补全这些函数。

允许使用 `nn.Embedding`、`nn.Linear`、自动微分、交叉熵和 `torch.optim.Adam`。不直接调用 `nn.RNN`、`nn.LSTM` 及它们的 Cell 类，不要求手写 backward 或 Adam。模型从随机初始化开始。

## 运行方式

在 `daily-ai-learning-lab` 仓库根目录安装依赖：

```bash
uv sync --extra gate3
```

首次运行前，复制默认配置，按需修改生成的 `config.py`：

```bash
cp -n gates/phase-03-char-rnn/config_example.py gates/phase-03-char-rnn/config.py
```

下载语料到 `data/input.txt`：

```bash
uv run --extra gate3 python gates/phase-03-char-rnn/challenge.py --stage prepare
```

## 自动检查

完成核心函数后执行：

```bash
uv run --extra gate3 python -m unittest discover -s gates/phase-03-char-rnn/tests -v
```

检查 `challenge.py` 的字符编码、窗口边界、RNN/LSTM 计算、状态传递、生成与梯度诊断，以及交互入口。

## 已知条件

语料使用 Tiny Shakespeare 英文文本，保留空格、标点和换行。先按原文顺序划分为 80% 训练集、10% 验证集、10% 测试集，再在各集合内部切窗口。词表仅根据训练集建立，验证和测试中的未知字符映射到 UNK。

本练习采用**字符级词表**：将训练文本中的字符去重、排序后分配 ID，每个字符就是一个 token，空格、标点和换行也各占一个。例如 `hello` 会拆成 `h`、`e`、`l`、`l`、`o`。这里不训练 BPE 等子词分词规则，重点是实现 RNN、LSTM 的训练与生成。

B 表示 batch 大小，D 表示 Embedding 维度，H 表示隐藏维度，T 表示窗口长度，V 表示含 UNK 的词表大小。

四组实验默认采用以下配置，参数统一在 `config.py` 的 `CONFIG` 中设置：

| 组别 | 模型 | T | 默认更新次数 | 目标字符总数 |
|---|---|---:|---:|---:|
| A | RNN | 32 | 20,000 | 10,240,000 |
| B | RNN | 128 | 5,000 | 10,240,000 |
| C | LSTM | 32 | 20,000 | 10,240,000 |
| D | LSTM | 128 | 5,000 | 10,240,000 |

统一 B=16、D=32、H=128、Adam 学习率 0.001、裁剪阈值 1.0、随机种子 42。每个 batch 状态置零，不跨 batch 延续，不添加 Padding、Dropout 或多层网络。

默认四组使用同一批 32 个长度 128 的验证窗口，每处理 51,200 个目标字符验证一次，末步也会验证。若调整 B 或 T 后间隔无法整除，程序在达到该字符数后的第一个完整训练步验证。最佳模型按验证 loss 选择，选定后仅测试一次，不根据测试结果调整配置。

## 调整实验配置

默认值见 `config_example.py`，实际运行读取本地 `config.py`。训练效果不好时，可以自行修改 `config.py` 中的参数进行测试。建议每次只改一项，对比验证 loss 和相同开头、种子的生成样例。

| 配置项 | 默认值 | 用途 |
|---|---|---|
| `D` / `H` | 32 / 128 | 字符向量和记忆状态的长度；增大会增加模型参数与计算量 |
| `B` | 16 | 每次训练同时处理多少段文本 |
| 各组 `T` / `steps` | 见上表 | 训练窗口长度与参数更新次数 |
| `lr` / `clip` | 0.001 / 1.0 | 学习率与梯度裁剪阈值 |
| `generation_prefix` / `new_chars` | `First Citizen:` / 300 | 生成样例的开头与新增字符数 |
| `generation_seeds` | `[1, 2, 3]` | 生成样例使用的随机种子 |
| `temperature` | 1.0 | 生成温度，必须大于 0；可试 0.8，更保守，也可能更重复 |

数据划分、评估窗口、验证频率、诊断样本数、随机种子和计算设备也在同一文件中配置，各项均有注释。

修改 D、H 后需要重新训练；只调整生成温度、长度或种子时，可以直接使用已有模型。增加模型大小或训练次数不保证生成结果一定更好。

做四组对照时，保持各组 `B*T*steps` 相等，并使用相同的验证窗口与生成设置。修改过的配置和观察结果写入报告；调参依据使用验证集，最终选定后再评估测试集。

## Tasks

### Task 1 · 编码和样本

补全 `encode(text, stoi)`、`decode(ids, itos)` 和 `get_batch(...)`。

- `stoi` 是字符到整数 ID 的映射，`stoi['<UNK>']` 为 0；`itos` 是反向列表，0 对应显示用占位符。
- `get_batch` 接收当前集合的一维 CPU 整数 Tensor，返回指定设备上的两份 `torch.long` Tensor，shape 都是 `(B,T)`。
- 随机抽样使用传入的 CPU `generator`。一个样本需要连续 T+1 个字符，不能跨集合边界。
- 只包含已知字符时，编码再解码应还原原文。

完成后执行：

```bash
uv run --extra gate3 python gates/phase-03-char-rnn/challenge.py --stage data
```

`hello` 的输入和目标应分别为 `hell`、`ello`。

### Task 2 · RNN 单步状态更新

补全 `RNNLM.step(x_t, h_prev)`。输入 shape 分别是 `(B,D)` 和 `(B,H)`，返回 **tuple `(h_t,)`**，其中 h_t 是 `(B,H)`。这是为了让两类模型共用时间循环；单元素 tuple 的逗号不能省略。

已有 `x_to_h`、`h_to_h` 两个线性层。不要在 step 内新建模型层。

### Task 3 · 时间循环

补全 `CharacterLM.forward(X, state=None, retain_states=False)`，两类模型共用此方法。

返回三项：

| 返回项 | 约定 |
|---|---|
| logits | `(B,T,V)`，未经过 Softmax 的词表分数 |
| final_state | RNN 为 `(h,)`，LSTM 为 `(h,c)` |
| trace | 默认空列表；开启状态梯度诊断时，保存每个时间步的原状态 tuple |

`state=None` 时调用已有的 `initial_state(B)`；显式传入状态时继续使用它。`self.step(x_t, *state)` 的返回值始终是 tuple。Embedding 和输出层已经创建，所有位置共享参数。改变 T 不应增加参数量。

`retain_states=True` 时，对每一步实际参与后续计算的状态张量调用 `retain_grad()` 并保留它们，供 Task 8 使用。不要用最后额外堆叠出的新张量代替这些节点。

### Task 4 · 单次训练更新

补全 `train_step(model, X, Y, optimizer, clip=1.0)`，返回 Python 浮点数 `(loss, grad_before_clip)`。

使用所有 B*T 个位置的平均交叉熵、自动微分，以及传入 `clip` 的参数总梯度裁剪（默认 1.0）。交叉熵输入是 logits 和整数目标。正确处理梯度清空及参数更新；窗口内部不要 detach 或重置状态。

编码、RNN 状态更新、时间循环和单次训练更新的检查命令：

```bash
uv run --extra gate3 python gates/phase-03-char-rnn/challenge.py --stage rnn
```

该命令检查输出 shape，以及固定小批量训练时 loss 是否下降。

### Task 5 · 生成

补全 `generate(model, prefix, new_chars, stoi, itos, seed, temperature=1.0)`。返回包含原前缀和新增字符的完整字符串。将 logits 除以 `temperature` 后做 Softmax，再按概率采样；温度必须是大于 0 的有限数值，默认 1.0。固定给定 seed；读完前缀后连续传递状态，每次只读刚生成的字符，避免重复读取历史。

生成时关闭梯度记录，结束后恢复模型原模式。

### Task 6 · LSTM 单步状态更新

补全 `LSTMLM.step(x_t, h_prev, c_prev)`，返回 `(h_t,c_t)`。使用已提供的 `x_gates`、`h_gates` 四个分支，名称为 f、i、o、g。两个状态的 shape 均为 `(B,H)`。

```bash
uv run --extra gate3 python gates/phase-03-char-rnn/challenge.py --stage lstm
```

同样需要通过 shape 和固定小批量 loss 下降检查。RNN 与 LSTM 分别训练，不串联。

### Task 7 · 完成四组长短序列实验

运行四组实验，比较模型结构和训练窗口长度对 loss、梯度传播及生成结果的影响。各组使用相同的训练目标字符预算，完整配置见“已知条件”。

### Task 8 · 最后一步的信号能传回多远

这是本练习额外编写的**诊断工具**，用于观察梯度沿时间传播的情况，帮助比较 RNN 和 LSTM。它在训练结束后执行，不是正常训练或生成所必需的步骤，也不会更新模型参数。

补全 `state_gradients(model, X, Y)`。开启求导，仅用最后位置的交叉熵反向传播，不裁剪、不更新参数。读取 forward 保存的各步原状态节点的梯度，逐样本计算 L2 范数，再对 batch 平均。LSTM 分别记录 h、c。

返回字典 `distance`、`h`，LSTM 还包含 `c`，每个值都是长度 T 的 Python 列表。按时间正序排列，对应距离 `[T-1,...,0]`；距离 0 是最后一步。原始零值保留为 0，绘图时仅将显示下限设为 1e-30。

结束后清空参数梯度并恢复模型原模式。诊断使用固定验证窗口中的前 `diagnostic_count` 条（默认 16 条），各组完全相同。

## 运行完整实验

完成全部核心函数后，运行四组对照实验：

```bash
uv run --extra gate3 python gates/phase-03-char-rnn/challenge.py --stage run
```

需要排查实验流程时，可使用缩小训练量的调试命令：

```bash
uv run --extra gate3 python gates/phase-03-char-rnn/challenge.py --stage run --divisor 100
```

默认配置下，调试时四组训练步数为 200/50/200/50。

默认使用 CPU，无需独立显卡；也可通过 `--device mps` 或 `--device cuda` 使用 GPU，覆盖配置文件中的设备设置。设备较慢时，可统一使用 `--divisor 2` 等缩减训练量，并在报告中记录。

调参时可以先只跑一组，例如 C 组；完成 Gate 仍需补齐四组对照：

```bash
uv run --extra gate3 python gates/phase-03-char-rnn/challenge.py --stage run --groups C
```

结果保存在 `results/时间戳/`，也可用 `--output` 指定新的保存目录：

```text
results/时间戳/
├── experiment_config.json        本次实际生效的完整配置
├── summary.json                  各组结果汇总
├── loss.png                      训练与验证 loss 曲线
├── parameter-gradients.png       参数梯度曲线
├── state-gradients.png           状态梯度曲线
├── data.json                     数据与词表
├── eval_windows.json             固定评估窗口
├── A/                            RNN，训练窗口 32
│   ├── best.pt                   验证 loss 最低的模型参数
│   ├── config.json               实验配置
│   ├── metrics.jsonl             逐步训练记录
│   ├── summary.json              本组结果
│   ├── generated_before.json     训练前的生成样例
│   ├── generated_after.json      训练后的生成样例
│   └── state_gradients.json      状态梯度记录
├── B/                            RNN，训练窗口 128
├── C/                            LSTM，训练窗口 32
└── D/                            LSTM，训练窗口 128
```

B、C、D 内的文件与 A 相同。

从既有记录重画三类图：

```bash
uv run --extra gate3 python gates/phase-03-char-rnn/challenge.py --stage plot --output gates/phase-03-char-rnn/results/你的时间戳目录
```

## 交互续写

完成核心函数并训练后，运行 `interact.py` 加载模型，输入开头即可查看续写。

在仓库根目录执行，把 `你的时间戳目录` 替换成 `results/` 下实际生成的文件夹名：

```bash
uv run --extra gate3 python gates/phase-03-char-rnn/interact.py \
  --run gates/phase-03-char-rnn/results/你的时间戳目录 \
  --group D
```

- `--run` 指向保存模型的那次实验目录。
- `--group D` 选择 D 组的 LSTM；改成 A、B、C 可尝试其他已训练的组。
- 默认沿用该模型保存时的生成长度、温度和第一个生成种子；旧模型记录缺少这些字段时使用 300、1.0、1。

启动后依次输入：

```text
开头：First Citizen:
新增字符数 [300]：100
```

程序会显示这段开头和新增的 100 个字符。随后可以输入另一个开头继续尝试；长度直接回车使用默认值（默认配置为 300），输入 `/quit` 或按 `Ctrl+C` 退出。每次续写从新输入的开头开始。

也可以直接生成一次：

```bash
uv run --extra gate3 python gates/phase-03-char-rnn/interact.py \
  --run gates/phase-03-char-rnn/results/你的时间戳目录 \
  --group D \
  --prefix "First Citizen:" \
  --new-chars 300 \
  --temperature 0.8 \
  --seed 1
```

`--temperature`、`--new-chars` 和 `--seed` 只影响本次生成，无需重新训练，也不会改写已保存的实验配置。

## 完成标准

满足以下条件，才算完成 Phase 3 Gate：

1. 全部核心函数均已独立实现；字符编码、目标右移和窗口边界正确。
2. RNN 和 LSTM 的状态更新及时间循环正确，各位置共享参数；两种模型均通过固定小批量 loss 下降检查并完成正式训练。
3. 完成四组长短序列对照，保存实际配置、参数量、训练指标、验证结果和选定模型参数，选定后完成测试评估。
4. 记录裁剪前参数总梯度，并仅用最后位置的损失完成状态梯度诊断，能够解释两者的区别。
5. 保存三类曲线及按配置生成的训练前后文本（默认每组各 3 段），能够从原始记录重画曲线。
6. 完成 [report.md](https://github.com/yellinzero/daily-ai-learning-lab/blob/main/gates/phase-03-char-rnn/report.md)，解释实验观察、模型比较的限制，并区分数据支持的结论与待验证的猜想。
7. 加载保存的模型，在终端输入不同开头并查看续写结果。

相同 H 下 LSTM 参数更多；相同字符预算下长窗口组更新次数更少，比较时需注明。自然文本平均 loss 与续写改善不足以单独证明长距离记忆。不以达到固定 loss、生成通顺文章或 LSTM 一定胜过 RNN 作为通过标准。

## 最终提交物

```text
完成核心函数的 challenge.py
可加载模型进行续写的 interact.py
四组实验的数据记录、实际配置快照、指标和选定模型参数
loss、参数梯度、状态梯度三类曲线
训练前后的生成文本
report.md
```

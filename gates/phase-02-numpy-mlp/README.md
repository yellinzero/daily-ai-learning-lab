# Phase 2 Gate · NumPy 两层 MLP 与完整训练闭环

## 开始前请先阅读

- [Gate 2 Challenge](https://github.com/yellinzero/daily-ai-learning-lab/blob/main/gates/phase-02-numpy-mlp/challenge.py) 是需要补全的**挑战代码**，其中的核心函数保留为空实现。
- [Gate 2 参考答案](https://github.com/yellinzero/daily-ai-learning-lab/blob/main/gates/phase-02-numpy-mlp/reference_solution.py) 用于完成练习后检查实现思路和运行结果。

请先从 Gate 2 Challenge 开始独立完成练习，**暂时不要打开参考答案**。完成核心计算、通过梯度检查并尝试训练后，再查看参考答案进行对照。

## 自查目标

在提供的数据与程序骨架上，完成一个能够解决非线性二分类问题的两层 MLP，串联 Phase 2 学习过的线性层、激活函数、损失、反向传播、参数初始化、优化器、数据划分、训练曲线和数值梯度检查。

## 开始前：什么是两层 MLP

MLP 是多层感知机（Multilayer Perceptron）的缩写。这里使用的两层 MLP 并不是一个此前完全没见过的新模型，而是把 Day 39 和 Day 40 的计算按顺序连接起来：

$$
z_1=XW_1+b_1
$$

$$
h=\operatorname{ReLU}(z_1)
$$

$$
\text{logits}=hW_2+b_2
$$

“两层”按带有可学习参数的线性层计数：第一层包含 $W_1,b_1$，第二层包含 $W_2,b_2$。ReLU 没有可学习参数，通常不单独算作一层。

第一层把原始输入组合成隐藏特征，所以也叫隐藏层；第二层把隐藏特征变成两个类别的 logits，所以也叫输出层。logits 随后交给 Softmax 和 Cross-Entropy 计算概率与损失。

![两层 MLP 的数据流与参数 shape](Phase-2-Gate-two-layer-mlp.png)

图中的 $B$ 是一个 batch 的样本数，$H$ 是隐藏层包含的特征数。本项目中，每个样本有 2 个输入特征，需要预测 2 个类别，因此 shape 为：

| 数值 | shape | 含义 |
|---|---|---|
| $X$ | $(B,2)$ | 一批二维输入 |
| $W_1$ | $(2,H)$ | 第一层权重 |
| $b_1$ | $(H,)$ | 第一层偏置 |
| $h$ | $(B,H)$ | ReLU 后的隐藏特征 |
| $W_2$ | $(H,2)$ | 第二层权重 |
| $b_2$ | $(2,)$ | 第二层偏置 |
| logits | $(B,2)$ | 每个样本对两个类别的原始分数 |

理解这条路径后，Gate 中没有额外的模型结构知识。其余内容分别来自 Phase 1 和 Phase 2 已经完成的课程。

## 使用的参考库与骨架

本 Gate 使用：

- **NumPy：** 保存数组并完成矩阵运算；
- **Matplotlib：** 绘制训练曲线，不参与模型训练。

不使用 PyTorch、TensorFlow 或自动微分工具，因为它们会替学习者完成本 Gate 要检查的 backward 和优化器更新。

Challenge 文件：

[Gate 2 Challenge](https://github.com/yellinzero/daily-ai-learning-lab/blob/main/gates/phase-02-numpy-mlp/challenge.py)

Challenge 已经提供：

- 一份无法用单条直线正确分类的二维数据；
- 训练集、验证集和测试集划分；
- 参数初始化及全部参数 shape；
- mini-batch 与 shuffle；
- 训练循环和指标记录；
- 数值梯度检查工具；
- 训练曲线绘制；
- 最终测试集评估入口。

需要自行实现的部分只有：

```text
forward()
softmax_cross_entropy()
backward()
sgd_step()
Adam.step()
```

Challenge 不提供这些函数的拆解步骤和公式提示。需要根据已完成的课程自行确定计算过程、中间结果和参数更新方式。

参考答案：

[Gate 2 参考答案](https://github.com/yellinzero/daily-ai-learning-lab/blob/main/gates/phase-02-numpy-mlp/reference_solution.py)

建议先自行完成 Challenge，再阅读参考实现。参考答案是可独立运行的完整程序，会输出四组参数的解析梯度、数值梯度和相对误差，并使用指定的优化器完成训练。

## 运行方式

在仓库根目录完成依赖安装：

```bash
uv sync
```

完成 Challenge 中的核心函数后，运行：

```bash
uv run python gates/phase-02-numpy-mlp/challenge.py
```

默认使用 SGD。切换到 Adam：

```bash
uv run python gates/phase-02-numpy-mlp/challenge.py --optimizer adam
```

独立完成练习后，可以运行参考答案进行对照：

```bash
uv run python gates/phase-02-numpy-mlp/reference_solution.py
```

参考答案默认使用 SGD。切换到 Adam：

```bash
uv run python gates/phase-02-numpy-mlp/reference_solution.py --optimizer adam
```

## 已知条件

数据由四组带噪声的二维点组成：

```text
左下与右上 → 类别 0
左上与右下 → 类别 1
```

两类点呈交错分布，单个线性层无法用一条直线把它们分开。两层 MLP 需要先把输入变成隐藏特征，再在隐藏空间中完成分类。

Challenge 默认设置：

```text
输入特征数：2
隐藏特征数：16
输出类别数：2
数据划分：70% 训练、15% 验证、15% 测试
```

可以在完成基础版本后调整隐藏特征数、学习率和 batch 大小，但第一次实现应保持默认配置，减少同时变化的条件。

## Tasks

### Task 1 · 完成 forward

独立补全 `forward()`，使它能够接入 Challenge 已提供的预测、梯度检查和训练流程。自行判断前向传播需要完成哪些计算，以及反向传播需要保存哪些中间结果。

实现正确时，后续的数值梯度检查和完整训练应能正常运行。

### Task 2 · 完成 Softmax Cross-Entropy

独立补全 `softmax_cross_entropy()`，返回当前 batch 的平均 loss 和各类别概率。

### Task 3 · 完成 backward

独立补全 `backward()`，返回全部可训练参数对应的梯度。自行根据模型计算图推导反向传播，不要求实现通用自动微分框架。

运行 Challenge 时，程序会自动比较四组参数中选定元素的解析梯度和数值梯度。相对误差足够小时，再继续训练；如果误差明显偏大，应返回检查前三个函数。

### Task 4 · 完成 SGD 和 Adam

独立补全：

- `sgd_step()`；
- `Adam.step()`。

先使用 SGD 运行完整训练，确认程序能够输出训练集、验证集和测试集准确率，并生成训练曲线。然后切换到 Adam 再运行一次。

### Task 5 · 阅读训练结果

查看程序输出和训练曲线，确认 loss 是否整体下降，以及训练准确率和验证准确率是否随训练提升并趋于稳定。比较 SGD 和 Adam 的结果，理解两种优化器在收敛过程上的差异。

## 完成标准

满足以下条件，才算通过 Phase 2 Gate：

1. 五个核心函数均已独立实现；
2. 数值梯度检查的相对误差足够小；
3. SGD 和 Adam 都能完成训练；
4. 训练过程中 loss 整体下降，准确率得到提升；
5. 能读懂程序输出和训练曲线表达的含义。

## 最终提交物

```text
完成核心函数的 Python 文件
运行后生成的训练曲线
```

不以达到某个固定准确率作为唯一通过标准。更重要的是核心计算正确，并且能够理解运行结果。

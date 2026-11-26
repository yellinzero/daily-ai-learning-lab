# TinyStories 小型模型训练与生成报告

这份报告依次回答三个问题：训练是否改善了预测、Transformer 是否比简单统计方法更好、实际续写还有哪些问题。图表来自已保存的实验记录，说明由固定程序生成，不调用大模型或外部 API。

## 先看本次结果

| 检查的问题 | 本次记录 | 怎样理解 |
|---|---|---|
| 训练是否改善预测 | 测试交叉熵：8.3502 → 2.3007 | 有改善 |
| 是否超过只看前一个 Token | 准确率：27.02% 与 48.21% | 交叉熵更低 |
| 使用哪一步的模型 | 第 6,000 次更新 | 由验证集损失选择，不按测试成绩选择 |
| 续写怎样停止 | 7 / 12 份选中 EOS | 只是停止原因，不能证明故事逻辑正确 |

先看下面的训练和测试图，再读实际续写。准确率统计的是单个 Token，不是整篇故事的正确率。

## 训练是否改善了预测

横轴是已完成的参数更新次数，纵轴是平均交叉熵，越低表示模型给正确答案的概率整体越高。绿色验证曲线从 8.350 变为 2.235；验证故事没有参与参数更新。虚线标出最后采用的模型。

![蓝线评估固定的训练故事，绿线评估全部验证故事。两组文本难度不同，应分别看各自变化，不能只凭两条线谁高谁低判断过拟合。](figures/01-training-loss.png)

## 与简单统计方法比较

只看词频的方法不考虑前文；只看前一个 Token 的方法，例如看到 red，就根据训练中 red 后面出现过哪些词来预测。它们称为基线，用来检查复杂模型是否带来了实际改善。两种方法只统计训练文本，加 1 平滑避免未出现组合的预测概率为零，且不跨故事连接计数。

四种方法预测同一批 56,766 个测试目标，包含 EOS 和 UNK、不包含 PAD。左图损失越低越好，右图准确率越高越好。

![所有柱使用同一套词表、同一组测试故事。训练后的测试成绩不能用于反过来挑选保存哪一步的模型。](figures/02-test-comparison.png)

| 方法 | 平均交叉熵 ↓ | 词级困惑度 ↓ | 下一 Token 准确率 ↑ |
|---|---|---|---|
| 训练前模型 | 8.3502 | 4231.03 | 0.03% |
| 只看词频 | 5.5576 | 259.21 | 8.14% |
| 只看前一个 Token | 4.0396 | 56.80 | 27.02% |
| 训练后模型 | 2.3007 | 9.98 | 48.21% |

困惑度是平均交叉熵的指数，同一词表与测试目标下越低越好。准确率是最高分候选与正确答案一致的比例。词级困惑度不能直接与字符级模型或不同分词器的数值比较。

## 同一个开头怎样得到后续文字

下面的概率图固定模型和这段提示词，只改变选词设置：

once upon a time, there was a little girl named lily.

![T 是温度。较低的温度让概率更集中；Top-k 只保留最高分的 k 个候选。这里只显示八项，未把八项重新归一化，因此柱高之和未必为 100%。](figures/03-next-token-probabilities.png)

再看贪心解码的前几步：每轮选择最高分 Token，追加到输入末尾，下一轮便能使用这个词继续预测。它没有重新训练模型。

![柱高是所选词在该轮候选分布中的概率。贪心解码始终选最高分，不是以这个概率随机决定是否选它。不同轮次的前文不同，柱高也不是训练进度。](figures/05-generation-steps.png)

| 步骤 | 本轮输入 Token 数 | 选出的 Token | 该词的候选概率 |
|---|---|---|---|
| 1 | 14 | she | 73.82% |
| 2 | 15 | loved | 46.87% |
| 3 | 16 | to | 77.58% |
| 4 | 17 | play | 45.27% |
| 5 | 18 | outside | 39.63% |

## 续写的停止与重复

EOS 表示模型主动选择结束；数量上限表示程序停止继续选词；输入长度上限表示下一轮无法再容纳当前前文。三种原因需要分开看。重复比例只辅助发现机械重复，不是故事质量总分。

![左图统计每种方法因何停止；右图统计从每个位置开始取连续四个 Token 时的重复比例。低重复不保证通顺，选中 EOS 也不保证内容完整。](figures/04-generation-checks.png)

| 方法 | 样例数 | 选中 EOS | 数量上限 | 输入长度上限 | 平均重复比例 |
|---|---|---|---|---|---|
| 贪心解码 | 3 | 2 | 1 | 0 | 16.82% |
| 随机采样 T=0.7 | 3 | 1 | 2 | 0 | 6.00% |
| 随机采样 T=1 | 3 | 2 | 1 | 0 | 0.79% |
| 随机采样 T=0.8，Top-k=20 | 3 | 2 | 1 | 0 | 3.07% |

## 逐份阅读实际续写

同一个开头的不同方法放在一起，提示词与新增文字分开显示。以下保留记录中的全部输出，没有润色英文或删去失败样例。阅读时检查：句子是否通顺、同一个角色是否前后一致、事件衔接是否合理、结尾是否完整。

黄色区域是针对这份参考输出预先编写的阅读说明，不是程序自动评出的语义分数。程序核对输出全文哈希与引用文字；换一份训练结果不会自动套用这些意见。

### 故事开头 1

### 贪心解码

新增 86 个 Token；选中 EOS。新增数量包含可能选出的 EOS，显示文字不包含 EOS。

提示词：

```text
once upon a time, there was a little girl named lily.
```

模型续写（原始输出）：

```text
she loved to play outside in the sun. one day, she saw a big, scary dog. the dog was scared and didn't want to play. lily wanted to play with the dog, but she knew it was important to be careful. so, she went to the dog and started to play. lily was happy and said thank you to the dog. from that day on, lily and the dog played together every day.
```

这份参考输出的阅读说明：

- 原文“she loved to play outside in the sun.”：这句能接着 Lily 的介绍继续描述她，说明模型已经能写出常见的完整英语句子。

- 原文“the dog was scared and didn't want to play.”：后文写到 Lily 和狗开始玩，但没有交代狗为什么改变了不想玩的态度；句子能连接起来，不代表事件原因已经解释清楚。

### 随机采样 T=0.7

新增 82 个 Token；选中 EOS。新增数量包含可能选出的 EOS，显示文字不包含 EOS。

提示词：

```text
once upon a time, there was a little girl named lily.
```

模型续写（原始输出）：

```text
she had a pretty dress her dress and a pretty dress. one day, her mom said, " let's wear a pretty dress with a pretty dress. " lily smiled and said, " yes! " so, lily's mom said, " that's a special dress will you like to wear. " lily picked up her dress and put it in her dress. she wore her costume every day and became very happy.
```

### 随机采样 T=1

新增 85 个 Token；选中 EOS。新增数量包含可能选出的 EOS，显示文字不包含 EOS。

提示词：

```text
once upon a time, there was a little girl named lily.
```

模型续写（原始输出）：

```text
she had a pretty dress her mom who thought it looked very ancient. one day, lily went outside to play with her toys. she felt really excited to try it back. suddenly, her mom came outside and they cleaned up their toys. lily was very happy and felt proud of herself. she continued to play and ran around. lily learned that sometimes you can go more slow and break but sometimes we wouldn't grow different.
```

### 随机采样 T=0.8，Top-k=20

新增 70 个 Token；选中 EOS。新增数量包含可能选出的 EOS，显示文字不包含 EOS。

提示词：

```text
once upon a time, there was a little girl named lily.
```

模型续写（原始输出）：

```text
she had a pretty dress her dress and a funny dress. one day, her mom said, " let's wear a letter on the letter that was her favorite doll. lily was happy and said, " thank you, mommy! " and her mom went to the park. lily was happy to have a fun day at the park with her friend.
```

### 故事开头 2

### 贪心解码

新增 89 个 Token；选中 EOS。新增数量包含可能选出的 EOS，显示文字不包含 EOS。

提示词：

```text
one day, tom found a small dog.
```

模型续写（原始输出）：

```text
the dog was very happy. tom wanted to play with the dog, but he didn't know how to play. tom saw a big dog. the dog was scared. tom wanted to play with the dog. tom said, " i can i play with you? " tom said, " yes, i can play with you. " tom and the dog played together. they played together and had fun. tom and tom played together every day.
```

这份参考输出的阅读说明：

- 原文“i can i play with you?”：这里重复了 i，疑问句的结构也不自然。选择完整单词，并不能保证句子语法正确。

- 原文“tom and tom played together every day.”：前文讲的是 Tom 和狗，结尾却变成两个 Tom。角色之间的关系没有保持一致。

### 随机采样 T=0.7

新增 100 个 Token；达到新增数量上限。新增数量包含可能选出的 EOS，显示文字不包含 EOS。

提示词：

```text
one day, tom found a small dog.
```

模型续写（原始输出）：

```text
the dog was very smart. tom saw the dog and wanted to play. he wanted to play with the dog. tom was a dog, but the dog was too small. tom and the dog was sad. they played together. tom found a ball. the dog wanted to play with the ball. tom wanted to play with the dog. the dog wanted to go. tom and the dog played in the park. they played together. the dog was not happy anymore. tom and tom did not want
```

### 随机采样 T=1

新增 100 个 Token；达到新增数量上限。新增数量包含可能选出的 EOS，显示文字不包含 EOS。

提示词：

```text
one day, tom found a small dog.
```

模型续写（原始输出）：

```text
the dog was very smart. tom saw the dog and felt sad. the dog said hello to the dog, " can i play with that animal? " tom smiled back. tom and the dog jumped in a tree. as they were playing, the dog gazed at jack. " i like that dog might be friends? " he asked. the dog helped tom go out. jack put his warm coat and went home. tom was happy he could not wait to visit anymore ' seek for more of the
```

### 随机采样 T=0.8，Top-k=20

新增 100 个 Token；达到新增数量上限。新增数量包含可能选出的 EOS，显示文字不包含 EOS。

提示词：

```text
one day, tom found a small dog.
```

模型续写（原始输出）：

```text
the dog was very smart. tom saw the dog and felt sad. tom said, " i have a friend, can i lend a toy. " tom was very smart. tom and tom played with the toy. tom was having a game with the toy. tom felt proud of himself. tom saw the toy and the toy he wanted to play with. tom was very slow. tom and the toy were very happy. they played together in the park. they were the best of friends. tom and
```

### 故事开头 3

### 贪心解码

新增 100 个 Token；达到新增数量上限。新增数量包含可能选出的 EOS，显示文字不包含 EOS。

提示词：

```text
a little rabbit was hungry.
```

模型续写（原始输出）：

```text
he saw a big tree. he wanted to eat it. he looked at the tree and saw a big tree. the tree was very hungry. he looked at the tree and saw a tree. the tree was hungry. he saw a tree. the tree was hungry. he saw a tree. the tree was hungry. the tree was hungry. he went to the tree. the tree was happy. he ate the tree. the tree was not hungry anymore. the tree was not hungry anymore. the
```

这份参考输出的阅读说明：

- 原文“the tree was very hungry.”：开头是兔子饿了，续写却把饥饿的主体改成树，又没有交代这个变化。需要结合上下文检查主体是否一致。

- 原文“the tree was hungry. he saw a tree. the tree was hungry.”：这段反复使用相同句式，情节没有相应推进。它因新增数量上限停止，而不是选出 EOS；这次前文长度没有超过模型上限，因此不能归因于截掉了早期内容。

### 随机采样 T=0.7

新增 100 个 Token；达到新增数量上限。新增数量包含可能选出的 EOS，显示文字不包含 EOS。

提示词：

```text
a little rabbit was hungry.
```

模型续写（原始输出）：

```text
he saw a basket in the basket. he opened the fridge and saw a squirrel. the bunny was very happy and ran down to play with the bunny. the bunny was happy and swam around the bunny all he saw the bunny and started to hop. the bunny was scared and started to cry. he saw a little bunny and he noticed that the bunny was too close to the bunny. but the bunny was too little carrot and he fell asleep. when the bunny was sad, he never felt alone again
```

### 随机采样 T=1

新增 87 个 Token；选中 EOS。新增数量包含可能选出的 EOS，显示文字不包含 EOS。

提示词：

```text
a little rabbit was hungry.
```

模型续写（原始输出）：

```text
he saw a basket in her basket. he opened the fridge and saw a beautiful red melon. he was so happy and ate the melons that he never put one. he was so hungry. he opened the cupboard and then caught a big bite. then he took a bite and started to find it. the rabbit made a big face tickle in the tree. the bunny's garden never tasted good but the second bear was still thoughtful again.
```

### 随机采样 T=0.8，Top-k=20

新增 81 个 Token；选中 EOS。新增数量包含可能选出的 EOS，显示文字不包含 EOS。

提示词：

```text
a little rabbit was hungry.
```

模型续写（原始输出）：

```text
he saw a basket in her basket. he opened the fridge and saw a squirrel. the bunny was very happy and ran down to play with the bunny. the bunny was happy and thanked the bunny for his bunny. the bunny shared a big carrot with the bunny and felt happy. the bunny felt grateful for his kind friend. he gave the bunny some of the bunny and they were happily ever after.
```

## 实验条件与复现

| 集合 | 故事数 | 正文 Token 数 | 有效目标数 | UNK 比例 |
|---|---|---|---|---|
| 训练集 | 50,000 | 5,605,862 | 5,655,862 | 0.621% |
| 验证集 | 500 | 55,733 | 56,233 | 0.642% |
| 测试集 | 500 | 56,266 | 56,766 | 0.533% |

本次只选正文 20–127 个 Token 的短故事，不截断所选正文。词表只从训练集建立。模型有 1,135,744 个参数，3 个 Block，每块 4 个头，向量 128 维，前馈中间维度 512，输入上限 128 个 Token。

模型连接采用 Pre-Norm、可学习的位置向量、最终 LayerNorm 和输入输出权重绑定，注意力调用 PyTorch MultiheadAttention。参考 GPT-2 的连接方式，但词语及标点切分、小模型规模和训练配置是本实验的选择，不宣称复现 GPT-2 或 TinyStories 论文的模型质量。

[GPT-2 官方模型实现](https://github.com/openai/gpt-2/blob/master/src/model.py) · [TinyStories 数据](https://huggingface.co/datasets/roneneldan/TinyStories) · [TinyStories 论文](https://arxiv.org/abs/2305.07759)

每批 16 篇故事，共更新 6,000 次，学习率 0.001，训练种子 83。数据固定版本为 f54c09fd23315a6f9c86f9dc80f725de7d8f9c64。训练与周期评估用时 324.4 秒，不含下载、最终测试和生成；换电脑耗时和浮点结果可能不同。

环境：torch=2.15.0；python=3.12.9；platform=macOS-26.6.2-arm64-arm-64bit；device=cpu。

原始记录为 metrics.json、samples.json、generation_analysis.json。报告只读取它们，使用 Matplotlib 绘图并按固定规则写说明，不调用大模型、不需要模型权重或训练语料。安装项目依赖后，可在无网络的环境中重新生成。

重新生成命令：uv run python days/day-083-transformer-training/reporting.py --results <结果目录>。也可以直接用浏览器打开 REPORT.html；图片已嵌入文件，不依赖外部服务。这里只测试少量固定提示词，不能据此推断模型在任意任务上的质量。

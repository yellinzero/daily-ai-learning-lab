"""小型 GPT 风格词级模型：Pre-Norm、因果注意力、PAD 掩码与绑定输出权重。

结构依据 GPT-2 官方连接方式；注意力调用 PyTorch MultiheadAttention。
词语与标点切分是本教学实验的简化，不等同于 GPT-2 的字节级 BPE。

先读 StoryTransformer.forward 看一次预测，再读 Block.forward 看块内计算；
generate 使用这些预测分数逐步选词。训练损失与参数更新在 train.py 中。
"""

from dataclasses import dataclass

import torch
from torch import nn

from story_data import PAD, BOS, EOS, UNK, tokenize, detokenize


@dataclass
class ModelConfig:
    """保存重新建立模型所需的结构配置，不包含模型参数或输入数据。

    context：最多输入多少个 Token；d_model：每个 Token 的向量维度；
    n_heads：每块的注意力头数，d_model 必须能被头数整除；
    n_layers：先后经过的 Block 数；d_ff：前馈网络升维后的维度。
    默认每个注意力头宽 128/4=32，前馈网络在 128 与 512 维之间转换。
    """

    vocab_size: int
    context: int = 128
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 3
    d_ff: int = 512


class Block(nn.Module):
    """在每次注意力和前馈之前归一化，输出分别与该次输入相加。"""

    def __init__(self, config):
        """建立当前块的注意力、前馈和两次归一化，参数在各输入位置共用。"""
        super().__init__()
        self.norm1 = nn.LayerNorm(config.d_model)
        # batch_first=True 表示输入顺序为 (故事数, 位置数, 向量维度)。
        # 库内部完成 Q/K/V 投影、分头、缩放点积、Softmax、汇总与输出投影。
        # MultiheadAttention 默认 dropout=0；本实验的前馈网络也没有 Dropout。
        self.attention = nn.MultiheadAttention(config.d_model, config.n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.ffn = nn.Sequential(nn.Linear(config.d_model, config.d_ff), nn.GELU(),
                                 nn.Linear(config.d_ff, config.d_model))

    def forward(self, vectors, causal_mask, padding_mask):
        """更新一批已有位置的向量，不在这里生成新 Token。

        vectors 为 (B,T,D)：B 篇故事，每篇 T 个位置，每个位置 D 个数。
        causal_mask 为 (T,T)，padding_mask 为 (B,T)，True 都表示禁止读取。
        返回形状仍为 (B,T,D)，两次残差相加都保持向量维度不变。
        """
        # LayerNorm 在每个位置内部计算；归一化结果用于注意力，原 vectors 留作相加。
        normalized = self.norm1(vectors)
        # 三个输入相同表示自注意力，但库内部的 Q、K、V 投影权重各自可学习。
        # 因果掩码禁止读取未来；填充掩码禁止把 PAD 当作 Key/Value 使用。
        # need_weights=False 不返回额外的注意力权重；“_”接收这个不用的返回值。
        attention, _ = self.attention(normalized, normalized, normalized,
                                      attn_mask=causal_mask, key_padding_mask=padding_mask,
                                      need_weights=False)
        # 第一次：块输入 + 注意力输出；第二次：这个相加结果 + 前馈输出。
        # 前馈接收归一化后的 after_attention，残差相加使用未归一化的 after_attention。
        after_attention = vectors + attention
        return after_attention + self.ffn(self.norm2(after_attention))


class StoryTransformer(nn.Module):
    """输入故事 Token ID，输出每个位置对全词表的预测分数。"""

    def __init__(self, config):
        """建立模型并绑定输入/输出参数；PAD 通过掩码处理，不假定其参数恒为零。"""
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        # 与 Token 查表分开的一张位置参数表，位置编号为 0 到 context-1。
        self.positions = nn.Embedding(config.context, config.d_model)
        # 列表中每次 Block(config) 都新建参数；多个 Block 按顺序计算，不共享参数。
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layers)])
        self.final_norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        # apply 会遍历子模块，按 initialize 的规则设置初始参数。
        self.apply(self.initialize)
        # 绑定的是同一个 Parameter 对象，不是复制后各自更新的两份相同数值。
        # 表的形状为 (词表大小,D)；输入端按 ID 取行，输出端与各行点积得到分数。
        self.head.weight = self.embedding.weight

    @staticmethod
    def initialize(module):
        """从标准差 0.02 的小随机参数开始；偏置为零，LayerNorm 使用默认值。"""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        if isinstance(module, nn.MultiheadAttention):
            # 库把三个投影放在 in_proj_weight 中，默认形状为 (3D,D)，需单独初始化。
            nn.init.normal_(module.in_proj_weight, std=0.02)
            nn.init.zeros_(module.in_proj_bias)

    def forward(self, ids):
        """输入 (故事数, 位置数)，输出 (故事数, 位置数, 词表大小)；不在这里计算损失。"""
        length = ids.shape[1]
        if not 0 < length <= self.config.context:
            raise ValueError(f"输入长度必须为 1 到 {self.config.context}")
        if ids[:, 0].eq(PAD).any():
            # 本实验 BOS 开头、只在右侧填充。这样每行查询至少可读取开头的有效位置，
            # 不会出现所有输入都被掩码屏蔽、Softmax 没有可读位置的情况。
            raise ValueError("本实验使用右侧填充；每条输入必须以有效 Token 开始")
        positions = torch.arange(length, device=ids.device)
        # ids：(B,T) → Token 向量：(B,T,D)。位置向量：(T,D)，会为每篇故事分别相加。
        vectors = self.embedding(ids) + self.positions(positions)
        # triu(1) 只保留主对角线右上方，即“列位置比行位置更靠后”的格子。
        # 注意本接口的布尔约定是 True=屏蔽；对角线为 False，可以读取当前位置。
        causal = torch.ones(length, length, dtype=torch.bool, device=ids.device).triu(1)
        # 每篇故事的 PAD 位置可能不同，因此这个掩码为 (B,T)，按列排除填充的 K/V。
        # PAD 查询行仍可算出非零向量；是否忽略它的预测，由 train.py 的损失另行决定。
        padding = ids.eq(PAD)
        for block in self.blocks:
            vectors = block(vectors, causal, padding)
        # 最终 LayerNorm 处理最后一次残差相加后的向量；head 把 D 维映射为词表分数。
        # 这里不做词表 Softmax：训练直接把分数交给交叉熵，生成才将它转成选词概率。
        return self.head(self.final_norm(vectors))


@torch.no_grad()
def generate(model, prompt, vocabulary, count=100, temperature=0.7, top_k=None, seed=84):
    """固定参数生成，返回文本、实际选中 ID、结束原因及前五轮追踪。

    输入为 BOS 加提示词；EOS 正常结束，count 限制新增次数，context 限制输入长度。
    不裁掉旧内容，不缓存 K/V，达到上下文上限时明确停止。
    no_grad 表示不记录用于反向传播的计算图，不会关闭模型的正常前向计算。
    返回字典中的 trace 用于教学观察，不参与下一轮预测或修改参数。
    """
    if count < 1 or temperature < 0:
        raise ValueError("新增数量必须为正，温度须非负")
    if top_k is not None and not 1 <= top_k <= len(vocabulary):
        raise ValueError("top_k 必须介于 1 和词表大小之间")
    mapping = {word: i for i, word in enumerate(vocabulary)}
    prompt_words = tokenize(prompt)
    unknown = [word for word in prompt_words if word not in mapping]
    if unknown:
        # 训练中的词表外词映射到 UNK；这个生成入口选择显式报错，避免悄悄丢失提示词信息。
        raise ValueError(f"提示词含未登录词：{unknown}")
    # parameters() 迭代模型参数；取第一份参数的设备，让新输入也放在同一设备。
    device = next(model.parameters()).device
    # 两层方括号保留“故事数”这一维：一次只生成一条，所以形状为 (1,提示词长度+1)。
    ids = torch.tensor([[BOS] + [mapping[word] for word in prompt_words]], device=device)
    if ids.shape[1] > model.config.context:
        raise ValueError("提示词超过输入长度上限")
    # 用 CPU 发生器抽样，便于在 CPU/MPS 上采用相同的抽样接口。
    random = torch.Generator().manual_seed(seed)
    new_ids, trace, reason = [], [], "max_new_tokens"
    was_training = model.training
    # eval 切换 Dropout 等模块的运行模式；不等同于 no_grad，也不冻结或修改权重。
    # 本模型没有 Dropout，仍明确切换为生成模式，并在 finally 中恢复调用前的模式。
    model.eval()
    try:
        for step in range(count):
            if ids.shape[1] > model.config.context:
                reason = "context_limit"
                break
            # 整个前缀重新计算，输出为 (1,T,词表大小)；只取最后位置的下一 Token 分数。
            # [0,-1] 是“第一篇故事、最后一个位置”，不是选择词表中的最后一项。
            original = model(ids)[0, -1].float().cpu()
            scores = original.clone()
            # PAD/BOS 不是正文候选；UNK 不能还原为实际词，也不用于这次续写。
            scores[[PAD, BOS, UNK]] = float("-inf")
            if temperature == 0:
                # 本程序约定 0 表示贪心解码，直接选最高分，不执行除以零。
                # probabilities 只用于记录原分布中的概率；这里没有按它随机抽取。
                chosen = scores.argmax().item()
                probabilities = scores.softmax(0)
            else:
                # 对同一组分数，温度较低使概率更集中，较高使概率更分散。
                scores = scores / temperature
                if top_k is not None:
                    # 只留下最高的 k 个候选，再做 Softmax；-inf 对应的概率为 0。
                    values, indices = scores.topk(top_k)
                    scores = torch.full_like(scores, float("-inf")).scatter(0, indices, values)
                probabilities = scores.softmax(0)
                # multinomial 按概率随机抽取一个 ID；独立发生器控制抽样的随机序列。
                chosen = torch.multinomial(probabilities, 1, generator=random).item()
            if step < 5:
                trace.append({"step": step + 1, "input_length": ids.shape[1],
                              "selected_id": chosen, "selected_token": vocabulary[chosen],
                              "sampling_probability": probabilities[chosen].item()})
            new_ids.append(chosen)
            if chosen == EOS:
                # EOS 也算一次新增 Token，但不显示在续写文字中，更不会继续追加后再预测。
                reason = "eos"
                break
            # 把选出的 ID 追加到当前故事末尾，下一轮使用“提示词 + 已选出的所有词”。
            # 生成时这里追加的是模型选择；训练时各位置的前文来自正确的原始记录。
            ids = torch.cat((ids, torch.tensor([[chosen]], device=device)), dim=1)
    finally:
        model.train(was_training)
    # 三种停止原因分别是 EOS、已选满 count 次、下一轮输入超过 context；不代表同样的质量。
    return {"prompt": prompt, "continuation": detokenize([vocabulary[i] for i in new_ids if i != EOS]),
            "generated_ids": new_ids, "generated_tokens": len(new_ids), "stop_reason": reason,
            "trace": trace, "temperature": temperature, "top_k": top_k, "seed": seed}

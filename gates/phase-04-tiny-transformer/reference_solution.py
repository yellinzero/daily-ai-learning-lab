"""Phase 4 Gate 参考解法。模型外围沿用 Day 83，核心注意力和缓存手写。"""

import math

import torch
from torch.nn import functional as F

from framework import AttentionBase, TransformerBase


class ManualAttention(AttentionBase):
    """用同一套权重实现整段注意力与带缓存的单步注意力。"""

    def project(self, x):
        """把 (B,T,D) 投影为 Q、K、V，再各自拆成 (B,H,T,每头维度)。"""
        batch, length, dim = x.shape
        # 一次线性运算依次给出 Q、K、V，各占末维的 D 个数。
        packed = F.linear(x, self.in_proj_weight, self.in_proj_bias)
        return tuple(
            part.reshape(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
            for part in packed.split(dim, dim=-1)
        )

    def attend(self, q, k, v, causal_mask, padding_mask=None):
        """计算每个查询对可读位置的权重，加权汇总 V 后合并各头。"""
        # 交换 K 的位置维与特征维后，点积得到 (B,H,查询数,Key 数)。
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # 因果掩码在所有故事和头中共用，PAD 按各故事的 Key 位置屏蔽。
        scores = scores.masked_fill(causal_mask, float("-inf"))
        if padding_mask is not None:
            scores = scores.masked_fill(padding_mask[:, None, None, :], float("-inf"))
        weights = scores.softmax(dim=-1)
        values = weights @ v
        batch, _, queries, _ = values.shape
        joined = values.transpose(1, 2).reshape(batch, queries, -1)
        return self.out_proj(joined)


class TinyTransformer(TransformerBase):
    """在已经验证的 Day 83 Block 顺序上加入 Prefill 和逐步 Decode。"""

    attention_class = ManualAttention

    def forward_cached(self, ids, cache=None):
        """返回新增位置的词表分数和逐层 K/V，历史缓存不会被就地改写。"""
        previous = self.cached_input_length(ids, cache)
        end = previous + ids.shape[1]
        # 每个新 Token 按它在整个前缀的位置查表。Decode 时 previous 就是新位置。
        positions = torch.arange(previous, end, device=ids.device)
        vectors = self.embedding(ids) + self.positions(positions)
        # 只比较本轮查询和完整 Key 序列的位置。Prefill 是方阵，Decode 只有一行。
        blocked = torch.arange(end, device=ids.device)[None, :] > positions[:, None]

        updated = []
        for index, block in enumerate(self.blocks):
            q, new_k, new_v = block.attention.project(block.norm1(vectors))
            if cache is not None:
                previous_k, previous_v = cache[index]
                # 每层读自己的历史 K/V。第 2 维是时间位置，追加时不更改旧 Tensor。
                new_k = torch.cat((previous_k, new_k), dim=2)
                new_v = torch.cat((previous_v, new_v), dim=2)
            updated.append((new_k, new_v))
            vectors = vectors + block.attention.attend(q, new_k, new_v, blocked)
            vectors = vectors + block.ffn(block.norm2(vectors))

        return self.head(self.final_norm(vectors)), tuple(updated)


def main():
    """用参考实现运行同一套检查、对照实验、计时和续写入口。"""
    from experiment import run_cli
    from reference_checks import run_checks

    run_cli(TinyTransformer, run_checks, reference=True)


if __name__ == "__main__":
    main()

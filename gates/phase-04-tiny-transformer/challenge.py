"""Phase 4 Gate 挑战代码。补全 TODO 后，用本文件运行检查和实验。"""

from framework import AttentionBase, TransformerBase


class ManualAttention(AttentionBase):
    """补全自注意力的前向计算，参数布局沿用 Day 83。"""

    def project(self, x):
        """Task 1。输入 (B,T,D)，返回分头后的 Q、K、V，均为 (B,H,T,D/H)。

        B 是故事数，T 是位置数，D 是输入向量维度，H 是注意力头数。
        需要使用已有的 in_proj_weight 和 in_proj_bias，保留每条故事各自的位置顺序。
        可以使用 F.linear、reshape、transpose 等基础操作。
        """
        raise NotImplementedError("Task 1: ManualAttention.project")

    def attend(self, q, k, v, causal_mask, padding_mask=None):
        """Task 1。计算注意力，拼接各头并经过 out_proj，返回 (B,Q,D)。

        q 为 (B,H,Q,D/H)，k、v 为 (B,H,K,D/H)。Q、K 分别是查询数和可供查询的位置数。
        causal_mask 为 (Q,K)，padding_mask 可为 (B,K)。布尔值 True 表示屏蔽。
        Softmax 沿 K 的一维进行。普通自注意力 Q=K，缓存模式也要支持 Q=1、K>1。
        """
        raise NotImplementedError("Task 1: ManualAttention.attend")


class TinyTransformer(TransformerBase):
    """复用完整 Block 和词表预测层，补全逐层的缓存计算。"""

    attention_class = ManualAttention

    def forward_cached(self, ids, cache=None):
        """Task 3。返回 (本次输入各位置的词表分数, 更新后的逐层缓存)。

        ids 是单条故事的 (1,T) 整数 Tensor。Prefill 时 cache=None；Decode 时 T=1。
        缓存是 tuple，按 Block 顺序排列，每项为 (K,V)，各自为 (1,H,历史长度,D/H)。
        可用 self.cached_input_length(ids, cache) 检查输入并得到历史长度。
        使用正确的位置编号，遵循原 Block 的归一化、两次残差相加与前馈顺序。
        旧缓存可被保留用于对照。返回新缓存，避免原地改写旧数据。
        """
        raise NotImplementedError("Task 3: TinyTransformer.forward_cached")


def main():
    """将学习者实现接到同一套检查、训练和生成入口。"""
    from checks import run_checks
    from experiment import run_cli

    run_cli(TinyTransformer, run_checks)


if __name__ == "__main__":
    main()

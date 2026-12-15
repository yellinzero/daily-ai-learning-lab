"""Phase 4 Gate 参考解法。模型外围沿用 Day 83，核心注意力和缓存手写。"""

# 阅读顺序
# ① project 把每个位置的输入向量变成各头的 Q、K、V。
# ② attend 在每个头里为每个查询挑选要读的位置，再合并各头读到的内容。
# ③ forward_cached 用同一套计算处理提示词，随后每次只处理一个新 Token。
# 下面的数字取自 reference_checks.py 的小模型，训练配置可以换，计算规则不变。

import math

import torch
# F 是 PyTorch 函数库的简称。后面的 F.linear 直接使用传入的权重和偏置。
from torch.nn import functional as F

from framework import AttentionBase, TransformerBase


# 括号里的 AttentionBase 是父类，定义在 framework.py。这里没有另写 __init__，
# 因此创建对象时会用父类准备的头数、每头维度、投影参数和输出层。
# 普通整段计算会调用父类的 forward。它先执行下面的 project，再把结果传给 attend。
class ManualAttention(AttentionBase):
    """用同一套权重实现整段注意力与带缓存的单步注意力。"""

    def project(self, x):
        """把 (B,T,D) 投影为 Q、K、V，再各自拆成 (B,H,T,每头维度)。"""
        # 1. 读出 x 的三个轴的长度。x 是当前 Block 归一化后的向量，已经过 Token 查表。
        #    在 attention_equivalence 里，测试直接用随机向量模拟输入。
        #    x.shape = (2, 5, 12)，即 B=2 篇故事，T=5 个位置，D=12 个特征。
        #    x[0, 2] 就是第 1 篇故事第 3 个位置的 12 个数。下标从 0 开始。
        #    self.n_heads 是配置指定的头数 H=3。父类算出 self.head_dim = D // H = 4。
        #    换成默认训练配置，D=64、H=4，下面每个位置就会得到 192 个数，每头 16 维。
        batch, length, dim = x.shape

        # 2. 同一个位置需要三种向量。Q 用来发起查询，K 用来和 Q 算匹配程度，
        #    V 是这个位置能提供的内容。三个投影都读取完整的 12 维输入，各有自己的参数。
        #    self 指当前注意力模块。in_proj_weight 把三组权重上下叠成 (36, 12)，
        #    in_proj_bias 把三组偏置接成 (36,)。两者都由父类创建，训练时可以更新。
        #    F.linear 对每个位置做 x @ 权重的转置 + 偏置，只改变最后一轴。
        #    例如 packed[0, 2, 0] = x[0, 2] 与权重第 0 行的点积 + 偏置第 0 项。
        #    给每一行权重都算一次，就得到该位置的 36 个数。所有位置共用这套权重。
        #    packed 的形状为 (2, 5, 36)。到这一步，各位置还没有互相读取信息。
        packed = F.linear(x, self.in_proj_weight, self.in_proj_bias)

        # 3. 先读下面的 for，再读它上面那行。把这个生成器表达式展开，等价于
        #        result = []
        #        for part in packed.split(dim, dim=-1):
        #            by_head = part.reshape(batch, length, self.n_heads, self.head_dim)
        #            result.append(by_head.transpose(1, 2))
        #        return tuple(result)

        #    ① split 的第一个 dim 是上面取出的数值 12，指每块的宽度。
        #       dim=-1 是关键字参数，指定沿最后一轴切。36 个数每 12 个一块，
        #       for 依次取出 Q、K、V 三个 part，每个形状都是 (2, 5, 12)。
        #       以第一个 part 为例，它就是 packed[:, :, 0:12]。K 取 12:24，V 取 24:36。
        #    ② reshape 把每个位置的 12 个数按原顺序分成 3 头，每头 4 个数。
        #       (2, 5, 12) → (2, 5, 3, 4)。这里是在分投影结果，三个头都已用过完整输入。
        #       例如把某个位置的 Q 的 12 个分量依次记为 q0 到 q11，三头依次拿到
        #       [q0,q1,q2,q3]、[q4,q5,q6,q7]、[q8,q9,q10,q11]。K 和 V 各自同样分头。
        #    ③ transpose(1, 2) 交换轴 1 和轴 2，把“位置、头”改成“头、位置”。
        #       (2, 5, 3, 4) → (2, 3, 5, 4)。这样 q[0, 1] 就是第 1 篇故事中
        #       第 2 个头的全部 5 行，每行 4 个数，后面可以直接按头做矩阵乘法。
        #       例如 q[0, 1, 2, :] 正好是 packed[0, 2, 4:8]，数值没有改变。
        #    ④ tuple 收集三个张量，调用方用 q, k, v = self.project(x) 依次接收。
        #       这里循环三次是因为有 Q、K、V 三组投影。即使改成 4 个头，也只循环三次。
        return tuple(
            part.reshape(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
            for part in packed.split(dim, dim=-1)
        )

    def attend(self, q, k, v, causal_mask, padding_mask=None):
        """计算每个查询对可读位置的权重，加权汇总 V 后合并各头。"""
        # 1. 每个头单独计算。用 L 表示本轮要算输出的位置数，用 S 表示可供查询的
        #    K/V 总长度（含稍后要屏蔽的列），d 表示每头维度。整段时 L=S=5。
        #    q 为 (B,H,L,d)，k 和 v 为 (B,H,S,d)。轴 -2、-1 是倒数第二轴和最后一轴。
        #    k.transpose(-2, -1) 把每头的 (S,d) 转成 (d,S)，每列装一个位置的 K。
        #    @ 对每篇故事的每个头分别做 (L,d) @ (d,S)，得到 (L,S) 的点积表。
        #    scores[b,h,i,j] 衡量该故事该头的查询 i 与位置 j 有多匹配。
        #    点积要加 d 项，除以 √d 缓和维度增大带来的分数波动。此处 d=4，除以 2。
        #    整段示例得到 (2,3,5,5)。若已有 3 个旧位置，只输入 1 个新位置，
        #    那么 L=1、S=4，单篇故事得到 (1,3,1,4)，新查询可以读取旧位置。
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 2. 屏蔽未来。causal_mask 是 (L,S) 的布尔表，所有故事和头共用。
        #    例如整段的查询行 1 只能看列 0、1，掩码为 [假, 假, 真, 真, 真]。
        #    masked_fill 保留假对应的分数，把真对应的分数换成负无穷，稍后权重变成 0。
        scores = scores.masked_fill(causal_mask, float("-inf"))
        # 缓存路径只接收没有 PAD 的单条输入，所以可以省略第二种掩码。
        if padding_mask is not None:
            # 3. 屏蔽补齐位置。两个冒号保留故事和 Key 轴，两个 None 各插入一个长度为 1 的轴。
            #    (B,S) → (B,1,1,S)。PyTorch 按需把同一篇故事的掩码用于它的每个头和每一行查询。
            #    第二篇末尾两个位置是 PAD，就屏蔽该篇最后两列。PAD 查询行自身仍会有输出，
            #    训练在计算损失时另用 ignore_index=PAD 忽略对应的目标。
            scores = scores.masked_fill(padding_mask[:, None, None, :], float("-inf"))

        # 4. 沿最后一轴对每行做 Softmax。每个查询在各个 Key 上分配的权重合计为 1。
        #    输入以有效位置开头，保证每行至少能读一个位置。这里的权重描述读哪个位置。
        weights = scores.softmax(dim=-1)
        # 5. 每头做 (L,S) @ (S,d) → (L,d)。例如某行权重为 [0.2,0.8,0,0,0]，
        #    这行输出是 0.2 × V[0] + 0.8 × V[1]，其中 V[j] 指当前头在位置 j 的向量。
        values = weights @ v

        # 6. values 是 (B,H,L,d)。用 _ 接收下面用不到的轴长度，只取 B 和 L。
        batch, _, queries, _ = values.shape
        # 先恢复 (B,L,H,d)，同一位置的各头结果才会相邻。直接合并原来的最后两轴
        # 会把不同位置拼在一起。reshape 里的 -1 表示由元素总数推算该维长度 H×d。
        # 整段示例为 (2,3,5,4) → (2,5,3,4) → (2,5,12)。
        joined = values.transpose(1, 2).reshape(batch, queries, -1)
        # 7. 输出层把各头拼出的 12 个数线性组合成 12 个数。返回 (B,L,D)，
        # 供 Block 与输入向量做残差相加。把向量变成词表分数还要等所有 Block 算完。
        return self.out_proj(joined)


class TinyTransformer(TransformerBase):
    """在已经验证的 Day 83 Block 顺序上加入 Prefill 和逐步 Decode。"""

    # 把类本身交给 TransformerBase。父类为每个 Block 各创建一个 ManualAttention，
    # 并把原注意力层初始化好的参数复制过来。不同 Block 各有自己的权重。
    attention_class = ManualAttention

    def forward_cached(self, ids, cache=None):
        """返回新增位置的词表分数和逐层 K/V，历史缓存不会被就地改写。"""
        # 按 cache_parity 的前两次调用读下面的代码，ID 与检查里的小词表对应。
        # 首次处理提示词（Prefill）传 [[BOS, 4, 5]]，即 BOS、lily、ran，cache=None。
        # 接着逐词计算（Decode）传 [[6]]，即 tom，同时传入上一次返回的缓存。
        # 这里的 6 是测试事先指定的输入，实际生成时由上一轮最后位置的分数选出。

        # 1. 父类检查 ids 是否为单条无 PAD 的整数序列、各层缓存是否匹配、总长度是否越界。
        #    它从缓存的 K 读取旧位置数。首次没有历史，previous=0，第二次为 3。
        previous = self.cached_input_length(ids, cache)
        # ids.shape[1] 只数本次输入的位置。end 是处理后的总长度，先为 0+3=3，再为 3+1=4。
        end = previous + ids.shape[1]
        # arange 包含起点、排除终点。两次分别查位置 [0,1,2] 和 [3]。若每次从 0 开始，
        # 模型就会把 tom 当成开头的词来编码。device 让位置编号和输入在同一设备上。
        positions = torch.arange(previous, end, device=ids.device)
        # 每个 ID 查一个 12 维词向量，每个编号查一个 12 维位置向量，按位置相加。
        # (1,3,12) + (3,12) → (1,3,12)。下一次只为 tom 得到 (1,1,12)。
        vectors = self.embedding(ids) + self.positions(positions)

        # 2. 给每个新查询标出哪些列在它的未来。左边 [None, :] 把 Key 编号排成一行，
        #    右边 [:, None] 把查询编号排成一列。比较时每个查询都与所有 Key 编号比较。
        #    首次的三行分别是 [假,真,真]、[假,假,真]、[假,假,假]，真表示禁止读取。
        #    第二次比较 [0,1,2,3] > 3，得到一行四个假，tom 能读前三个位置和自己。
        #    因果限制让旧位置始终看不到后来追加的词，因此同一模型能复用旧位置的 K/V。
        blocked = torch.arange(end, device=ids.device)[None, :] > positions[:, None]

        # 3. 按 Block 顺序收集本轮要返回的缓存。列表中每一项是这一层的一对 (K,V)。
        updated = []
        # enumerate 同时给出从 0 开始的层号 index 和对应的模块 block。
        for index, block in enumerate(self.blocks):
            # 先用 norm1 在每个新位置内做归一化，再用本层权重计算 Q、K、V。
            # 首次三者都是 (1,3,3,4)，两个 3 分别是头数和位置数。第二次都是 (1,3,1,4)。
            q, new_k, new_v = block.attention.project(block.norm1(vectors))
            # 首次传入了整个提示词，当前 K/V 已经齐全。后续才要接上旧位置。
            if cache is not None:
                # 每层收到的向量和投影参数都可能不同，必须按层号取出这一层自己的历史。
                previous_k, previous_v = cache[index]
                # 轴按 0 故事、1 头、2 位置、3 特征排列。cat 沿位置轴把旧 K 排在新 K 前面。
                # (1,3,3,4) 和 (1,3,1,4) 拼成 (1,3,4,4)。赋值后 new_k 已包含全部位置。
                new_k = torch.cat((previous_k, new_k), dim=2)
                # V 也按同样顺序拼接，确保第 j 个匹配分数能读到第 j 个 V。
                # 只求新位置的输出，所以只需要新 Q，不用缓存或重新计算旧 Q。
                new_v = torch.cat((previous_v, new_v), dim=2)
            # 保存完整 K/V 供下一轮使用。cat 创建新张量，传进来的旧缓存保持原样。
            updated.append((new_k, new_v))

            # 4. 新 Q 读取本层的完整 K/V。第二次调用时，3 个头各算 1 行、4 列分数。
            #    每头加权汇总 V 得到 4 个数，合并并做输出投影后得到 (1,1,12)。
            #    再把注意力输出与本层归一化前的输入相加，完成第一次残差连接。
            vectors = vectors + block.attention.attend(q, new_k, new_v, blocked)
            # 5. 对刚相加的结果做 norm2，再逐位置经过前馈网络（小模型为 12 → 24 → 12）。
            #    把前馈输出与归一化前的向量相加。下一层用这个结果计算它自己的 Q、K、V。
            vectors = vectors + block.ffn(block.norm2(vectors))

        # 6. 最终归一化后，head 给每个新位置算 11 个词表分数。首次返回 (1,3,11)，
        #    第二次返回 (1,1,11)。生成程序用最后一个位置的分数选择下一个 Token。
        #    逗号分开两个返回值。tuple(updated) 把逐层收集的列表转成 ((K0,V0),(K1,V1))。
        return self.head(self.final_norm(vectors)), tuple(updated)


def main():
    """用参考实现运行同一套检查、对照实验、计时和续写入口。"""
    # run_cli 解析 --stage 等命令行选项，run_checks 是 reference_checks.py 的检查入口。
    from experiment import run_cli
    from reference_checks import run_checks

    # 传入模型类和检查函数，由所选阶段决定何时调用。reference=True 选用参考结果目录。
    run_cli(TinyTransformer, run_checks, reference=True)


# 直接执行这个文件才启动命令行。测试导入 TinyTransformer 时不会自动训练。
if __name__ == "__main__":
    main()

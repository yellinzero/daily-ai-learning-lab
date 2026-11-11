"""Day 72：单头注意力的矩阵与批量计算，只做前向演算。

在 daily-ai-learning-lab 仓库根目录运行：
uv run python days/day-072-single-head-attention-batch/attention_batch.py
"""
import math
import numpy as np


def attention(X, W_Q, W_K, W_V):
    """用共用参数计算各位置的读取权重 A 和输出 O。

    X 为 (n, d_in) 或 (B, n, d_in)；W_Q、W_K 为 (d_in, d_k)，
    W_V 为 (d_in, d_v)。A 为 (n, n) 或 (B, n, n)，
    O 为 (n, d_v) 或 (B, n, d_v)。n 是位置数，B 是句子数。
    """
    # X 可以是一条句子的 (n, d_in)，也可以是多条句子的 (B, n, d_in)。
    # 以下形状以带 batch 轴的情况为例。
    # @ 表示矩阵乘法；各条句子使用相同的参数，分别完成计算。
    Q = X @ W_Q  # (B, n, d_k)
    K = X @ W_K  # (B, n, d_k)
    V = X @ W_V  # (B, n, d_v)

    # -1 是最后一轴，-2 是倒数第二轴。
    # 只交换 K 的最后两轴：(B, n, d_k) → (B, d_k, n)。
    # batch 轴不动，每条句子的 Key 分别转置。
    K_transposed = np.swapaxes(K, -1, -2)
    d_k = Q.shape[-1]  # Query 向量的分量数，用于确定缩放因子。
    scores = (Q @ K_transposed) / np.sqrt(d_k)  # (B, n, n)

    # scores 的三个轴依次是：句子、查询位置、被读取位置。
    # axis=-1 表示在最后一轴上比较：固定一句话和一个查询，
    # 从这一行的所有位置分数中取最大值，而不是沿某一列向下比较。
    # 例如一行 [1, 5, 2]，取最大值并保留轴后得到 [5]。
    # keepdims=True 把最后一轴从 n 缩为 1，形状为 (B, n, 1)；
    # 不保留这一轴时，结果形状为 (B, n)。
    row_max = scores.max(axis=-1, keepdims=True)
    # 每行减去自己的最大值，避免后面取指数时数值过大。
    # 同一行的指数值都乘上相同因子，归一化时抵消，权重不变。
    shifted = scores - row_max
    exp_scores = np.exp(shifted)

    # 每行指数值分别求和，保留轴后形状为 (B, n, 1)。
    # 每个元素除以所属行的总和，得到各查询自己的读取权重。
    row_sum = exp_scores.sum(axis=-1, keepdims=True)
    A = exp_scores / row_sum  # (B, n, n)，每行权重之和为 1。

    # 矩阵乘法分别在各条句子内部完成，不混合不同句子的 Value。
    O = A @ V  # (B, n, d_v)
    return A, O

def main():
    """准备两条固定教学样本，打印结果，并核对批量计算的正确性。"""
    # np.array 将给定数字组成数组；每条句子有 3 个位置，每个位置 2 个分量。
    X_first = np.array([[1., 0.], [0., 1.], [1., 1.]])
    X_second = np.array([[0., 0.], [1., 0.], [0., 1.]])

    # 新增第 0 轴来排列两条句子，形状从两份 (3, 2) 变为 (2, 3, 2)。
    X_batch = np.stack([X_first, X_second], axis=0)

    # 两条句子共用这三组投影参数，均为固定的教学数值。
    W_Q = np.array([[1., 0.], [0., 0.]])
    W_K = np.array([[1., 0.], [0., 1.]])
    W_V = np.array([[0., 2.], [1., 0.]])

    # 只计算注意力权重和输出，不进行训练或参数更新。
    A, O = attention(X_batch, W_Q, W_K, W_V)

    np.set_printoptions(precision=6, suppress=True)
    print('X_batch shape:', X_batch.shape)
    print('A shape:', A.shape, 'O shape:', O.shape)
    print('First sequence A:\n', A[0])
    print('First sequence O:\n', O[0])
    print('Second sequence O:\n', O[1])

    # 以下是演算核对：逐条句子、逐个查询计算点积与加权和，和批量结果比较。
    for b, sequence in enumerate(X_batch):
        Q, K, V = sequence @ W_Q, sequence @ W_K, sequence @ W_V
        for i, query in enumerate(Q):
            raw = [sum(float(q) * float(k) for q, k in zip(query, key))
                   / math.sqrt(len(query)) for key in K]
            exps = [math.exp(s - max(raw)) for s in raw]
            weights = [e / sum(exps) for e in exps]
            expected = [sum(weights[j] * V[j, c] for j in range(len(V)))
                        for c in range(V.shape[-1])]
            np.testing.assert_allclose(A[b, i], weights, atol=1e-12)
            np.testing.assert_allclose(O[b, i], expected, atol=1e-12)
    np.testing.assert_allclose(A.sum(axis=-1), 1.)
    np.testing.assert_allclose(O[0, 2], [0.5988879073202141, 1.6044483707191437])

    # 只修改第二条句子，确认第一条句子的权重和输出不变。
    changed = X_batch.copy()
    changed[1, 0, 0] += 3.
    changed_A, changed_O = attention(changed, W_Q, W_K, W_V)
    np.testing.assert_allclose(changed_A[0], A[0])
    np.testing.assert_allclose(changed_O[0], O[0])
    assert not np.allclose(changed_O[1], O[1])

    # 将 Value 改为三维，确认输出跟随变成三维，读取权重保持不变。
    W_V_three = np.column_stack([W_V, np.array([1., -1.])])
    different_A, different_O = attention(X_batch, W_Q, W_K, W_V_three)
    assert different_O.shape == (2, 3, 3)
    np.testing.assert_allclose(different_A, A)
    np.testing.assert_allclose(different_O[..., :2], O)
    print('Verified: scalar equivalence, row sums, Day 71 result, batch independence, d_k != d_v.')


if __name__ == '__main__':
    main()

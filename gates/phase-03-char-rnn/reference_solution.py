"""Phase 3 Gate 参考答案：先独立完成 Challenge，再用本文件对照。"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def encode(text, stoi):
    """按字符查表，返回整数列表；不认识的字符统一使用 UNK 的编号。"""
    return [stoi.get(char, stoi["<UNK>"]) for char in text]


def decode(ids, itos):
    """按编号查回字符，再按原顺序拼接成字符串。"""
    return "".join(itos[index] for index in ids)


def get_batch(split_ids, batch_size, T, *, generator, device):
    """随机抽取 batch_size 段文本，返回输入 X 和右移一位的目标 Y。"""
    if batch_size < 1 or T < 1 or len(split_ids) <= T:
        raise ValueError("batch 大小和窗口长度必须为正，文本至少需要 T+1 个字符。")
    # 起点最大取到 len(split_ids)-T-1，确保最后一个目标字符仍在当前集合里。
    starts = torch.randint(len(split_ids) - T, (batch_size,), generator=generator)
    # 每段输入作为一行。例如取到 hello，输入是 hell，目标就是 ello。
    X = torch.stack([split_ids[s:s + T] for s in starts.tolist()])
    Y = torch.stack([split_ids[s + 1:s + T + 1] for s in starts.tolist()])
    return X.to(device), Y.to(device)


class CharacterLM(nn.Module):
    """共用字符查表层、输出层和时间循环；子类决定如何更新记忆。"""

    def __init__(self, vocab_size, embedding_dim=32, hidden_dim=64):
        """创建所有位置共用的层：字符向量长度 D、记忆长度 H、词表大小 V。"""
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def initial_state(self, batch_size):
        """新文本从全零记忆开始；RNN 使用 h，LSTM 使用 h、c。"""
        # new_zeros 是 PyTorch 的便捷写法：借用已有 Tensor 的数字类型和 CPU/GPU 设备，另建全零 h。
        # embedding.weight 只是参照，它的权重不会被清零；也可用同类型、同设备的其他参数作参照。
        h = self.embedding.weight.new_zeros(batch_size, self.hidden_dim)
        return (h, torch.zeros_like(h)) if isinstance(self, LSTMLM) else (h,)

    def forward(self, X, state=None, retain_states=False):
        """依次读完每个字符，返回 (所有位置的打分, 最后状态, 诊断记录)。"""
        if X.ndim != 2 or X.shape[1] == 0:
            raise ValueError("X 应是 (B,T) 的整数 Tensor，且 T 至少为 1。")
        # 输入 B 条文本、每条 T 个编号，查表后每个字符对应 D 个数字。
        embedded = self.embedding(X)
        state = self.initial_state(X.shape[0]) if state is None else state
        outputs, trace = [], []
        for position in range(X.shape[1]):
            # 取出所有文本在同一位置的字符向量，再用同一组参数更新状态。
            # *state 将 (h,) 或 (h,c) 展开为 step 需要的参数；这里不切断求导路径。
            state = self.step(embedded[:, position, :], *state)
            if retain_states:
                # 仅诊断时保留原状态节点的梯度。普通训练不用保存这些额外记录。
                for value in state:
                    value.retain_grad()
                trace.append(state)
            # state[0] 是 h；每个位置都根据当前 h 给下一字符打分。
            outputs.append(self.output(state[0]))
        # 每步的打分是 (B,V)，按时间排成 (B,T,V)，与目标 Y 的位置一一对应。
        return torch.stack(outputs, dim=1), state, trace


class RNNLM(CharacterLM):
    """用当前字符和旧记忆更新 h 的基础 RNN。"""

    def __init__(self, vocab_size, embedding_dim=32, hidden_dim=64):
        """层只创建一次，之后读每个字符时重复使用。"""
        super().__init__(vocab_size, embedding_dim, hidden_dim)
        self.x_to_h = nn.Linear(embedding_dim, hidden_dim)
        self.h_to_h = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def step(self, x_t, h_prev):
        """分别处理当前输入和旧 h，相加后经过 tanh，返回新状态 (h,)。"""
        h = torch.tanh(self.x_to_h(x_t) + self.h_to_h(h_prev))
        return (h,)


class LSTMLM(CharacterLM):
    """使用三个门和候选内容更新 h、c 的 LSTM。"""

    def __init__(self, vocab_size, embedding_dim=32, hidden_dim=64):
        """每个分支都处理当前输入和旧 h，只在输入分支保留一份偏置。"""
        super().__init__(vocab_size, embedding_dim, hidden_dim)
        self.x_gates = nn.ModuleDict({
            name: nn.Linear(embedding_dim, hidden_dim)
            for name in ("f", "i", "o", "g")
        })
        self.h_gates = nn.ModuleDict({
            name: nn.Linear(hidden_dim, hidden_dim, bias=False)
            for name in ("f", "i", "o", "g")
        })

    def step(self, x_t, h_prev, c_prev):
        """计算保留、写入和输出的比例，返回更新后的 (h,c)。"""
        f = torch.sigmoid(self.x_gates["f"](x_t) + self.h_gates["f"](h_prev))
        i = torch.sigmoid(self.x_gates["i"](x_t) + self.h_gates["i"](h_prev))
        o = torch.sigmoid(self.x_gates["o"](x_t) + self.h_gates["o"](h_prev))
        g = torch.tanh(self.x_gates["g"](x_t) + self.h_gates["g"](h_prev))
        # f 决定旧 c 保留多少，i 决定候选内容 g 写入多少；* 是对应元素相乘。
        c = f * c_prev + i * g
        h = o * torch.tanh(c)
        return h, c


def train_step(model, X, Y, optimizer, clip=1.0):
    """用这批文本更新一次参数，返回普通数值 (平均 loss, 裁剪前总梯度范数)。"""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits, _, _ = model(X)
    # 每个字符位置都是一道分类题：整理成一行一道题，并使用所有题的平均误差。
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), Y.reshape(-1))
    loss.backward()
    # 原地缩小过大的参数梯度；返回值是缩小前的总范数，用来观察更新信号是否稳定。
    norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)
    optimizer.step()
    return loss.item(), norm.item()


def generate(model, prefix, new_chars, stoi, itos, seed, temperature=1.0):
    """读一次前缀，随后把自己生成的字符接着输入，返回前缀加续写文本。"""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature 必须是大于 0 的有限数值。")
    if not prefix or new_chars < 0:
        raise ValueError("开头不能为空，新增字符数不能为负。")
    if new_chars == 0:
        return prefix
    previous = model.training
    device = model.embedding.weight.device
    # 采样使用独立的 CPU 随机数生成器，不改动训练使用的随机过程。
    generator = torch.Generator().manual_seed(seed)
    generated = []
    model.eval()
    try:
        with torch.no_grad():
            X = torch.tensor([encode(prefix, stoi)], dtype=torch.long, device=device)
            logits, state, _ = model(X)
            for position in range(new_chars):
                # 最后位置的分数除以温度再转成概率；温度只影响抽样，不改变模型参数。
                probabilities = torch.softmax(logits[:, -1, :] / temperature, dim=-1)
                next_id = torch.multinomial(probabilities.cpu(), 1, generator=generator).item()
                generated.append(next_id)
                if position + 1 < new_chars:
                    # 前面的字符已经读过，只输入刚生成的字符，并延续现有记忆。
                    X = torch.tensor([[next_id]], dtype=torch.long, device=device)
                    logits, state, _ = model(X, state=state)
    finally:
        model.train(previous)
    return prefix + decode(generated, itos)


def state_gradients(model, X, Y):
    """训练后的诊断工具：观察最后位置误差对各步状态的梯度，不更新参数。"""
    previous = model.training
    model.eval()
    model.zero_grad(set_to_none=True)
    try:
        # 这里需要求导，与不记录梯度的常规验证不同。
        with torch.enable_grad():
            logits, _, trace = model(X, retain_states=True)
            loss = F.cross_entropy(logits[:, -1, :], Y[:, -1])
            loss.backward()
        T = X.shape[1]
        result = {"distance": list(range(T - 1, -1, -1))}
        for index, name in enumerate(("h", "c")[:len(trace[0])]):
            # 每个状态有 B 行，每行 H 个数字。先求每行梯度的大小，再对 B 条文本取平均。
            # 读取的是前向循环中实际使用的节点，不是后来重新拼接出来的副本。
            result[name] = [
                state[index].grad.norm(p=2, dim=1).mean().item()
                for state in trace
            ]
        return result
    finally:
        # backward 也会计算参数梯度；诊断不拿它更新权重，结束后全部清空。
        model.zero_grad(set_to_none=True)
        model.train(previous)

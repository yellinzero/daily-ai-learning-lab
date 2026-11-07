"""默认配置示例：先复制为 config.py，再调整模型大小、训练量和生成方式。"""

from copy import deepcopy
import math


# 效果不好时可以自行调整参数做实验。建议每次只改一项，比较验证 loss 和固定生成样例。
# 增大 D、H 或 B 会增加计算量；增加 steps 会延长训练时间，均不保证效果一定改善。
CONFIG = {
    "B": 16,                   # 一次同时训练多少段文本。
    "D": 32,                   # 每个字符查表后得到多长的向量。
    "H": 128,                  # 每条文本的记忆状态长度；可比较 64、128、256。
    "lr": 0.001,               # 学习率：每次更新参数的幅度。
    "clip": 1.0,               # 梯度裁剪阈值，限制一次更新前的总梯度大小。
    "seed": 42,                # 控制模型初始化和训练抽样，方便复现实验。
    "device": "cpu",           # cpu；Apple GPU 可用 mps，NVIDIA GPU 可用 cuda。
    "cpu_threads": 1,          # CPU 计算线程数，小模型先用 1。
    "train_fraction": 0.8,     # 全文前 80% 用于训练。
    "val_fraction": 0.1,       # 接下来 10% 用于验证，其余用于最终测试。
    "eval_T": 128,             # 每道验证/测试题的输入字符数，四组使用相同长度。
    "eval_count": 32,          # 验证集、测试集各固定抽多少段文本。
    "eval_batch_size": 16,     # 一次评估多少段；调小可减少评估时的内存占用。
    "eval_every_targets": 51200,  # 每训练这些目标字符，检查一次验证 loss。
    "val_seed": 43,            # 固定验证窗口的抽样种子。
    "test_seed": 44,           # 固定测试窗口的抽样种子。
    "diagnostic_count": 16,    # 用多少道验证题观察状态梯度，不用于更新参数。
    "generation_prefix": "First Citizen:",  # 训练前后生成样例使用的同一个开头。
    "new_chars": 300,          # 每段样例新增多少字符，也是交互的默认生成长度。
    "generation_seeds": [1, 2, 3],  # 各生成一段样例，避免只挑最好的一段。
    "temperature": 1.0,        # 必须大于 0；可试 0.8，更偏向高概率字符，也可能更重复。
    # steps 是参数更新次数，T 是每条输入的字符数。
    # 对照实验保持各组 B*T*steps 相等；长窗口为短窗口的 4 倍，步数相应取 1/4。
    "groups": [
        {"group": "A", "model": "rnn",  "T": 32,  "steps": 20000},
        {"group": "B", "model": "rnn",  "T": 128, "steps": 5000},
        {"group": "C", "model": "lstm", "T": 32,  "steps": 20000},
        {"group": "D", "model": "lstm", "T": 128, "steps": 5000},
    ],
}


def get_config():
    """读取并检查配置，返回独立副本；命令行覆盖它时不会修改上面的默认值。"""
    config = deepcopy(CONFIG)
    for key in ("B", "D", "H", "cpu_threads", "eval_T", "eval_count",
                "eval_batch_size", "eval_every_targets", "diagnostic_count", "new_chars"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} 必须是正整数")
    for key in ("lr", "clip", "temperature"):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} 必须是大于 0 的有限数值")
    for key in ("seed", "val_seed", "test_seed"):
        if type(config[key]) is not int or not 0 <= config[key] < 2**63:
            raise ValueError(f"{key} 必须是 0 到 2**63-1 之间的整数")
    fractions = (config["train_fraction"], config["val_fraction"])
    if not all(math.isfinite(v) and 0 < v < 1 for v in fractions) or sum(fractions) >= 1:
        raise ValueError("训练和验证占比必须大于 0，且相加小于 1，给测试集留出文本")
    if config["device"] not in ("cpu", "mps", "cuda"):
        raise ValueError("device 只能是 cpu、mps 或 cuda")
    if config["diagnostic_count"] > config["eval_count"]:
        raise ValueError("diagnostic_count 不能超过 eval_count")
    if not isinstance(config["generation_prefix"], str) or not config["generation_prefix"]:
        raise ValueError("generation_prefix 不能为空")
    seeds = config["generation_seeds"]
    if not seeds or any(type(s) is not int or not 0 <= s < 2**63 for s in seeds):
        raise ValueError("generation_seeds 至少包含一个有效的非负整数种子")
    groups = config["groups"]
    if len(groups) != 4 or {g["group"] for g in groups} != set("ABCD"):
        raise ValueError("groups 必须包含 A、B、C、D 四组，且组名不能重复")
    for group in groups:
        if group["model"] not in ("rnn", "lstm"):
            raise ValueError("model 只能是 rnn 或 lstm")
        for key in ("T", "steps"):
            if type(group[key]) is not int or group[key] < 1:
                raise ValueError(f"{group['group']} 组的 {key} 必须是正整数")
    return config

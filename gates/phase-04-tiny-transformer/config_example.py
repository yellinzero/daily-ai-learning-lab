"""默认实验只比较 Block 数。复制为 config.py 后可以修改本地配置。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentConfig:
    """集中管理模型大小、数据数量与训练设置，两个实验组共用。"""

    seed: int = 90
    device: str = "cpu"
    threads: int = 4
    layers: tuple[int, int] = (1, 2)
    d_model: int = 64
    n_heads: int = 4
    d_ff: int = 128
    # 保留 Day 83 的 128 位置设置，覆盖原筛选规则保留的最长训练故事。
    context: int = 128
    vocab_limit: int = 2048
    train_stories: int = 1024
    validation_stories: int = 128
    test_stories: int = 128
    epochs: int = 2
    batch_size: int = 8
    learning_rate: float = 0.001
    generation_tokens: int = 40


CONFIG = ExperimentConfig()

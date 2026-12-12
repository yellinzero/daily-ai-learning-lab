"""复用 Day 83 的模型和数据，定义多头注意力与 KV 缓存的公共接口。"""

from pathlib import Path
import sys

import torch
from torch import nn

# Day 83 用独立的脚本目录组织代码。加入该目录后，沿用已有的模型和数据模块。
DAY83 = Path(__file__).resolve().parents[2] / "days" / "day-083-transformer-training"
sys.path.insert(0, str(DAY83))
from model import ModelConfig, StoryTransformer, generate
from story_data import BOS, EOS, PAD, collate, load_data, prepare_data, tokenize
from train import choose_device, evaluate


class AttentionBase(nn.Module):
    """保存与 Day 83 相同形状的权重，供手写注意力和已有 Block 使用。"""

    def __init__(self, config):
        """创建打包的 Q/K/V 权重、偏置和输出层，构造模型时会复制初始化好的数值。"""
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        # 前 D 行属于 Q，再接 D 行 K、D 行 V。nn.Linear 的权重按“输出、输入”排。
        dim = config.d_model
        self.in_proj_weight = nn.Parameter(torch.zeros(3 * dim, dim))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * dim))
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, query, key, value, *, attn_mask, key_padding_mask, need_weights=False):
        """接收 Day 83 Block 的自注意力输入 (B,T,D)，返回其原接口要求的二元组。"""
        if not (query is key is value) or need_weights:
            raise ValueError("本练习只支持自注意力，返回输出向量即可")
        q, k, v = self.project(query)
        return self.attend(q, k, v, attn_mask, key_padding_mask), None


class TransformerBase(StoryTransformer):
    """沿用 Day 83 的位置表、残差和语言模型输出，只替换每个 Block 的注意力。"""

    def __init__(self, config):
        """把每个 Block 已初始化的注意力权重复制到同形状的手写模块中。"""
        if min(config.n_heads, config.n_layers, config.d_model, config.context) < 1:
            raise ValueError("头数、Block 数、向量维度和输入上限必须为正")
        if config.d_model % config.n_heads:
            raise ValueError("向量维度必须能被头数整除")
        super().__init__(config)
        for block in self.blocks:
            attention = self.attention_class(config)
            attention.load_state_dict(block.attention.state_dict())
            block.attention = attention

    def cached_input_length(self, ids, cache):
        """检查单条无 PAD 输入与各层缓存，返回本轮之前已经处理的位置数。"""
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1 or ids.dtype != torch.long:
            raise ValueError("缓存模式要求单条非空整数输入，形状为 (1,T)")
        if ids.eq(PAD).any():
            raise ValueError("缓存模式不接受 PAD")
        if cache is None:
            previous = 0
        else:
            if ids.shape[1] != 1 or len(cache) != len(self.blocks):
                raise ValueError("Decode 每次输入一个 Token，每个 Block 都需要一份缓存")
            previous = cache[0][0].shape[2]
            expected = (1, self.config.n_heads, previous, self.config.d_model // self.config.n_heads)
            if previous < 1 or any(k.shape != expected or v.shape != expected for k, v in cache):
                raise ValueError("各层 K、V 的头数、历史长度和维度必须一致")
        if previous + ids.shape[1] > self.config.context:
            raise ValueError("本轮输入会超出模型的总位置上限")
        return previous


class CachedGeneratorView(nn.Module):
    """把 Day 84 的选词循环接到练习的 forward_cached，每轮只传必要的输入。"""

    def __init__(self, model):
        """一次续写使用一份独立的缓存；复用已训练模型和原来的长度定义。"""
        super().__init__()
        self.model = model
        self.config = model.config
        self.training = model.training
        self.cache = None

    def forward(self, prefix):
        """首次传入完整提示词，之后只传入追加在前缀末尾的 Token。"""
        new_ids = prefix if self.cache is None else prefix[:, -1:]
        logits, self.cache = self.model.forward_cached(new_ids, self.cache)
        return logits


def generate_story(model, prompt, vocabulary, *, use_cache=False, **settings):
    """用 Day 84 的同一套选词、采样和停止条件，切换是否使用缓存。"""
    predictor = CachedGeneratorView(model) if use_cache else model
    return generate(predictor, prompt, vocabulary, **settings)


def cache_bytes(cache):
    """统计各层实际存放的 K、V 数据字节，不包括模型权重和中间张量。"""
    return sum(tensor.numel() * tensor.element_size() for layer in cache for tensor in layer)

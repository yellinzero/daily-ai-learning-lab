"""用同一条提示词和相同的后续 ID，比较重算前缀与使用缓存。"""

import statistics
import time

import torch

from framework import BOS, cache_bytes, tokenize


def synchronize(device):
    """等本机加速设备完成已提交的计算，避免把排队当作算完。"""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def replay(model, prefix, continuation, use_cache, *, collect_scores=False):
    """返回首次处理耗时、后续处理耗时、每轮词表分数和最后缓存。

    prefix 是单条 (1,T) 提示词，continuation 是已经准备好的单 Token Tensor 列表。
    两条路径用相同输入。collect_scores 只在热身时留存每轮分数，供正确性对照。
    """
    device = prefix.device
    synchronize(device)
    start = time.perf_counter()
    if use_cache:
        result, cache = model.forward_cached(prefix)
    else:
        result, cache = model(prefix), None
    synchronize(device)
    prefill = time.perf_counter() - start
    values = [result[:, -1, :].clone()] if collect_scores else []
    current = prefix
    start = time.perf_counter()
    for token in continuation:
        if use_cache:
            result, cache = model.forward_cached(token, cache)
        else:
            current = torch.cat((current, token), dim=1)
            result = model(current)
        if collect_scores:
            values.append(result[:, -1, :].clone())
    synchronize(device)
    return prefill, time.perf_counter() - start, values, cache


@torch.no_grad()
def benchmark_cache(model, vocabulary, prompt, decode_tokens, repeats):
    """先热身，再交替测量。返回耗时中位数、最大分数误差和 K/V 数据量。"""
    if min(decode_tokens, repeats) < 1:
        raise ValueError("继续输入的 Token 数和重复计时次数都必须为正")
    lookup = {word: i for i, word in enumerate(vocabulary)}
    words = tokenize(prompt)
    if not words or any(word not in lookup for word in words):
        raise ValueError("计时提示词必须包含词表中已有的正文 Token")
    device = next(model.parameters()).device
    prefix = torch.tensor([[BOS] + [lookup[word] for word in words]], device=device)
    if prefix.shape[1] + decode_tokens > model.config.context:
        raise ValueError("提示词和继续输入的 Token 合计超过位置上限")
    following = [torch.tensor([[lookup[words[i % len(words)]]]], device=device)
                 for i in range(decode_tokens)]
    model.eval()

    full = replay(model, prefix, following, False, collect_scores=True)
    cached = replay(model, prefix, following, True, collect_scores=True)
    for expected, actual in zip(full[2], cached[2], strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
    maximum_error = max((a - b).abs().max().item() for a, b in zip(full[2], cached[2], strict=True))
    measurements = {False: [], True: []}
    for i in range(repeats):
        # 交换两种测量的先后顺序，减少固定顺序造成的偏差。
        for cached_mode in ((False, True) if i % 2 == 0 else (True, False)):
            prefill, decode, _, _ = replay(model, prefix, following, cached_mode)
            measurements[cached_mode].append((prefill, decode))
    return {
        "device": str(device), "threads": torch.get_num_threads(), "prompt": prompt,
        "prompt_tokens_including_bos": prefix.shape[1],
        "continuation_ids": [lookup[words[i % len(words)]] for i in range(decode_tokens)],
        "decode_rounds": decode_tokens, "repeats": repeats, "max_logit_error": maximum_error,
        "k_v_bytes": cache_bytes(cached[3]),
        "without_cache": {"prefill_s": statistics.median(v[0] for v in measurements[False]),
                          "decode_s": statistics.median(v[1] for v in measurements[False])},
        "with_cache": {"prefill_s": statistics.median(v[0] for v in measurements[True]),
                       "decode_s": statistics.median(v[1] for v in measurements[True])},
    }

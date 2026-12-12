"""展示怎样用固定输入和检查条件验证注意力、训练数据与缓存。"""

import torch
from torch.nn import functional as F

from framework import BOS, EOS, PAD, ModelConfig, StoryTransformer, collate, generate_story


# 在 CPU float64 下，PyTorch 的实现和手写实现允许浮点运算次序带来的微小差异。
TOLERANCE = {"atol": 1e-10, "rtol": 1e-8}


def small_config():
    """小词表、双 Block 和三个头，检查时不需要下载语料。"""
    return ModelConfig(vocab_size=11, context=8, d_model=12, n_heads=3, n_layers=2, d_ff=24)


def max_error(left, right):
    """返回两个 Tensor 的最大绝对误差，供 JSON 报告使用。"""
    return (left - right).abs().max().detach().item()


def attention_equivalence(model_class):
    """用同一份权重和同一份上游梯度，比输出和反传结果。"""
    torch.manual_seed(90)
    config = small_config()
    original = StoryTransformer(config).double().blocks[0].attention
    candidate = model_class(config).double().blocks[0].attention
    candidate.load_state_dict(original.state_dict())
    x = torch.randn(2, 5, config.d_model, dtype=torch.float64, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    causal = torch.ones(5, 5, dtype=torch.bool).triu(1)
    padding = torch.tensor([[False, False, False, False, False], [False, False, False, True, True]])

    expected = original(x, x, x, attn_mask=causal, key_padding_mask=padding, need_weights=False)[0]
    actual = candidate(y, y, y, attn_mask=causal, key_padding_mask=padding, need_weights=False)[0]
    torch.testing.assert_close(actual, expected, **TOLERANCE)

    # 用同一个 (B,T,D) 张量为输出加权，作为两路反传共同的上游梯度。
    upstream = torch.randn_like(expected)
    expected.backward(upstream)
    actual.backward(upstream)
    torch.testing.assert_close(y.grad, x.grad, **TOLERANCE)
    expected_gradients = dict(original.named_parameters())
    parameter_errors = {}
    for name, value in candidate.named_parameters():
        reference = expected_gradients[name].grad
        torch.testing.assert_close(value.grad, reference, **TOLERANCE)
        parameter_errors[name] = max_error(value.grad, reference)
    assert set(parameter_errors) == set(expected_gradients)
    return {"logits_shape": list(actual.shape), "output_error": max_error(actual, expected),
            "input_gradient_error": max_error(y.grad, x.grad), "parameter_gradient_errors": parameter_errors,
            "tolerance": TOLERANCE}


def training_invariants(model_class):
    """验证样本约定，逐次只改变后文、PAD 或同批其他故事。"""
    torch.manual_seed(91)
    config = small_config()
    model = model_class(config).double()
    stories = [torch.tensor([BOS, 4, 5, EOS]), torch.tensor([BOS, 6, EOS])]
    inputs, targets = collate(stories)
    assert inputs.tolist() == [[BOS, 4, 5], [BOS, 6, PAD]]
    assert targets.tolist() == [[4, 5, EOS], [6, EOS, PAD]]
    assert model.embedding.weight is model.head.weight

    model.eval()
    with torch.no_grad():
        scores = model(inputs)
        assert scores.shape == (2, 3, config.vocab_size)
        future = inputs.clone()
        future[0, 2] = 7
        causal_error = max_error(scores[0, :2], model(future)[0, :2])
        torch.testing.assert_close(scores[0, :2], model(future)[0, :2], **TOLERANCE)

        others = inputs.clone()
        others[1, 1] = 8
        other_scores = model(others)
        isolation_error = max_error(scores[0], other_scores[0])
        torch.testing.assert_close(scores[0], other_scores[0], **TOLERANCE)

        valid = targets.ne(PAD)
        padded_inputs = F.pad(inputs, (0, 2), value=PAD)
        padded_targets = F.pad(targets, (0, 2), value=PAD)
        padded_scores = model(padded_inputs)
        padding_error = max_error(padded_scores[padded_targets.ne(PAD)], scores[valid])
        torch.testing.assert_close(padded_scores[padded_targets.ne(PAD)], scores[valid], **TOLERANCE)
        loss = F.cross_entropy(scores[valid], targets[valid])
        ignored_pad_loss = F.cross_entropy(
            padded_scores.flatten(0, 1), padded_targets.flatten(), ignore_index=PAD
        )
        torch.testing.assert_close(ignored_pad_loss, loss, **TOLERANCE)

    # 检查真正使用的 Q/K/V 权重在一轮正常训练后发生了更新。
    model.train()
    weight = model.blocks[0].attention.in_proj_weight
    before = weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    optimizer.zero_grad(set_to_none=True)
    train_loss = F.cross_entropy(model(inputs).flatten(0, 1), targets.flatten(), ignore_index=PAD)
    train_loss.backward()
    optimizer.step()
    change = max_error(weight, before)
    assert change > 0
    return {"shift_checked": True, "valid_targets": valid.sum().item(), "causal_error": causal_error,
            "padding_error": padding_error, "batch_isolation_error": isolation_error,
            "loss_padding_error": max_error(loss, ignored_pad_loss), "attention_parameter_change": change}


@torch.no_grad()
def cache_parity(model_class):
    """对同一串输入逐轮检查全部词表分数、位置索引、缓存增长和结束原因。"""
    torch.manual_seed(92)
    config = small_config()
    model = model_class(config).double().eval()
    prefix = torch.tensor([[BOS, 4, 5]])
    next_ids = [6, 4, 7, 8, 5]
    full_prefixes = [prefix]
    for token in next_ids:
        full_prefixes.append(torch.cat((full_prefixes[-1], torch.tensor([[token]])), dim=1))
    expected = [model(full) for full in full_prefixes]
    positions = []

    def record_positions(_layer, args):
        """位置表的第一个参数是本轮真实读取的位置编号。"""
        positions.append(args[0].tolist())

    hook = model.positions.register_forward_pre_hook(record_positions)
    cache, errors, lengths = None, [], []
    try:
        for index, full in enumerate(full_prefixes):
            snapshot = None if cache is None else [(k.clone(), v.clone()) for k, v in cache]
            new_ids = full if cache is None else full[:, -1:]
            scores, newer = model.forward_cached(new_ids, cache)
            target = expected[index] if cache is None else expected[index][:, -1:]
            torch.testing.assert_close(scores, target, **TOLERANCE)
            errors.append(max_error(scores, target))

            length = full.shape[1]
            shape = (1, config.n_heads, length, config.d_model // config.n_heads)
            assert len(newer) == config.n_layers
            for layer, pair in enumerate(newer):
                assert len(pair) == 2
                for i, tensor in enumerate(pair):
                    assert tensor.shape == shape
                    if snapshot is not None:
                        previous = snapshot[layer][i]
                        torch.testing.assert_close(cache[layer][i], previous, rtol=0, atol=0)
                        torch.testing.assert_close(tensor[:, :, :-1], previous, rtol=0, atol=0)
            cache = newer
            lengths.append(length)
    finally:
        hook.remove()
    assert positions == [list(range(prefix.shape[1]))] + [[i] for i in range(prefix.shape[1], config.context)]

    # 利用同一个真实模型测试完整生成入口，控制输出层以覆盖三种停止分支。
    vocabulary = ["<pad>", "<bos>", "<eos>", "<unk>", "lily", "ran", "tom", "said", "hi", ".", ","]
    normal = [
        generate_story(model, "lily ran", vocabulary, count=3, seed=90, use_cache=mode)
        for mode in (False, True)
    ]
    assert normal[0]["generated_ids"] == normal[1]["generated_ids"]
    assert normal[0]["stop_reason"] == normal[1]["stop_reason"]

    def force_choice(_module, _inputs, output):
        """产生唯一的最高分。强制 EOS 或普通词以独立于模型预测质量。"""
        forced = torch.zeros_like(output)
        forced[..., selected] = 10
        return forced

    stops = {}
    for reason, prompt, n, selected, expected_count in (
        ("eos", "lily", 5, EOS, 1),
        ("max_new_tokens", "lily", 2, 4, 2),
        ("context_limit", "lily " * (config.context - 1), 5, 4, 1),
    ):
        handle = model.head.register_forward_hook(force_choice)
        try:
            for mode in (False, True):
                result = generate_story(model, prompt, vocabulary, count=n, temperature=0, use_cache=mode)
                assert result["stop_reason"] == reason
                assert result["generated_ids"] == [selected] * expected_count
        finally:
            handle.remove()
        stops[reason] = expected_count
    return {"positions": positions, "cache_lengths": lengths, "logit_errors": errors,
            "normal_generated_ids": normal[0]["generated_ids"], "forced_stop_counts": stops,
            "tolerance": TOLERANCE}


def run_checks(model_class):
    """运行三组检查，返回可写入 JSON 的结果。"""
    return {"attention": attention_equivalence(model_class),
            "training": training_invariants(model_class), "cache": cache_parity(model_class)}

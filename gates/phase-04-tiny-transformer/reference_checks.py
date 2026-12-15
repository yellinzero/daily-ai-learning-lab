"""展示怎样用固定输入和检查条件验证注意力、训练数据与缓存。"""

# 阅读时可以先看每组检查固定了什么、只改变了什么，再看 assert 比较了哪部分结果。
# attention_equivalence 对照手写注意力与 PyTorch，training_invariants 检查整套模型，
# cache_parity 对照整段重算与复用缓存。三组检查都可以在没有训练模型时运行。

import torch
from torch.nn import functional as F

from framework import BOS, EOS, PAD, ModelConfig, StoryTransformer, collate, generate_story


# 在 CPU float64 下，PyTorch 的实现和手写实现允许浮点运算次序带来的微小差异。
# assert_close(actual, expected, **TOLERANCE) 把字典展开成两个关键字参数。
# 对每个有限数值要求 |实际值 − 参考值| ≤ atol + rtol × |参考值|。
# 参考值接近 0 时主要看绝对误差，数值较大时相对误差也能提供余量。
TOLERANCE = {"atol": 1e-10, "rtol": 1e-8}


def small_config():
    """小词表、双 Block 和三个头，检查时不需要下载语料。"""
    # 词表 11 项，输入最多 8 个位置。每个位置 12 维，分给 3 个头，每头 4 维。
    # 两层 Block 可以检查是否按层读写缓存。每层前馈网络的中间向量有 24 个数。
    return ModelConfig(vocab_size=11, context=8, d_model=12, n_heads=3, n_layers=2, d_ff=24)


def max_error(left, right):
    """返回两个 Tensor 的最大绝对误差，供 JSON 报告使用。"""
    # 逐项相减 → 取绝对值 → 选最大的一个。detach 让记录值脱离计算图，
    # item 把只含一个数的张量转换成 Python 数字，方便写进检查报告。
    return (left - right).abs().max().detach().item()


def attention_equivalence(model_class):
    """用同一份权重和同一份上游梯度，比输出和反传结果。"""
    # 1. 固定随机种子，让重复运行时能重新生成相同的模型、输入和上游梯度。
    torch.manual_seed(90)
    config = small_config()
    # 只取两个模型第一个 Block 的注意力层，排除词向量、前馈网络等其他计算。
    # double() 把浮点参数转成 64 位，减小舍入误差。original 使用 PyTorch 自带的实现。
    original = StoryTransformer(config).double().blocks[0].attention
    # model_class 由调用方传入，这里是 reference_solution.py 的 TinyTransformer。
    candidate = model_class(config).double().blocks[0].attention
    # 两个模型先后初始化，抽到的随机数会不同。按参数名复制数值后，双方使用
    # 同样的 Q/K/V 投影和输出投影，但各有独立参数，可以分别比较梯度。
    candidate.load_state_dict(original.state_dict())

    # 2. 模拟 2 篇故事、每篇 5 个位置、每个位置 12 维的输入。requires_grad=True
    #    让反向传播把损失对这些输入向量的梯度保存在 x.grad，方便核对。
    x = torch.randn(2, 5, config.d_model, dtype=torch.float64, requires_grad=True)
    # detach 切断和 x 的求导关系，clone 复制数据，requires_grad_() 开启梯度记录。
    # 这样 y 和 x 的数值相同，两条路径的梯度分别写到 y.grad 和 x.grad。
    y = x.detach().clone().requires_grad_()
    # 行是查询位置，列是被读取的位置。triu(1) 从主对角线上面一条斜线开始保留 True。
    # 例如行 2 只能读列 0、1、2，所以屏蔽列 3、4。
    causal = torch.ones(5, 5, dtype=torch.bool).triu(1)
    # 第一篇有 5 个真实位置，第二篇只有 3 个。这里直接模拟后两列是 PAD 的情况。
    padding = torch.tensor([[False, False, False, False, False], [False, False, False, True, True]])

    # 3. 自注意力从同一份输入生成 Q、K、V，所以 x 连传三次，三个投影各用各的权重。
    #    need_weights=False 表示不额外返回注意力权重。[0] 取返回元组里的输出向量，
    #    仍保留两篇故事。形状 (2,5,12) 的最后一轴是特征。
    expected = original(x, x, x, attn_mask=causal, key_padding_mask=padding, need_weights=False)[0]
    # 手写路径经 AttentionBase.forward 调用 project 和 attend，接收相同的两个掩码。
    actual = candidate(y, y, y, attn_mask=causal, key_padding_mask=padding, need_weights=False)[0]
    # 逐项核对输出。例如合并头时漏掉 transpose，形状可能没变，但数值通常会不同。
    torch.testing.assert_close(actual, expected, **TOLERANCE)

    # 4. 假设后续网络已经算出了损失对注意力输出的梯度。这里用同形状的随机数来模拟它。
    #    例如 upstream[0,2,3] 就是损失对第一篇第 3 个位置第 4 个输出分量的导数。
    upstream = torch.randn_like(expected)
    # 等价于先把 (expected * upstream).sum() 当作标量损失再反向传播。
    expected.backward(upstream)
    # 同一份 upstream 给每个输出分量相同的对照条件。若重新随机抽一次，就无法直接比较。
    actual.backward(upstream)
    # 先看前面网络会收到的输入梯度，形状都是 (2,5,12)。
    torch.testing.assert_close(y.grad, x.grad, **TOLERANCE)

    # 5. named_parameters() 逐个给出参数名和参数对象。这个字典按名字找参数，
    #    真正的梯度存放在对象的 .grad 上。
    expected_gradients = dict(original.named_parameters())
    # 逐项保存误差，方便分辨问题出在输入投影还是输出投影。
    parameter_errors = {}
    # 依次检查 in_proj_weight、in_proj_bias、out_proj.weight 和 out_proj.bias。
    # 第一项的 36 行包含 Q、K、V 三组投影，因此一次比较会覆盖三组。
    for name, value in candidate.named_parameters():
        # 按同名参数配对，不依赖两个模块的参数遍历顺序。
        reference = expected_gradients[name].grad
        # 断言检查每个元素是否通过，下一行只把最大的绝对误差写入报告。
        torch.testing.assert_close(value.grad, reference, **TOLERANCE)
        parameter_errors[name] = max_error(value.grad, reference)
    # 比较两组参数名，防止手写模块少了某项参数，循环却因为没遍历到它而通过。
    assert set(parameter_errors) == set(expected_gradients)
    # 报告沿用 logits_shape 字段名。这里记录的是注意力输出形状，尚未经过词表输出层。
    return {"logits_shape": list(actual.shape), "output_error": max_error(actual, expected),
            "input_gradient_error": max_error(y.grad, x.grad), "parameter_gradient_errors": parameter_errors,
            "tolerance": TOLERANCE}


def training_invariants(model_class):
    """验证样本约定，逐次只改变后文、PAD 或同批其他故事。"""
    # 1. 新建一个可复现的小模型。这次从故事 ID 开始，经过完整的两个 Block 和词表输出层。
    torch.manual_seed(91)
    config = small_config()
    model = model_class(config).double()
    # 用整数代替词，例如 4 表示 lily，5 表示 ran。BOS 标记开头，EOS 是要预测的结尾。
    # 特意让第二篇少一个词，检查对齐时是否在正确的一侧补了 PAD。
    stories = [torch.tensor([BOS, 4, 5, EOS]), torch.tensor([BOS, 6, EOS])]
    # collate 对每篇分别去掉末项得到输入、去掉首项得到目标，再在右侧补齐。
    inputs, targets = collate(stories)
    # 逐列看第一篇，输入 BOS 预测 4，输入 4 预测 5，输入 5 预测 EOS。
    # 第二篇输入 6 后要预测 EOS，最后一个 PAD 不需要预测。tolist() 便于直接对照手写结果。
    assert inputs.tolist() == [[BOS, 4, 5], [BOS, 6, PAD]]
    assert targets.tolist() == [[4, 5, EOS], [6, EOS, PAD]]
    # is 检查输入查表和输出打分是否用同一个参数对象。两个副本即使当前相等也可能各自更新。
    assert model.embedding.weight is model.head.weight

    # 2. eval() 切换为评估模式。no_grad() 让下面这些对照前向跳过梯度记录，以节省内存。
    model.eval()
    with torch.no_grad():
        # 先保留原始输入得到的分数，后面每次只改一件事，都和这一份比较。
        scores = model(inputs)
        # 两篇故事各有 3 个位置，每个位置给 11 个候选 Token 打分。PAD 位置也有输出。
        assert scores.shape == (2, 3, config.vocab_size)

        # 3. 检查因果限制。clone 确保原始 inputs 不变，只改第一篇位置 2 的词。
        future = inputs.clone()
        future[0, 2] = 7
        # [0, :2] 选第一篇的位置 0、1，保留全部 11 个分数。它们看不到位置 2，
        # 所以应该与原来一致。位置 2 可以读取自己，不能要求它也保持不变。
        causal_error = max_error(scores[0, :2], model(future)[0, :2])
        torch.testing.assert_close(scores[0, :2], model(future)[0, :2], **TOLERANCE)

        # 4. 检查不同故事之间是否隔离。只改第二篇位置 1 的词，重新计算整批。
        others = inputs.clone()
        others[1, 1] = 8
        other_scores = model(others)
        # 第一篇所有位置的分数都应不变。如果误把故事轴和位置轴合并，可能读到别篇的词。
        isolation_error = max_error(scores[0], other_scores[0])
        torch.testing.assert_close(scores[0], other_scores[0], **TOLERANCE)

        # 5. 检查补齐。ne(PAD) 逐格判断目标是否有效，得到一个 (2,3) 的布尔表。
        # 第一行有三个真，第二行有两个真，一共 5 个参与损失的目标。
        valid = targets.ne(PAD)
        # F.pad 的 (0,2) 表示最后一轴左边补 0 个、右边补 2 个。输入和目标都从 3 列变 5 列。
        padded_inputs = F.pad(inputs, (0, 2), value=PAD)
        padded_targets = F.pad(targets, (0, 2), value=PAD)
        # 再做一次前向，现在的分数表是 (2,5,11)。
        padded_scores = model(padded_inputs)
        # 布尔索引按原顺序取出有效行。两份分数表都只留下 (5,11)，逐个比较。
        # 这里验证多补右侧 PAD 对有效预测的影响。右侧位置也会被因果掩码挡住。
        padding_error = max_error(padded_scores[padded_targets.ne(PAD)], scores[valid])
        torch.testing.assert_close(padded_scores[padded_targets.ne(PAD)], scores[valid], **TOLERANCE)

        # 6. 用两种办法算同一个平均交叉熵。第一种先挑出 5 行词表分数及 5 个正确 ID。
        loss = F.cross_entropy(scores[valid], targets[valid])
        # 第二种保留全部 10 行。flatten(0,1) 把故事轴和位置轴合成一轴，得到 (10,11)，
        # 目标也按相同顺序展成 (10,)。ignore_index=PAD 让 5 个填充目标不计入总和和分母。
        ignored_pad_loss = F.cross_entropy(
            padded_scores.flatten(0, 1), padded_targets.flatten(), ignore_index=PAD
        )
        # 若把 PAD 也算进分母，即使有效位置的分数没变，两次平均损失也会不同。
        torch.testing.assert_close(ignored_pad_loss, loss, **TOLERANCE)

    # 7. 切回训练模式。此处已经退出 no_grad，下面重新做的前向能建立求导所需的计算图。
    model.train()
    # 取出第一层的投影权重 (36,12)。weight 指向训练时实际更新的参数。
    weight = model.blocks[0].attention.in_proj_weight
    # 更新前复制一份独立数值。如果只写 before = weight，更新后两者会指向同一份新数据。
    before = weight.detach().clone()
    # 把全部可训练参数交给 AdamW，设定学习率。然后清掉之前可能留下的梯度。
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    optimizer.zero_grad(set_to_none=True)
    # 对原始两篇故事重新做前向，把 (2,3,11) 展成 (6,11)，跳过一个 PAD 目标。
    train_loss = F.cross_entropy(model(inputs).flatten(0, 1), targets.flatten(), ignore_index=PAD)
    # 对平均损失求导，把各参数的梯度写到 .grad。此时参数值尚未改变。
    train_loss.backward()
    # 优化器根据梯度和自身的更新规则修改参数。
    optimizer.step()
    # 只要至少有一项改变，最大绝对差就大于 0。这里只检查确实发生了变化，
    # 梯度是否正确由前面的 attention_equivalence 另行检查。
    change = max_error(weight, before)
    assert change > 0
    # 把数据对齐、有效目标计数、各组误差和权重变化汇总，供 run_checks 写入结果。
    return {"shift_checked": True, "valid_targets": valid.sum().item(), "causal_error": causal_error,
            "padding_error": padding_error, "batch_isolation_error": isolation_error,
            "loss_padding_error": max_error(loss, ignored_pad_loss), "attention_parameter_change": change}


# 装饰器让整个缓存检查都在不记录梯度的情况下执行，适用于只比较预测结果的场景。
@torch.no_grad()
def cache_parity(model_class):
    """对同一串输入逐轮检查全部词表分数、位置索引、缓存增长和结束原因。"""
    # 1. 固定模型，先算一份每轮都重算完整前文的答案。两种路径都使用下面这一个模型。
    torch.manual_seed(92)
    config = small_config()
    model = model_class(config).double().eval()
    # 第一轮输入 BOS、lily、ran，外层方括号保留故事轴，因此形状为 (1,3)。
    prefix = torch.tensor([[BOS, 4, 5]])
    # 事先指定后续输入，避免因为某一轮选词不同，下一轮已经在比较两段不同的故事。
    next_ids = [6, 4, 7, 8, 5]
    # 列表第 0 项保存长度 3 的提示词。每轮在上一项末尾接一个词，直到长度 8。
    full_prefixes = [prefix]
    for token in next_ids:
        # [-1] 取上一轮的完整前缀。[[token]] 形状为 (1,1)，dim=1 沿位置轴拼接。
        # 第一次拼接得到 [[BOS,4,5,6]]，旧列表项仍保留原先的三个位置。
        full_prefixes.append(torch.cat((full_prefixes[-1], torch.tensor([[token]])), dim=1))
    # 对长度 3、4、5、6、7、8 的每个前缀都调用普通 forward，保存各位置的词表分数。
    expected = [model(full) for full in full_prefixes]
    # 2. 下面记录缓存路径实际查过的位置编号，以便发现每轮又从位置 0 开始的错误。
    positions = []

    def record_positions(_layer, args):
        """位置表的第一个参数是本轮真实读取的位置编号。"""
        # 这个函数会在位置查表之前被自动调用。_layer 是位置表模块，args 是输入参数元组。
        # args[0] 就是传给位置表的编号张量。转成列表后保存，例如首次 [0,1,2]，下次 [3]。
        positions.append(args[0].tolist())

    # 把上面的记录函数挂在位置表上。完整重算已经结束，因而这份记录只包含缓存路径。
    hook = model.positions.register_forward_pre_hook(record_positions)
    # 初始没有缓存，两个列表分别记录每轮的最大分数误差和处理后的总长度。
    cache, errors, lengths = None, [], []
    # try 和 finally 配对，保证即使断言失败，也能移除记录函数。
    try:
        # 3. index 是轮次下标，full 始终是这一轮完整的故事，作为对照。
        for index, full in enumerate(full_prefixes):
            # 若有历史，就把每一层的 K 和 V 克隆一份。这样即使原张量被意外改写，
            # 后面仍然可以用计算前的值来检查。首次没有历史，不需要快照。
            snapshot = None if cache is None else [(k.clone(), v.clone()) for k, v in cache]
            # 第一次传全部三个位置，以后只传最后一个。[:, -1:] 保留形状 (1,1)，
            # 若用 [:, -1]，位置轴会消失，变成 (1,)。
            new_ids = full if cache is None else full[:, -1:]
            # scores 只包含这轮输入的输出，newer 包含每一层从开头到现在的全部 K/V。
            scores, newer = model.forward_cached(new_ids, cache)
            # 首次对照全部三行分数 (1,3,11)，之后只取整段重算的最后一行 (1,1,11)。
            target = expected[index] if cache is None else expected[index][:, -1:]
            # 检查词表中全部 11 个分数。只看最高分对应的词会漏掉其他分数的错误。
            torch.testing.assert_close(scores, target, **TOLERANCE)
            # 每一轮留下一个最大绝对误差，便于定位从哪一轮开始出现偏差。
            errors.append(max_error(scores, target))

            # 4. 用完整前缀的长度计算预期形状，独立于被检查的缓存。
            length = full.shape[1]
            # 每个 K 和 V 应为 (1,3,当前总长度,4)。// 表示整数除法，每头 12 // 3 = 4 维。
            shape = (1, config.n_heads, length, config.d_model // config.n_heads)
            # 外层每个 Block 一项，内层恰好两个张量，依次为 K 和 V。
            assert len(newer) == config.n_layers
            for layer, pair in enumerate(newer):
                assert len(pair) == 2
                # i=0 检查 K，i=1 检查 V。两者都要检查头数、位置数和每头维度。
                for i, tensor in enumerate(pair):
                    assert tensor.shape == shape
                    # 从第二轮开始，对旧位置做两次独立检查，两个容差都为 0，要求数值完全相等。
                    if snapshot is not None:
                        previous = snapshot[layer][i]
                        # 传入的旧缓存应与调用前的快照相同，防止在原张量上直接改写。
                        torch.testing.assert_close(cache[layer][i], previous, rtol=0, atol=0)
                        # 新缓存略去末尾新增的一个位置后，也必须完整保留历史。
                        # [:, :, :-1] 在位置轴切片，最后的特征轴默认保留。
                        torch.testing.assert_close(tensor[:, :, :-1], previous, rtol=0, atol=0)
            # 本轮所有层都通过检查后，下一轮才使用新缓存。
            cache = newer
            lengths.append(length)
    finally:
        # 后面还有生成实验，先取消位置记录，防止把它们的编号混入这次检查。
        hook.remove()
    # 首次连续查三个位置，随后每轮只查一个。期望 [[0,1,2],[3],[4],[5],[6],[7]]。
    assert positions == [list(range(prefix.shape[1]))] + [[i] for i in range(prefix.shape[1], config.context)]

    # 5. 列表下标就是 Token ID，例如 vocabulary[4] 是 lily。
    vocabulary = ["<pad>", "<bos>", "<eos>", "<unk>", "lily", "ran", "tom", "said", "hi", ".", ","]
    # 先按正常的选词方式续写。列表推导依次运行不用缓存和使用缓存两种方式，
    # 提示词、随机种子和最多新增 3 个 Token 的限制都相同。
    normal = [
        generate_story(model, "lily ran", vocabulary, count=3, seed=90, use_cache=mode)
        for mode in (False, True)
    ]
    # 检查选出的 ID 序列和停止原因。模型尚未训练，这里关注两条路径能否一致。
    assert normal[0]["generated_ids"] == normal[1]["generated_ids"]
    assert normal[0]["stop_reason"] == normal[1]["stop_reason"]

    def force_choice(_module, _inputs, output):
        """产生唯一的最高分。强制 EOS 或普通词以独立于模型预测质量。"""
        # 6. 正常选词不一定遇到 EOS。为单独检查停止逻辑，用输出层钩子临时替换分数。
        # zeros_like 创建形状相同的全零分数表，保留故事轴、位置轴和词表轴。
        forced = torch.zeros_like(output)
        # selected 由下方循环给定。... 保留前面所有轴，把每个位置的指定词分数设为 10。
        # 返回的分数只用于这次选词，模型的输出层参数保持不变。
        forced[..., selected] = 10
        return forced

    # 每个元组依次给出预期停止原因、提示词、生成上限、强制选的 ID、预期新增数量。
    stops = {}
    for reason, prompt, n, selected, expected_count in (
        # 第一次就选中 EOS。生成记录包含这个结束标记，因此数量为 1。
        ("eos", "lily", 5, EOS, 1),
        # 持续选普通词 lily，选满两个就因数量限制停止。
        ("max_new_tokens", "lily", 2, 4, 2),
        # 7 次 lily 加上 BOS 占满 8 个输入位置。最后一个位置仍能预测一次，
        # 但再把选出的词喂回模型就需要第 9 个位置，因此只能新增一个词。
        ("context_limit", "lily " * (config.context - 1), 5, 4, 1),
    ):
        # 注册在词表输出层运行之后的钩子。每次输出分数时，force_choice 都会替换它。
        handle = model.head.register_forward_hook(force_choice)
        try:
            # 两种路径都要正确停止。temperature=0 表示直接取最高分，保证选中 selected。
            for mode in (False, True):
                result = generate_story(model, prompt, vocabulary, count=n, temperature=0, use_cache=mode)
                # 除了核对停止原因，还逐个检查选出的 ID 和总数。列表乘整数表示重复该列表。
                assert result["stop_reason"] == reason
                assert result["generated_ids"] == [selected] * expected_count
        finally:
            # 每组结束都移除钩子，避免干扰后面的实验。
            handle.remove()
        # 用停止原因作键，保存已经核对过的新增数量。
        stops[reason] = expected_count
    # 返回查表位置、缓存长度、各轮误差和两种生成检查的结果。
    return {"positions": positions, "cache_lengths": lengths, "logit_errors": errors,
            "normal_generated_ids": normal[0]["generated_ids"], "forced_stop_counts": stops,
            "tolerance": TOLERANCE}


def run_checks(model_class):
    """运行三组检查，返回可写入 JSON 的结果。"""
    # 把同一个模型类交给三组检查。任一断言失败都会中断，全部通过才返回这个字典。
    return {"attention": attention_equivalence(model_class),
            "training": training_invariants(model_class), "cache": cache_parity(model_class)}

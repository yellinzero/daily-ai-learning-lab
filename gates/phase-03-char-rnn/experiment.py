"""已提供的实验设施：数据准备、固定评估窗口、四组调度、记录与绘图。"""

import argparse
import hashlib
import json
import math
import time
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

import matplotlib

# 使用只保存图片的绘图方式，运行训练时不弹出图形窗口。
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.nn import functional as F

import challenge as core

# __file__ 是本文件的路径；所有默认数据、结果路径都以本文件所在目录为起点。
ROOT = Path(__file__).resolve().parent
DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def get_config():
    """运行时读取本地配置；未复制示例时给出准备提示。"""
    try:
        from config import get_config as read_config
    except ModuleNotFoundError as error:
        if error.name != "config":
            raise
        raise SystemExit("请先将同目录的 config_example.py 复制为 config.py，再运行练习。") from None
    return read_config()


def save_json(path, value):
    """将字典或列表 value 保存到 path，供查看结果及之后加载模型使用。"""
    # 把结果字典写成可直接阅读的文本文件，后面绘图或加载模型时再读回来。
    # allow_nan=False 会在结果出现无效数值时抛错，避免悄悄保存错误结果。
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def prepare(path):
    """下载一次；不覆盖已有语料。"""
    if not path.exists():
        # 下载的是文件字节；with 语句结束后会自动关闭网络连接。
        with urlopen(DATA_URL, timeout=30) as response:
            content = response.read()
        # 确认内容能被当作 UTF-8 文本读取，再将原始字节写入文件。
        content.decode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    print("语料：", path)


def load_data(path, config=None):
    """读取文本，划分训练/验证/测试三份，再给每个字符换成数字编号。

    返回：三份编号数据、字符到编号的字典、编号到字符的列表、数据说明。
    """
    config = get_config() if config is None else config
    # 读取文件的原始字节，再按 UTF-8 转成 Python 字符串。
    raw = path.read_bytes()
    text = raw.decode("utf-8")

    # 按配置的占比切分全文；默认前 80% 训练、接下来 10% 验证、最后 10% 测试。
    a = int(len(text) * config["train_fraction"])
    b = int(len(text) * (config["train_fraction"] + config["val_fraction"]))
    parts = {
        "train": text[:a],
        "val": text[a:b],
        "test": text[b:],
    }

    # 评估输入 T 个字符，需要连续 T+1 个字符，最后一个用作下一字符的答案。
    required = config["eval_T"] + 1
    if min(map(len, parts.values())) < required:
        raise ValueError(f"每个集合至少需要 {required} 个字符，才能构造长度 {config['eval_T']} 的评估窗口。")
    if len(parts["train"]) <= max(group["T"] for group in config["groups"]):
        raise ValueError("训练文本至少需要比最长训练窗口多一个字符。")

    # 本练习使用字符级词表，每个字符（含空格、标点、换行）对应一个 ID。
    # 只收集训练文本中的字符：set 去重，sorted 固定顺序，便于稳定编号。
    # 不学习 BPE 等子词合并规则，把重点放在 RNN、LSTM 的训练与生成上。
    # itos 保存“编号对应什么字符”。例如 itos[1] 是 e，就表示编号 1 对应 e。
    # 0 留给词表中没有的字符，解码时用 � 显示它。
    itos = ["�"] + sorted(set(parts["train"]))

    # 反过来记录“字符对应什么编号”。例如 itos[1] 是 e，这里就得到 stoi["e"]=1。
    # enumerate 每次给出一个位置 i 和该位置的字符 ch。
    # 跳过下标 0 的显示占位符，改用专门的键 <UNK> 表示未知字符。
    stoi = {ch: i for i, ch in enumerate(itos) if i != 0}
    stoi["<UNK>"] = 0

    # 对三份文本分别调用你编写的 encode，例如 hello → [1,2,3,3,4]。
    # 再把编号列表转成 PyTorch 能处理的整数数组（Tensor），分别放进 ids 字典。
    # 例如 ids["train"] 保存训练文本的全部编号；三份文本使用同一套编号规则。
    ids = {name: torch.tensor(core.encode(part, stoi), dtype=torch.long)
           for name, part in parts.items()}

    # 保存实验记录：数据来源、文件指纹（用于核对是否同一份文件）、
    # 各集合在全文中的起止位置、字符数，以及本次使用的词表。
    metadata = {
        "source": DATA_URL,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "split_offsets": [0, a, b, len(text)],
        "split_lengths": {k: len(v) for k, v in parts.items()},
        "stoi": stoi,
        "itos": itos,
        "unk_id": 0,
    }
    return ids, stoi, itos, metadata


def fixed_windows(ids, seed, count=32, T=128):
    """从文本编号中抽取若干段连续文字，作为各组共用的验证或测试题。

    返回 ((X,Y), 起点列表)：X 是输入，Y 是每个位置的正确下一字符。
    """
    # ids 是按原文顺序排好的一串字符编号；每次取出的连续片段叫一个窗口。
    # 默认抽取 32 个窗口，每个输入有 128 个字符。
    # 随机起点取值为 0 到 len(ids)-T-1，保证每个窗口能取到 T+1 个字符。
    # (count,) 表示生成 count 个起点；固定 seed，让各组评估使用相同的窗口。
    starts = torch.randint(len(ids) - T, (count,), generator=torch.Generator().manual_seed(seed))

    # starts.tolist() 将起点转成 Python 列表；对每个起点 s，取连续 T 个 ID。
    # 把每段编号作为一行排在一起：默认得到 32 行、每行 128 个编号。
    # torch.stack 完成这个组合，X 的 shape 是 (count, T)。
    X = torch.stack([ids[s:s + T] for s in starts.tolist()])

    # 目标比输入晚一个字符：例如 X 对应 hell，Y 就对应 ello。
    # Y 同样取 T 个 ID，shape 也是 (count, T)。
    Y = torch.stack([ids[s + 1:s + T + 1] for s in starts.tolist()])

    # 返回输入、目标和窗口起点，供评估与保存记录使用。
    # 接收方式：(X, Y), starts = fixed_windows(ids, seed=43)
    return (X, Y), starts.tolist()


def evaluate(model, windows, device, batch_size=16):
    """检查模型预测得怎么样，返回平均 loss；这里不会更新模型参数。

    windows 中有两份数据：windows[0] 是要读的文本，windows[1] 是正确答案。
    每份数据都是一张数字表，一行代表一个文本片段，每个数字代表一个字符。
    例如一行输入对应 hell，同一行答案就对应 ello。
    device 指定在 CPU 还是 GPU 上计算。
    """
    # 有些网络层在训练和评估时的行为不同，需要用 eval() 切到评估模式。
    # 本练习的层没有这种差别，这里保留通用写法，结束后恢复调用前的模式。
    previous = model.training
    model.eval()
    # total 累加每个字符位置的预测误差；count 统计一共预测了多少个位置。
    total, count = 0., 0
    # 这里只检查预测，不用误差来更新参数，因此不保存后面求梯度所需的计算记录。
    with torch.no_grad():
        # 按 batch_size 条文本分批检查，不切开每条文本内部的字符。
        # zip 同时取出本批输入和它们对应的答案。
        for X, Y in zip(windows[0].split(batch_size), windows[1].split(batch_size)):
            # 把本批输入交给模型，得到每个位置对下一字符的打分 logits。
            # to(device) 让数据和模型在同一个计算设备上；两个 _ 表示暂时不用的返回值。
            logits, _, _ = model(X.to(device))
            # 例如 16 条文本、每条 128 个位置，共要检查 16*128=2048 次预测。
            # reshape 将打分整理成“一行一次预测”，答案也按同样顺序排成一列。
            # logits.shape[-1] 是词表大小，即每次预测有多少个候选字符；-1 让程序推算行数。
            # 为求全部预测的平均交叉熵，先用 sum 累加这批每个位置的误差，末尾再除以总题数。
            # 返回的总误差还是单值 Tensor；item() 将 tensor(12.5) 取成普通数字 12.5，方便累计。
            total += F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                     Y.to(device).reshape(-1), reduction="sum").item()
            # Y 每个数字是一道预测题的答案；numel() 数出本批有多少道题，例如 2048。
            count += Y.numel()
    model.train(previous)
    # 所有题的误差总和 / 总题数，得到这次评估的平均 loss。
    # 这样即使最后一批不足 16 条，每个字符位置在平均值中仍占同样的份量。
    return total / count


def samples(model, stoi, itos, config):
    """按配置的开头、长度、温度和种子生成样例，连同这些设置一起返回。"""
    return [
        {
            "seed": seed,
            "prefix": config["generation_prefix"],
            "new_chars": config["new_chars"],
            "temperature": config["temperature"],
            "text": core.generate(
                model, config["generation_prefix"], config["new_chars"], stoi, itos,
                seed, temperature=config["temperature"],
            ),
        }
        for seed in config["generation_seeds"]
    ]


def check_data():
    """用 hello 检查学习者实现的编码、解码及输入/目标切片是否正确。"""
    # 手工准备一个很小的词表，方便直接核对每个字符及其编号。
    stoi = {"<UNK>": 0, "h": 1, "e": 2, "l": 3, "o": 4}
    itos = ["�", "h", "e", "l", "o"]
    ids = torch.tensor(core.encode("hello", stoi), dtype=torch.long)
    # assert 表示“必须满足这个条件”，否则抛错；这里分别检查往返转换和未知字符。
    assert core.decode(ids.tolist(), itos) == "hello"
    assert core.encode("?", stoi) == [0]
    X, Y = core.get_batch(ids, 2, 4, generator=torch.Generator().manual_seed(42), device="cpu")
    # hello 只有 5 个字符，长度 4 的窗口只能从 0 开始，两个样本都会是 hell → ello。
    assert X.shape == Y.shape == (2, 4)
    assert X.dtype == Y.dtype == torch.long
    assert core.decode(X[0].tolist(), itos) == "hell"
    assert core.decode(Y[0].tolist(), itos) == "ello"
    print("Task 1 通过：", X.tolist(), Y.tolist(), "→ hell / ello")


def check_model(kind, ids, vocab_size, device, config):
    """为指定模型检查 shape、参数量及固定小批量的学习能力，不保存这份模型。"""
    # 固定初始化；cls 是选中的模型类，下一行调用它来创建模型。
    torch.manual_seed(config["seed"])
    cls = core.RNNLM if kind == "rnn" else core.LSTMLM
    model = cls(vocab_size, config["D"], config["H"]).to(device)
    # 在调用模型前，先记录参数中一共有多少个数字。
    # 下面让它读两种长度的文本后会再数一次：读得更长应复用参数，不应增加参数。
    count = sum(p.numel() for p in model.parameters())
    # 分别让模型读 4 个字符和 8 个字符，确认它能处理不同长度的输入。
    # 每次都给两条输入：输出应有两行、每个位置给出 vocab_size 个字符分数。
    for T in (4, 8):
        # 用两条全为编号 0 的假输入检查尺寸；这里不训练，也不检查文字内容。
        # T=4 时 X 是 2 行 4 列，T=8 时是 2 行 8 列。
        X = torch.zeros(2, T, dtype=torch.long, device=device)
        logits, state, trace = model(X, retain_states=True)
        # 每条输入的每个位置，都应得到一组候选字符分数。
        assert logits.shape == (2, T, vocab_size)
        # state 存最后一步的记忆：RNN 返回 (h,) 一份，LSTM 返回 (h,c) 两份。
        # 这里的 1、2 是状态的份数，不是网络层数或每份状态中的数字个数。
        assert len(state) == (1 if kind == "rnn" else 2)
        # 每份记忆都给两条输入各留一行，每行长度使用本次配置的 H。
        # all(...) 要求 state 中的每一份记忆都满足这个尺寸。
        assert all(s.shape == (2, config["H"]) for s in state)
        # trace 保存每个位置的记忆，供之后观察梯度；读 T 个字符就应有 T 份记录。
        assert len(trace) == T
    # 对比调用前后的参数数量，检查是否在 forward 中意外创建了新的模型参数。
    # 注意这里没有更新参数；本段只检查输出尺寸、状态数量和参数数量。
    assert count == sum(p.numel() for p in model.parameters())
    # 接着只抽两条真实文本，反复训练这两条，检查模型能否学会降低它们的误差。
    # before 记录训练前的 loss，after 记录训练 100 次后的 loss；这份模型只用于排错。
    X, Y = core.get_batch(ids, 2, 8, generator=torch.Generator().manual_seed(config["seed"]), device=device)
    with torch.no_grad():
        logits, _, _ = model(X)
        before = F.cross_entropy(logits.reshape(-1, vocab_size), Y.reshape(-1)).item()
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    for _ in range(100):
        loss, norm = core.train_step(model, X, Y, optimizer, clip=config["clip"])
        # isfinite 排除 NaN、正无穷和负无穷，及早发现数值问题。
        assert math.isfinite(loss) and math.isfinite(norm)
    with torch.no_grad():
        logits, _, _ = model(X)
        after = F.cross_entropy(logits.reshape(-1, vocab_size), Y.reshape(-1)).item()
    assert after < before, "固定小批量 loss 未下降，请检查实现。"
    print(f"{kind}: 参数量={count}, 固定小批量 loss {before:.4f} → {after:.4f}")
    print("这份调试模型会被丢弃；正式实验会重新初始化。")


def synchronize(device):
    """等待 GPU 完成已提交的运算，保证计时包含实际计算时间；CPU 无需处理。"""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def run(args):
    """按命令行配置运行四组实验，保存模型、指标、样例和曲线；无返回值。"""
    settings = args.config
    ids, stoi, itos, metadata = load_data(args.data, settings)
    # 评估窗口只抽一次，各组共用；验证选模型，测试评估最终结果。
    val, val_starts = fixed_windows(ids["val"], settings["val_seed"], settings["eval_count"], settings["eval_T"])
    test, test_starts = fixed_windows(ids["test"], settings["test_seed"], settings["eval_count"], settings["eval_T"])
    groups = [dict(group, steps=group["steps"] // args.divisor)
              for group in settings["groups"] if group["group"] in args.groups]
    if any(group["steps"] < 1 for group in groups):
        raise ValueError("缩减后训练步数不足 1，请减小 --divisor 或增加配置中的 steps")
    budgets = {settings["B"] * group["T"] * group["steps"] for group in groups}
    if len(budgets) > 1:
        print("提示：各组目标字符总数不同，比较结果时请在报告中说明。")
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / "experiment_config.json", {**settings, "groups": groups, "divisor": args.divisor})
    save_json(args.output / "data.json", metadata)
    save_json(args.output / "eval_windows.json", {
        "T": settings["eval_T"], "val_starts": val_starts, "test_starts": test_starts,
    })
    summaries = []
    for group in groups:
        label, kind, T, steps = (group[key] for key in ("group", "model", "T", "steps"))
        # 各组重新初始化，尺寸、优化器和数据抽样都使用同一份配置。
        torch.manual_seed(settings["seed"])
        cls = core.RNNLM if kind == "rnn" else core.LSTMLM
        model = cls(len(itos), settings["D"], settings["H"]).to(args.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"])
        generator = torch.Generator().manual_seed(settings["seed"])
        directory = args.output / label
        directory.mkdir()
        # 保存实际生效的设置；交互入口据此恢复模型，不依赖以后修改过的 config.py。
        config = {
            **{key: value for key, value in settings.items() if key != "groups"},
            **group,
            "device": args.device,
            "optimizer": "Adam",
            "torch_version": torch.__version__,
            "parameter_count": sum(p.numel() for p in model.parameters()),
        }
        save_json(directory / "config.json", config)
        save_json(directory / "generated_before.json", samples(model, stoi, itos, config))
        # 达到配置的目标字符间隔后，在第一个完整训练步验证；末步也检查。
        next_eval_targets = config["eval_every_targets"]
        # 每一步随机抽到的文本不同，单步 loss 会有起伏，不能只凭某一步判断学习效果。
        # running 收集两次验证之间的训练 loss，算出平均值后用于画训练曲线、观察误差是否下降。
        running = []
        # best 记录见过的最低验证 loss。先设成无限大，让第一次验证自然成为当前最佳。
        best, best_targets = math.inf, 0
        synchronize(args.device)
        start = time.perf_counter()
        model.train()
        with (directory / "metrics.jsonl").open("w", encoding="utf-8") as stream:
            for step in range(1, steps + 1):
                # 随机抽取训练窗口；train_step 由学习者实现，负责本次参数更新。
                X, Y = core.get_batch(ids["train"], config["B"], T, generator=generator, device=args.device)
                loss, norm = core.train_step(model, X, Y, optimizer, clip=config["clip"])
                if not (math.isfinite(loss) and math.isfinite(norm)):
                    raise ValueError(f"{label} 第 {step} 步出现非有限指标")
                running.append(loss)
                # 累计目标字符数 = 更新次数 * batch 大小 * 窗口长度。
                row = {
                    "step": step,
                    "targets": step * config["B"] * T,
                    "train_loss": loss,
                    "grad_before_clip": norm,
                }
                # 累计字符数达到下一个验证点，或已经完成本组训练时，检查学习效果。
                if row["targets"] >= next_eval_targets or step == steps:
                    next_eval_targets = (row["targets"] // config["eval_every_targets"] + 1) * config["eval_every_targets"]
                    # 用最近这段训练的平均 loss 代表当前训练表现，与验证 loss 一起保存。
                    row["train_mean_loss"] = sum(running) / len(running)
                    row["val_loss"] = evaluate(model, val, args.device, config["eval_batch_size"])
                    # 这一段已统计完，清空列表，下一次只统计接下来新发生的训练。
                    running.clear()
                    if row["val_loss"] < best:
                        best, best_targets = row["val_loss"], row["targets"]
                        # 验证误差比之前更低，就把这版参数存为 best.pt，替换之前的最佳版本。
                        # state_dict() 取出模型当前的全部参数；它不会改变正在训练的模型。
                        torch.save(model.state_dict(), directory / "best.pt")
                    print(label, step, "val_loss=", round(row["val_loss"], 4), flush=True)
                # 保存每步结果，之后直接读取这个文件画曲线，不必重新训练。
                # JSONL 每行是一条独立记录；flush 将当前记录及时写出。
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
        synchronize(args.device)
        elapsed = time.perf_counter() - start
        # 训练结束后，把模型恢复成验证表现最好的那一版，再做测试和生成。
        # 训练期间验证变差并不会立刻回退参数；只有到了这里才加载保存的 best.pt。
        model.load_state_dict(torch.load(directory / "best.pt", map_location=args.device, weights_only=True))
        # 将本组的设置和最终成绩放进一份结果字典；**config 表示把配置中的各项也放进来。
        # 测试成绩只用来报告本组最终表现，这里的程序不会根据它继续训练或改配置。
        summary = {
            **config,
            "best_val_loss": best,
            "best_targets": best_targets,
            "test_loss": evaluate(model, test, args.device, config["eval_batch_size"]),
            "training_seconds": elapsed,
        }
        save_json(directory / "summary.json", summary)
        save_json(directory / "generated_after.json", samples(model, stoi, itos, config))
        # 下面是本练习额外编写的诊断工具，不是正常训练或生成所必需的步骤。
        # 此时模型已经训练完；我们只观察最后位置的误差怎样传回较早的记忆状态。
        # 各组都用同样的前 diagnostic_count 条验证文本，只观察梯度，不更新参数。
        # 此处不放进 no_grad()，因为诊断本身需要计算梯度。
        count = config["diagnostic_count"]
        gradient = core.state_gradients(model, val[0][:count].to(args.device), val[1][:count].to(args.device))
        save_json(directory / "state_gradients.json", gradient)
        summaries.append(summary)
    # 四组都完成后，保存汇总并从原始记录绘图。
    save_json(args.output / "summary.json", summaries)
    plot(args.output)


def plot(directory):
    """完全从保存的原始记录重画，不需要重新训练。"""
    # 先准备三张图：预测误差、参数梯度、状态梯度。
    # 每次 subplots() 返回整张图 fig 和画线的区域 ax，保存在 figures 中。
    figures = [plt.subplots(figsize=(8, 5)) for _ in range(3)]
    # 从本次保存的配置读取组别和窗口，支持只跑一组后绘图，也支持旧实验。
    for group in sorted(directory.glob("[ABCD]")):
        if not (group / "config.json").is_file():
            continue
        config = json.loads((group / "config.json").read_text())
        label, kind, T = config["group"] , config["model"], config["T"]
        # 文件每行是一条 JSON，用 splitlines 拆行、loads 还原为字典，再收集到列表。
        rows = [json.loads(line) for line in (group / "metrics.jsonl").read_text().splitlines()]
        # 训练每步都有记录，验证仅在部分步骤发生，先筛选出有验证结果的行。
        evaluations = [r for r in rows if "val_loss" in r]
        name = f"{label} {kind.upper()} T={T}"
        # 在第一张图上画验证 loss：横坐标取训练过的字符数，纵坐标取对应的验证 loss。
        # figures[0][1] 取第一张图的画线区域；line, 保存这条线，下一行用它的颜色画训练曲线。
        line, = figures[0][1].plot([r["targets"] for r in evaluations], [r["val_loss"] for r in evaluations], label=name + " val")
        # 同一组的验证画实线，训练画同色虚线；横轴统一使用累计目标字符数。
        figures[0][1].plot([r["targets"] for r in evaluations], [r["train_mean_loss"] for r in evaluations],
                           linestyle="--", color=line.get_color(), label=name + " train")
        figures[1][1].plot([r["targets"] for r in rows], [r["grad_before_clip"] for r in rows], label=name)
        values = json.loads((group / "state_gradients.json").read_text())
        # RNN 只画 h，LSTM 同时画 h 和 c；距离 0 表示最后一个预测位置。
        for key in ("h", "c"):
            if key in values:
                # 对数坐标无法显示 0，只在绘图时设置下限，不修改原始梯度记录。
                figures[2][1].plot(values["distance"], [max(v, 1e-30) for v in values[key]], label=name + " " + key)
    labels = [("loss.png", "Target characters processed", "Mean cross-entropy"),
              ("parameter-gradients.png", "Target characters processed", "Parameter gradient norm before clipping"),
              ("state-gradients.png", "Steps before final prediction", "Mean per-sample state gradient L2 norm")]
    for (fig, ax), (filename, xlabel, ylabel) in zip(figures, labels):
        # 给三类图分别设置坐标名称、图例和保存文件名。
        ax.set(xlabel=xlabel, ylabel=ylabel)
        if filename == "state-gradients.png":
            ax.set_yscale("log")
        ax.set_title("Measured experiment data" + (" (display floor: 1e-30)" if filename == "state-gradients.png" else ""))
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(directory / filename, dpi=160)
        # 释放图形资源，避免多次重画时持续占用内存。
        plt.close(fig)


def main():
    """读取终端参数，并按 --stage 选择数据准备、实现检查、训练或重画曲线。"""
    # 读取你在终端指定的操作。例如命令带 --stage run，后面 args.stage 的值就是 "run"。
    parser = argparse.ArgumentParser(description="Phase 3 Gate 练习入口（运行 challenge.py 中的实现）")
    parser.add_argument("--stage", choices=["prepare", "data", "rnn", "lstm", "run", "plot"], default="data")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "input.txt")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], help="覆盖 config.py 的计算设备")
    parser.add_argument("--groups", nargs="+", choices=list("ABCD"), help="只运行指定组，例如 --groups C；默认运行四组")
    parser.add_argument("--divisor", type=int, choices=[1, 2, 4, 5, 10, 20, 25, 50, 100, 125, 250, 500], default=1,
                        help="将所选组的配置训练步数统一除以此数，用于快速检查流程")
    args = parser.parse_args()
    try:
        args.config = get_config()
    except (ValueError, TypeError, KeyError) as error:
        parser.error(f"config.py 配置错误：{error}")
    args.device = args.device or args.config["device"]
    args.config["device"] = args.device
    args.groups = args.groups or [group["group"] for group in args.config["groups"]]
    torch.set_num_threads(args.config["cpu_threads"])
    if args.stage == "prepare":
        prepare(args.data)
    elif args.stage == "data":
        check_data()
    elif args.stage == "plot":
        if args.output is None:
            parser.error("plot 需要 --output 指向已有实验目录")
        plot(args.output)
    elif args.stage in ("rnn", "lstm"):
        ids, _, itos, _ = load_data(args.data, args.config)
        check_model(args.stage, ids["train"], len(itos), args.device, args.config)
    else:
        # 未指定 --output 时，以当前时间命名本次实验目录，避免混合多次结果。
        if args.output is None:
            args.output = ROOT / "results" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        run(args)


if __name__ == "__main__":
    main()

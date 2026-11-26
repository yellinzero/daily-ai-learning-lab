"""TinyStories 完整训练：变长故事、双重注意力掩码、有效 Token 损失与模型选择。

在 lab 根目录运行：uv run --extra gate3 python days/day-083-transformer-training/train.py
默认使用 CPU，可显式选择本机其他设备，不调用外部训练服务。

学习主线是 run：准备数据和模型 → 训练前评估 → 重复更新 → 验证选模型 → 最终测试。
evaluate 只测量，statistical_baselines 提供简单对照，报告和生成用于观察结果。
"""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import platform
import time

import torch
from torch.nn import functional as F

from story_data import PAD, EOS, collate, load_data
from model import ModelConfig, StoryTransformer, generate


ROOT = Path(__file__).resolve().parent
# 提前固定提示词，训练结束后保留所有续写，避免只挑最好看的文字展示。
PROMPTS = ["once upon a time, there was a little girl named lily.",
           "one day, tom found a small dog.", "a little rabbit was hungry."]


def choose_device(requested):
    """只选择实际可用的本机设备；明确指定不可用设备时不静默切换。"""
    if requested == "auto":
        # CUDA 对应受支持的 NVIDIA GPU，MPS 对应受支持的 Apple GPU；均不可用时用 CPU。
        return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("本机 MPS 不可用")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("本机 CUDA 不可用")
    return requested


@torch.no_grad()
def evaluate(model, stories, batch_size, device):
    """评估一组不等长故事，返回损失、困惑度、预测准确率与有效目标总数。

    stories 是包含 BOS/正文/EOS 的整数张量列表，batch_size 决定一次处理多少篇。
    no_grad 不记录反向传播图；eval 设置评估模式。这两项用途不同，都不更新参数。
    """
    was_training = model.training
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    for start in range(0, len(stories), batch_size):
        x, y = collate(stories[start:start + batch_size])
        x, y = x.to(device), y.to(device)
        scores = model(x)
        # scores 为 (B,T,V)，V 是词表大小；reshape(-1,V) 把 B*T 个位置排成预测列表，
        # Y 同样展平为 B*T 项，保持每项分数和正确 ID 一一对应。
        # reduction='sum' 先累加有效目标损失，再统一除以总数；不平均各批的平均值，
        # 因为批次可能包含不同数量的有效目标。ignore_index 只排除目标为 PAD 的位置。
        loss_sum += F.cross_entropy(scores.reshape(-1, scores.shape[-1]), y.reshape(-1),
                                    ignore_index=PAD, reduction="sum").item()
        valid = y.ne(PAD)
        # argmax(-1) 在词表维选最高分；只在有效目标上判断这个 ID 是否猜对。
        correct += ((scores.argmax(-1) == y) & valid).sum().item()
        total += valid.sum().item()
    model.train(was_training)
    # 困惑度 = exp(平均交叉熵)，不是整篇故事的错误率；accuracy 也是逐 Token 的成绩。
    return {"loss": loss_sum / total, "perplexity": math.exp(loss_sum / total),
            "accuracy": correct / total, "targets": total, "stories": len(stories)}


def statistical_baselines(training, test, vocab_size):
    """检查 Transformer 是否比简单计数预测得更好，不训练另一套神经网络。

    unigram（词频统计）不看前文；bigram（相邻 Token 统计）只看前一个 Token。
    两者只从 training 计数，再预测 test 中同一批有效目标，返回与模型可比较的指标。
    输入故事尚未补 PAD，已含 BOS/EOS；目标 story[1:] 含 EOS、不含 BOS。
    """
    # 计数从 1 而不是 0 开始，称为“加 1 平滑”：没见过的词或组合也有非零概率，
    # 避免测试时给正确答案概率 0、计算 -log(0) 得到无穷大的损失。
    counts = torch.ones(vocab_size, dtype=torch.float64)
    # pairs[前一个ID, 下一个ID] 记录相邻组合，形状为 (V,V)。不是位置间的注意力矩阵。
    pairs = torch.ones((vocab_size, vocab_size), dtype=torch.float64)
    for story in training:
        # bincount 按 ID 累计次数，minlength 保证总有 V 项，包括尚未出现的 ID。
        counts += torch.bincount(story[1:], minlength=vocab_size)
        # 用 前ID*V+后ID 把二维坐标转成一维索引；每篇独立移位，不跨故事形成组合。
        ids = story[:-1] * vocab_size + story[1:]
        # 每篇只更新实际出现的组合，避免每次构造 4096×4096 计数矩阵。
        unique, count = ids.unique(return_counts=True)
        pairs.view(-1)[unique] += count.double()
    # 词频概率全表归一化；相邻概率逐行归一化，每行对应“已知前一个 Token”的条件。
    unigram = counts / counts.sum()
    bigram = pairs / pairs.sum(-1, keepdim=True)
    # 先每篇建立 X/Y，再拼接用于评分，不会把上一篇结尾和下一篇开头误配。
    x = torch.cat([s[:-1] for s in test])
    y = torch.cat([s[1:] for s in test])
    result = {}
    for name, probability, prediction in [
        ("unigram", unigram[y], torch.full_like(y, unigram.argmax().item())),
        ("bigram", bigram[x, y], bigram.argmax(-1)[x]),
    ]:
        # unigram[y] 取每个正确答案的概率；bigram[x,y] 再同时参考它前面的 Token。
        # 概率用于交叉熵，最高概率的 ID 用于准确率，两者不是同一种测量。
        loss = -probability.log().mean().item()
        result[name] = {"loss": loss, "perplexity": math.exp(loss),
                        "accuracy": prediction.eq(y).float().mean().item(), "targets": len(y)}
    return result


def collect_samples(model, vocabulary):
    """固定三个提示词、四种方法，逐一保存完整输出和停止原因，不挑选最佳样例。"""
    samples = []
    for prompt in PROMPTS:
        for method, temperature, top_k in [("greedy", 0, None), ("sample_T0.7", 0.7, None),
                                           ("sample_T1.0", 1.0, None), ("sample_T0.8_topk20", 0.8, 20)]:
            # 0 是本程序的贪心解码约定；其余设置做随机采样。一次最多选 100 个新 Token。
            # 所有设置共用训练选定的模型，差别来自选词方法，不会再更新参数。
            sample = generate(model, prompt, vocabulary, count=100, temperature=temperature,
                              top_k=top_k, seed=84)
            sample["method"] = method
            samples.append(sample)
    return samples


@torch.no_grad()
def inspect_example(model, story, vocabulary, device):
    """记录第一条验证故事的首词和 EOS 概率，把预测与实际训练目标联系起来。"""
    x, y = collate([story])
    # 只处理一篇故事，没有末尾 PAD；最后输入是正文末尾，最后正确目标正是 EOS。
    scores = model(x.to(device))[0].float().cpu()
    # 在词表维做 Softmax。这是预测下一个 Token 的概率，不是注意力读取权重。
    probabilities = scores.softmax(-1)
    return {"first_target": vocabulary[y[0, 0].item()],
            "first_target_probability": probabilities[0, y[0, 0]].item(),
            "eos_target_probability": probabilities[-1, EOS].item(),
            "input_length": x.shape[1]}


def save_json(path, value):
    """保存原始测量，正文和绘图程序读取这些数值，不手填训练成绩。"""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(args):
    """执行训练闭环；只用验证集选模型，确定后再测试，训练权重和数据均留在本机。"""
    if min(args.steps, args.eval_every, args.batch_size, args.lr, args.threads) <= 0:
        raise ValueError("训练数量、间隔、批量、学习率和线程数必须为正")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("输出目录非空，请指定新的 --output")
    args.output.mkdir(parents=True, exist_ok=True)
    # 固定参数初始化所用的种子；采样故事另外使用独立发生器，见下面的 random。
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = choose_device(args.device)
    if device == "mps":
        torch.mps.manual_seed(args.seed)
    data, vocabulary, metadata = load_data()
    # len(vocabulary) 决定词表参数表和输出分数的宽度；其余结构取 ModelConfig 默认值。
    config = ModelConfig(len(vocabulary))
    model = StoryTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    # 故事采样与模型初始化使用不同随机流，生成样例也不会消耗这份采样状态。
    random = torch.Generator().manual_seed(args.seed + 1)
    # 训练曲线只测固定 128 篇，验证曲线测全部验证故事；两组文本难度可能不同。
    probe = data["train"][:128]
    before = inspect_example(model, data["validation"][0], vocabulary, device)
    initial = evaluate(model, data["validation"], args.batch_size, device)
    # 初始模型只保存参数，不记录冗长的随机文本；在最终测试时恢复同一份初始状态。
    # state_dict 的张量会引用模型里的数值，所以 clone 独立复制，避免随训练一起变动。
    # detach 不再跟踪梯度，cpu 把副本放在 CPU，供训练后恢复同一组初始参数。
    initial_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    history, norm_sum, norm_max, tokens_seen, padding_seen = [], 0.0, 0.0, 0, 0
    best_loss, best_step = float("inf"), 0
    started = time.perf_counter()
    print(f"设备 {device}；参数 {sum(p.numel() for p in model.parameters()):,}；"
          f"训练故事 {len(data['train']):,}；初始验证损失 {initial['loss']:.4f}", flush=True)
    for step in range(args.steps + 1):
        # step 表示已完成的参数更新次数：0 时先评估随机模型，6000 时先评估再退出。
        # 因此 range(steps+1) 仍只执行 steps 次 optimizer.step()。
        if step % args.eval_every == 0 or step == args.steps:
            train_metric = evaluate(model, probe, args.batch_size, device)
            valid_metric = initial if step == 0 else evaluate(model, data["validation"], args.batch_size, device)
            history.append({"step": step, "train": train_metric, "validation": valid_metric})
            print(f"step {step:5d} | train {train_metric['loss']:.4f} | "
                  f"validation {valid_metric['loss']:.4f} | PPL {valid_metric['perplexity']:.2f}", flush=True)
            if valid_metric["loss"] < best_loss:
                # 选模型只看验证集，不看测试成绩或生成故事是否好看。
                best_loss, best_step = valid_metric["loss"], step
                # state_dict 保存参数数值，config 保存结构，vocabulary 保存 ID 的原含义。
                # 虽然也保存优化器，本入口尚未提供断点续训，文件未保存完整随机/采样进度。
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "config": asdict(config), "vocabulary": vocabulary, "step": step,
                            "data_manifest": metadata["source"]}, args.output / "best.pt")
        if step == args.steps:
            break
        model.train()
        # 在故事列表中有放回抽样：一篇故事可能多次入选，同一批也可能重复。
        # 因此 steps*batch_size 是抽取次数，不等于读过这么多篇不同故事。
        selected = torch.randint(len(data["train"]), (args.batch_size,), generator=random).tolist()
        x, y = collate([data["train"][i] for i in selected])
        valid_count = y.ne(PAD).sum().item()
        # 只统计真实目标（含 EOS）；PAD 数量另记，不当作模型学过的目标。
        tokens_seen += valid_count
        padding_seen += y.numel() - valid_count
        x, y = x.to(device), y.to(device)
        # 一次训练更新的五步：清旧梯度 → 前向 → 求损失 → 反向 → 优化器更新。
        # set_to_none=True 清除旧梯度值，不会清除或重置参数。
        optimizer.zero_grad(set_to_none=True)
        scores = model(x)
        # (B,T,V) → (B*T,V)，(B,T) → (B*T,)；-1 让 PyTorch 根据元素总数推算位置数。
        # 交叉熵内部计算 LogSoftmax，不需要先 scores.softmax()。
        # 默认 mean 只除以有效目标数，不把 PAD 当零损失后再除以 B*T。
        loss = F.cross_entropy(scores.reshape(-1, config.vocab_size), y.reshape(-1), ignore_index=PAD)
        # backward 计算参数的梯度，尚未修改参数；自注意力、前馈和共享词表都在回传路径中。
        loss.backward()
        # 总梯度范数超过 1 时按比例缩小；返回的 norm 是裁剪前的范数，用于记录是否发生大梯度。
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        norm_sum += norm.item()
        norm_max = max(norm_max, norm.item())
        # AdamW 使用梯度及自身累积的优化状态修改参数；权重衰减也在这一步生效。
        optimizer.step()
    elapsed = time.perf_counter() - started
    # 最后一步不一定是最佳模型：重新加载验证损失最低的一份，再测试和生成。
    # map_location='cpu' 先在 CPU 读取文件；load_state_dict 会复制到当前模型所在设备。
    saved = torch.load(args.output / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"])
    model.eval()
    final_example = inspect_example(model, data["validation"][0], vocabulary, device)
    # 测试集到这里才用于测量最终成绩，不参与前面的梯度更新或 best.pt 选择。
    final_test = evaluate(model, data["test"], args.batch_size, device)
    samples = collect_samples(model, vocabulary)
    # 复核保存后重载；允许浮点误差，不宣称跨设备逐位一致。
    reloaded = StoryTransformer(config).to(device)
    reloaded.load_state_dict(saved["model"])
    reloaded.eval()
    x, _ = collate(data["validation"][:2])
    with torch.no_grad():
        torch.testing.assert_close(model(x.to(device)), reloaded(x.to(device)))
    # 临时恢复同一份初始参数，补测训练前基准；不会覆盖磁盘上训练选定的 best.pt。
    # final_test 和 samples 已在恢复前算好，报告里不会误用这个随机模型替代训练后模型。
    model.load_state_dict(initial_state)
    initial_test = evaluate(model, data["test"], args.batch_size, device)
    # 以下只保存测量记录。JSON 供绘图/核对读取，Markdown 供直接阅读，都不参与更新。
    report = {"dataset": "TinyStories short-story subset", "config": asdict(config),
              "parameter_count": sum(p.numel() for p in model.parameters()), "data": metadata,
              "environment": {"torch": torch.__version__, "python": platform.python_version(),
                              "platform": platform.platform(), "device": device},
              "training": {"steps": args.steps, "batch_size": args.batch_size, "seed": args.seed,
                           "learning_rate": args.lr, "weight_decay": 0.01, "gradient_clip": 1.0,
                           "evaluation_interval": args.eval_every, "seconds": elapsed, "best_step": best_step,
                           "tokens_seen": tokens_seen, "ignored_padding_targets": padding_seen,
                           "gradient_norm_mean": norm_sum / args.steps, "gradient_norm_max": norm_max},
              "history": history, "test": {"initial": initial_test, "trained": final_test,
                **statistical_baselines(data["train"], data["test"], len(vocabulary))},
              "example": {"before": before, "after": final_example}, "checkpoint_reload_checked": True}
    save_json(args.output / "metrics.json", report)
    save_json(args.output / "samples.json", samples)
    lines = ["# 全部固定条件续写", "", "三个预先固定提示词，每种方法只生成一次；未筛选输出。", ""]
    for sample in samples:
        lines += [f"## {sample['method']} · {sample['prompt']}", "", "```text",
                  sample["prompt"] + " " + sample["continuation"], "```", "",
                  f"停止原因：{sample['stop_reason']}；实际新增 Token：{sample['generated_tokens']}。", ""]
    (args.output / "samples.md").write_text("\n".join(lines), encoding="utf-8")
    from analyze import make_report
    # analyze 会独立读取 best.pt 和刚写出的记录生成报告，不会启动第二轮训练。
    make_report(args.output)
    print(f"训练及周期评估 {elapsed:.1f} 秒，最佳 step {best_step}，"
          f"测试损失 {final_test['loss']:.4f}，PPL {final_test['perplexity']:.2f}", flush=True)
    print(f"结果解读与图表：{args.output / 'REPORT.md'}\n"
          f"可用浏览器打开：{args.output / 'REPORT.html'}", flush=True)


def main():
    """用少量命令行选项控制本机实验，默认完整训练 6,000 步。"""
    parser = argparse.ArgumentParser(description=__doc__)
    # 这些命令行参数控制实验条件；结构维度在 model.py 的 ModelConfig 中定义。
    parser.add_argument("--output", type=Path, default=ROOT / "results/local-tinystories")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=83)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="cpu")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

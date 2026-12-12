"""运行 Phase 4 Gate 的检查、实验、缓存计时和加载续写。"""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import runpy
import time

import torch
from torch.nn import functional as F

from benchmark import benchmark_cache, synchronize
from config_example import CONFIG
from framework import ModelConfig, PAD, choose_device, collate, evaluate, generate_story, load_data
from framework import prepare_data, tokenize


HERE = Path(__file__).resolve().parent
PROMPTS = ("once upon a time, there was a little girl named lily.", "one day, tom found a small dog.")


def write_json(path, value):
    """保存可读的实验记录。先写临时文件，完成后再替换原文件。"""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_config(quick):
    """读取可选的本地配置，快速模式缩小样本和训练轮数供流程检查。"""
    local = HERE / "config.py"
    config = runpy.run_path(str(local))["CONFIG"] if local.is_file() else CONFIG
    if quick:
        config = replace(config, train_stories=64, validation_stories=16, test_stories=16, epochs=1)
    if len(config.layers) != 2 or config.layers[0] == config.layers[1] or min(config.layers) < 1:
        raise ValueError("请给出两个不同的正 Block 数")
    counts = (config.train_stories, config.validation_stories, config.test_stories,
              config.epochs, config.batch_size, config.threads, config.generation_tokens)
    if min(counts) < 1 or config.vocab_limit <= 4 or config.learning_rate <= 0:
        raise ValueError("样本量、训练配置和生成量必须为正，词表要包含正文 Token")
    return config


def select_data(stories, config):
    """三个集合分别按原顺序取子集，保证输入长度适配当前模型。"""
    requested = {"train": config.train_stories, "validation": config.validation_stories,
                 "test": config.test_stories}
    data = {}
    for split, count in requested.items():
        # 每篇含 BOS 和 EOS，移位后输入有 len(story) - 1 个位置。
        data[split] = [story for story in stories[split] if len(story) - 1 <= config.context][:count]
        if len(data[split]) != count:
            raise ValueError(f"{split} 的合格故事不足，请检查样本数量和位置上限")
    return data


def train_group(model_class, layers, data, vocabulary, config, device):
    """单组训练。每轮读完选中的训练故事，按验证损失保存最佳权重。"""
    torch.manual_seed(config.seed)
    order_generator = torch.Generator().manual_seed(config.seed)
    structure = ModelConfig(len(vocabulary), context=config.context, d_model=config.d_model,
                            n_heads=config.n_heads, n_layers=layers, d_ff=config.d_ff)
    model = model_class(structure).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    history = []
    best, best_loss = None, float("inf")
    elapsed, targets, steps = 0.0, 0, 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        indices = torch.randperm(len(data["train"]), generator=order_generator).tolist()
        loss_sum, epoch_targets = 0.0, 0
        synchronize(device)
        started = time.perf_counter()
        for start in range(0, len(indices), config.batch_size):
            selected = [data["train"][i] for i in indices[start: start + config.batch_size]]
            x, y = collate(selected)
            target_count = sum(len(story) - 1 for story in selected)
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            scores = model(x)
            loss = F.cross_entropy(scores.flatten(0, 1), y.flatten(), ignore_index=PAD)
            loss.backward()
            optimizer.step()
            # 每批 loss 是有效目标的均值，先乘回目标数再累计一整轮。
            loss_sum += loss.detach().item() * target_count
            epoch_targets += target_count
            steps += 1
        synchronize(device)
        elapsed += time.perf_counter() - started
        targets += epoch_targets
        validation = evaluate(model, data["validation"], config.batch_size, device)
        if validation["loss"] < best_loss:
            best_loss = validation["loss"]
            best_epoch = epoch
            best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        history.append({"epoch": epoch, "step": steps, "training_targets": targets,
                        "train_loss": loss_sum / epoch_targets, "validation": validation})
        print(f"{layers} 个 Block，第 {epoch} 轮：训练目标 {targets:,}，"
              f"验证损失 {validation['loss']:.4f}", flush=True)

    if best is None:
        raise ValueError("验证损失无有效结果，请检查训练数据与学习率")
    model.load_state_dict(best)
    samples = [generate_story(model, prompt, vocabulary, count=config.generation_tokens, temperature=0)
               for prompt in PROMPTS]
    return {"config": asdict(structure), "parameter_count": sum(p.numel() for p in model.parameters()),
            "history": history, "steps": steps, "training_seconds": elapsed, "training_targets": targets,
            "best_epoch": best_epoch, "best_validation_loss": best_loss, "samples": samples}, best


def plot_curves(output, groups):
    """沿有效目标 Token 数画训练与验证损失，中文字体沿用 Day 83 的选择。"""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from reporting import setup_font

    chinese = setup_font()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True)
    for group in groups:
        x = [point["training_targets"] for point in group["history"]]
        layers = group["config"]["n_layers"]
        label = f"{layers} 个 Block" if chinese else f"{layers} blocks"
        axes[0].plot(x, [point["train_loss"] for point in group["history"]], "o-", label=label)
        axes[1].plot(x, [point["validation"]["loss"] for point in group["history"]], "o-", label=label)
    for axis, title in zip(axes, ("训练损失", "验证损失") if chinese else ("Training loss", "Validation loss")):
        axis.set_title(title)
        axis.set_xlabel("累计训练目标 Token 数" if chinese else "Training target tokens")
        axis.legend()
    fig.tight_layout()
    fig.savefig(output / "loss.png", dpi=140)
    plt.close(fig)


def train(model_class, config, output, data_dir=None):
    """运行两组，只对验证损失最低的模型进行最终测试并保存。"""
    device = torch.device(choose_device(config.device))
    options = {} if data_dir is None else {"directory": data_dir}
    stories, vocabulary, metadata = load_data(vocab_limit=config.vocab_limit, **options)
    if any(word not in vocabulary for prompt in PROMPTS for word in tokenize(prompt)):
        raise ValueError("当前词表未包含固定提示词，请增大 vocab_limit")
    if any(len(tokenize(prompt)) + 1 > config.context for prompt in PROMPTS):
        raise ValueError("模型的位置上限小于固定提示词长度")
    data = select_data(stories, config)
    results = [train_group(model_class, depth, data, vocabulary, config, device) for depth in config.layers]
    groups = [group for group, _ in results]
    assert groups[0]["training_targets"] == groups[1]["training_targets"]
    chosen, weights = min(results, key=lambda result: result[0]["best_validation_loss"])
    selected = model_class(ModelConfig(**chosen["config"])).to(device)
    selected.load_state_dict(weights)
    final_test = evaluate(selected, data["test"], config.batch_size, device)

    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "best.pt"
    temporary = checkpoint.with_suffix(".pt.tmp")
    torch.save({"config": chosen["config"], "model": weights, "vocabulary": vocabulary}, temporary)
    temporary.replace(checkpoint)
    plot_curves(output, groups)
    record = {"settings": asdict(config), "device": str(device), "pytorch": str(torch.__version__),
              "dataset": metadata["source"], "story_counts": {name: len(items) for name, items in data.items()},
              "target_counts": {name: sum(len(story) - 1 for story in items) for name, items in data.items()},
              "groups": groups, "selected_layers": chosen["config"]["n_layers"],
              "selected_epoch": chosen["best_epoch"], "final_test": final_test}
    write_json(output / "metrics.json", record)
    print(f"按验证损失选中 {record['selected_layers']} 个 Block，最终测试损失 {final_test['loss']:.4f}")
    print(f"实验记录已保存到 {output}")


def load_checkpoint(model_class, path, requested_device):
    """还原选定模型和训练时的词表，续写和计时用同一份参数。"""
    if not path.is_file():
        raise FileNotFoundError(f"找不到模型文件 {path}，请先运行训练或指定 --checkpoint")
    device = torch.device(choose_device(requested_device))
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = model_class(ModelConfig(**saved["config"])).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    return model, saved["vocabulary"]


def run_cli(model_class, checks, *, reference=False):
    """挑战和参考答案共用命令，默认写入不同的结果目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "check", "train", "benchmark", "generate"), required=True)
    parser.add_argument("--output", type=Path, default=HERE / "results" / ("reference" if reference else "challenge"))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--quick", action="store_true", help="用少量样本和一轮训练检查实验流程")
    parser.add_argument("--checkpoint", type=Path, help="默认加载结果目录下的 best.pt")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--prompt", default=PROMPTS[0])
    parser.add_argument("--tokens", type=int, default=20, help="计时时固定输入的后续 Token 数，或最多生成的 Token 数")
    parser.add_argument("--repeats", type=int, default=5, help="缓存计时的重复次数")
    parser.add_argument("--cache", action="store_true", help="续写时使用 KV 缓存")
    args = parser.parse_args()
    config = load_config(args.quick)
    if args.device is not None:
        config = replace(config, device=args.device)
    torch.set_num_threads(config.threads)

    if args.stage == "prepare":
        options = {} if args.data_dir is None else {"directory": args.data_dir}
        result = prepare_data(**options)
    elif args.stage == "check":
        result = checks(model_class)
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / "checks.json", result)
    elif args.stage == "train":
        train(model_class, config, args.output, args.data_dir)
        return
    else:
        model, vocabulary = load_checkpoint(model_class, args.checkpoint or args.output / "best.pt", config.device)
        if args.stage == "benchmark":
            result = benchmark_cache(model, vocabulary, args.prompt, args.tokens, args.repeats)
            args.output.mkdir(parents=True, exist_ok=True)
            write_json(args.output / "benchmark.json", result)
        else:
            result = generate_story(model, args.prompt, vocabulary, count=args.tokens,
                                    temperature=0, use_cache=args.cache)
    print(json.dumps(result, ensure_ascii=False, indent=2))

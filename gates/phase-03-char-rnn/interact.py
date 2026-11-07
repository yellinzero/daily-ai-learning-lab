"""加载已训练的模型，在终端输入开头并查看续写。"""

import argparse
import json
import math
from pathlib import Path

import torch

import challenge


def positive_int(value):
    """把终端输入的字符串转为正整数，非整数或小于 1 时抛错。"""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("生成长度必须是正整数")
    return number


def positive_temperature(value):
    """温度必须大于 0 且为有限数值，避免生成概率出现无效数字。"""
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("温度必须是大于 0 的有限数值")
    return number


def load_model(run_dir, group, device):
    """加载某组模型，返回 (模型, stoi, itos, 配置)。run_dir 是一次实验目录。"""
    # 词表是四组共用的；配置和参数则来自选择的 A/B/C/D 子目录。
    directory = run_dir / group
    for path in (run_dir / "data.json", directory / "config.json", directory / "best.pt"):
        if not path.is_file():
            raise ValueError(f"找不到 {path}，请指定已训练的实验目录。")

    # json.loads 把文件中的 JSON 文本还原为 Python 字典。
    # 必须沿用训练时的字符编号，否则同一个 ID 会被解释成不同字符。
    data = json.loads((run_dir / "data.json").read_text(encoding="utf-8"))
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    # 先根据保存的设置搭出原来的模型：类型、字符向量长度、记忆长度都要一致。
    # 这时参数还是随机值，下面再用训练好的参数替换它们。
    classes = {"rnn": challenge.RNNLM, "lstm": challenge.LSTMLM}
    model = classes[config["model"]](len(data["itos"]), config["D"], config["H"])
    # 先在 CPU 读取参数字典；load_state_dict 用保存的参数替换刚建模型的随机参数。
    weights = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    # 再移到指定设备并切到评估模式；这里不训练，也不需要重新读取原始语料。
    model.to(device).eval()
    return model, data["stoi"], data["itos"], config


def continue_text(model, prefix, new_chars, stoi, itos, seed, temperature=1.0):
    """接收开头 prefix，调用学习者的 generate，返回开头加新增字符的完整文本。"""
    if not prefix:
        raise ValueError("请输入至少一个字符作为开头。")
    # 检查你输入的字符中，有哪些不在模型词表里。
    # set 去掉重复字符，减号去掉词表中已有的字符，剩下的就是未知字符。
    unknown = sorted(set(prefix) - set(stoi.keys()))
    if unknown:
        print("提示：部分输入字符未在训练文本中出现，将按未知字符处理。")
    # 续写只使用已经学好的参数，不需要求梯度，所以不保存反向计算所需的记录。
    with torch.no_grad():
        return challenge.generate(model, prefix, new_chars, stoi, itos, seed, temperature=temperature)


def interact(model, stoi, itos, *, new_chars=300, seed=1, temperature=1.0):
    """循环读取开头和长度并显示续写；模型只加载一次，直到用户退出。"""
    # 签名中 * 后面的参数需按名称传入，例如 new_chars=100。
    print("输入开头后，模型会继续写。输入 /quit 或按 Ctrl+C 退出。")
    try:
        while True:
            # 读取你输入的一行开头，保留其中的空格，让模型也能读到它们。
            # 下面只在检查 /quit 时用 strip() 去掉首尾空格，方便识别退出命令。
            prefix = input("\n开头：")
            if prefix.strip() == "/quit":
                return
            if not prefix:
                print("请输入至少一个字符。")
                continue
            while True:
                # 长度输入留空时使用默认值；无效输入只重问长度，不丢掉已输入的开头。
                length = input(f"新增字符数 [{new_chars}]：").strip()
                if length == "/quit":
                    return
                try:
                    count = positive_int(length) if length else new_chars
                    break
                except (ValueError, argparse.ArgumentTypeError):
                    print("请输入正整数，或直接回车使用默认长度。")
            # 每次调用 generate 都应从该次开头重新建立状态，不延续上一轮的续写。
            text = continue_text(model, prefix, count, stoi, itos, seed, temperature)
            print("\n续写结果：\n" + text)
    # EOFError 通常来自输入结束，KeyboardInterrupt 来自 Ctrl+C；均正常退出循环。
    except (EOFError, KeyboardInterrupt):
        print("\n已退出。")


def main():
    """解析启动参数、恢复模型，再选择交互模式或指定开头的单次生成。"""
    # --run 选一次实验，--group 选其中的模型；其他参数控制设备、长度及随机种子。
    parser = argparse.ArgumentParser(description="Phase 3 Gate 字符续写")
    parser.add_argument("--run", type=Path, required=True, help="results 下的一次实验目录")
    parser.add_argument("--group", choices=list("ABCD"), default="D", help="选择模型，默认 D（LSTM，训练窗口 128）")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], help="覆盖本次实验保存的设备设置")
    parser.add_argument("--new-chars", type=positive_int, help="覆盖保存的默认新增字符数")
    parser.add_argument("--seed", type=int, help="覆盖保存的第一个生成随机种子")
    parser.add_argument("--temperature", type=positive_temperature, help="覆盖保存的生成温度，例如 0.8；无需重新训练")
    parser.add_argument("--prefix", help="指定开头并生成一次；省略时进入交互模式")
    args = parser.parse_args()
    try:
        # 先在 CPU 恢复，再按命令行或实验记录选择设备。旧记录缺少新字段时沿用原默认值。
        model, stoi, itos, config = load_model(args.run, args.group, "cpu")
        torch.set_num_threads(config.get("cpu_threads", 1))
        model.to(args.device or config.get("device", "cpu"))
        new_chars = args.new_chars if args.new_chars is not None else config.get("new_chars", 300)
        seed = args.seed if args.seed is not None else config.get("generation_seeds", [1])[0]
        temperature = args.temperature if args.temperature is not None else config.get("temperature", 1.0)
        temperature = positive_temperature(temperature)
        print(f"已加载 {args.group}：{config['model'].upper()}，训练窗口 {config['T']}，温度 {temperature}。")
        # 指定 --prefix 就生成一次；省略时持续询问开头和生成长度。
        if args.prefix is not None:
            print(continue_text(model, args.prefix, new_chars, stoi, itos, seed, temperature))
        else:
            interact(model, stoi, itos, new_chars=new_chars, seed=seed, temperature=temperature)
    # 将核心函数尚未实现、文件缺失等问题显示成简短提示。
    except NotImplementedError as error:
        parser.exit(1, f"请先补全 challenge.py 中的核心函数：{error}\n")
    except (ValueError, OSError, RuntimeError, KeyError, argparse.ArgumentTypeError) as error:
        parser.exit(1, f"无法生成：{error}\n")


if __name__ == "__main__":
    main()

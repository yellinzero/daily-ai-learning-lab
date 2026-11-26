"""加载同一个 TinyStories 模型续写，不执行损失计算或参数更新。

这里负责读取命令行和模型文件；逐 Token 的循环在 model.py 的 generate 中。
无需重新下载训练数据：结构、词表和参数已经一同保存在 best.pt 里。
"""

import argparse
from pathlib import Path

import torch

from model import ModelConfig, StoryTransformer, generate
from train import choose_device, PROMPTS


def main():
    """恢复模型结构、词表与权重，展示实际续写和停止原因。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", default=PROMPTS[0])
    # count 是最多新选多少个 Token，不包括已有提示词；EOS 如果被选中也计入新增数。
    parser.add_argument("--count", type=int, default=100)
    # 本程序约定 temperature=0 使用贪心解码；正数表示按调整后的概率随机采样。
    parser.add_argument("--temperature", type=float, default=0.7)
    # 不指定 top-k 时使用全部允许候选；指定后只保留最高分的 k 项再计算概率。
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--seed", type=int, default=84)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    # 先在 CPU 读取文件。这里只加载本项目生成的模型记录，不恢复优化器或继续训练。
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    # ** 把 config 字典展开成 ModelConfig 的具名参数，例如 d_model=128。
    # 先建相同结构，再载入训练过的数值；只建结构得到的仍是随机参数。
    model = StoryTransformer(ModelConfig(**saved["config"])).to(choose_device(args.device))
    model.load_state_dict(saved["model"])
    # 必须用保存时的词表：同一个 ID 要继续代表同一个词，不能重新排列。
    # generate 内部设置评估模式、关闭梯度记录，并按 EOS/新增数量/输入长度停止。
    sample = generate(model, args.prompt, saved["vocabulary"], args.count,
                      args.temperature, args.top_k, args.seed)
    print("提示词：\n" + args.prompt)
    print("\n模型续写：\n" + sample["continuation"])
    # 不把“到数量上限停止”误报成“故事自然结束”，因此把原因也单独打印。
    stops = {"eos": "模型选中 EOS，预测记录结束", "max_new_tokens": "达到指定的新增 Token 数量上限",
             "context_limit": "下一轮输入将超过模型长度上限"}
    print(f"\n停止原因：{stops[sample['stop_reason']]}；新增 {sample['generated_tokens']} 个 Token（包含可能选出的 EOS）")


if __name__ == "__main__":
    main()

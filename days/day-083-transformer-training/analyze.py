"""从真实 TinyStories 训练记录生成报告和首步采样分析，不参与参数更新。

这是结果分析工具，可在读完数据、模型和训练主线后阅读。
metrics.json/samples.json 是训练入口保存的测量；本文件读取 best.pt 进一步计算概率，
再生成 generation_analysis.json，交给 reporting.py 绘图并生成 Markdown/HTML 报告。
"""

import argparse
import json
from pathlib import Path

import torch

from model import ModelConfig, StoryTransformer
from story_data import PAD, BOS, UNK, collate, tokenize
from train import PROMPTS


@torch.no_grad()
def inspect_model(directory):
    """在 CPU 加载已选模型，计算固定提示词首步的分数和三种选词概率。

    返回字典还包含两句教学文本的输入/目标 ID，供课程图显示；
    不会重新训练、改动参数或选择另一份最佳模型。
    """
    saved = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    model = StoryTransformer(ModelConfig(**saved["config"]))
    model.load_state_dict(saved["model"])
    model.eval()
    vocabulary = saved["vocabulary"]
    mapping = {word: i for i, word in enumerate(vocabulary)}
    ids = torch.tensor([[BOS] + [mapping[word] for word in tokenize(PROMPTS[0])]])
    # (1,T,V) 中只取最后位置的 V 个分数，因为要预测提示词之后的第一个新 Token。
    original = model(ids)[0, -1]
    eligible = original.clone()
    eligible[[PAD, BOS, UNK]] = float("-inf")
    distributions = {}
    for name, temperature, top_k in [("T0.7", 0.7, None), ("T1.0", 1.0, None), ("T0.8_topk20", 0.8, 20)]:
        # 所有分布来自同一模型、同一输入和同一份原分数；只改变选词设置，便于对照。
        scores = eligible / temperature
        if top_k:
            values, indices = scores.topk(top_k)
            scores = torch.full_like(scores, float("-inf")).scatter(0, indices, values)
        # 保存完整词表上的概率；图中即使只展示最高的八项，也没有把八项重新归一化。
        distributions[name] = scores.softmax(0).tolist()
    # 两句教学文本只用于展示移位和补齐，不冒充训练集中的原始完整故事。
    sentences = ["lily found a red ball.", "tom ran."]
    # ID 2 按 story_data.py 的固定约定表示 EOS；这里与真实数据采用同一词表和 collate。
    stories = [torch.tensor([BOS] + [mapping[word] for word in tokenize(s)] + [2]) for s in sentences]
    x, y = collate(stories)
    return {"prompt": PROMPTS[0], "prompt_tokens": ["<bos>"] + tokenize(PROMPTS[0]),
            "vocabulary": vocabulary, "scores": original.tolist(),
            "distributions": distributions, "top8_ids": eligible.topk(8).indices.tolist(),
            "teaching_batch": {"sentences": sentences, "input_ids": x.tolist(), "target_ids": y.tolist(),
                               "valid_targets": y.ne(PAD).sum().item()}}


def repeated_fraction(ids, size=4):
    """统计相邻 size 个 Token 组成的片段中，重复出现的部分占多少，默认 size=4。

    从每个位置开始取片段，会彼此重叠。例如 [a,b,c,d,a,b,c,d] 有五个四 Token 片段，
    其中首尾重复，比例为 1-4/5。不是按四个一组分成互不重叠的两段。
    仅辅助观察机械重复，不评价事实、语法或情节；输入是实际新增 ID，可能包含 EOS。
    """
    grams = [tuple(ids[i:i + size]) for i in range(len(ids) - size + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def make_report(directory):
    """先补充模型的首步概率，再生成中文图表、Markdown 与 HTML 报告。"""
    metrics = json.loads((directory / "metrics.json").read_text())
    samples = json.loads((directory / "samples.json").read_text())
    first = inspect_model(directory)
    # 复用已生成的全部样例，不反复抽取后挑选，也不把低重复率当作故事质量总分。
    statistics = [{"prompt": s["prompt"], "method": s["method"],
                   "tokens": s["generated_tokens"], "stop_reason": s["stop_reason"],
                   "repeated_4gram_fraction": repeated_fraction(s["generated_ids"])} for s in samples]
    (directory / "generation_analysis.json").write_text(
        json.dumps({"first_step": first, "generation": statistics}, ensure_ascii=False, indent=2) + "\n")
    # reporting 只负责固定规则的中文解释和图表，也可单独从 JSON 重建，不依赖模型权重。
    from reporting import build_report
    analysis = {"first_step": first, "generation": statistics}
    build_report(directory, metrics, samples, analysis)


def main():
    """从指定实验目录重新生成分析；须有 metrics.json、samples.json 和 best.pt。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    make_report(args.results)


if __name__ == "__main__":
    main()

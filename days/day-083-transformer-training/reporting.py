"""把已有实验记录转换为中文图表、Markdown 报告和可离线打开的 HTML 报告。

这个文件不导入 PyTorch、不加载模型、不训练、不生成新故事，也不请求外部 API。
所有数值和说明都由已保存的记录及固定规则产生，不使用大模型撰写报告。
从仓库根目录运行：
uv run python days/day-083-transformer-training/reporting.py --results days/day-083-transformer-training/results/tinystories-reference
"""

import argparse
import base64
import hashlib
from html import escape
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无桌面、无 GPU 的电脑也可以把图保存为文件。
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


METHODS = {
    "greedy": "贪心解码",
    "sample_T0.7": "随机采样 T=0.7",
    "sample_T1.0": "随机采样 T=1",
    "sample_T0.8_topk20": "随机采样 T=0.8，Top-k=20",
}
BASELINES = {"initial": "训练前模型", "unigram": "只看词频", "bigram": "只看前一个 Token", "trained": "训练后模型"}
STOPS = {"eos": "选中 EOS", "max_new_tokens": "达到新增数量上限", "context_limit": "达到输入长度上限"}
BLUE, GREEN, ORANGE, GRAY = "#326db0", "#21826b", "#c88323", "#8b98a8"


def setup_font():
    """自动使用系统中文字体；没有可用字体时使用英文图表，不下载或分发字体。"""
    available = {font.name for font in font_manager.fontManager.ttflist}
    candidates = ["PingFang SC", "Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                  "Source Han Sans SC", "Arial Unicode MS", "WenQuanYi Micro Hei"]
    family = next((name for name in candidates if name in available), "DejaVu Sans")
    plt.rcParams.update({"font.family": family, "font.size": 12, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False})
    return family != "DejaVu Sans"


def read_records(directory):
    """只读三个公开 JSON；没有 best.pt、训练数据或网络，也能重建报告。

    metrics 保存训练和测试指标，samples 保存已经选出的续写，analysis 保存首步概率。
    缺少记录时明确报错，不编造分数，也不自动开始训练或下载。
    """
    values = []
    for filename in ["metrics.json", "samples.json", "generation_analysis.json"]:
        path = directory / filename
        if not path.exists():
            raise FileNotFoundError(f"缺少 {filename}；请先完成训练分析，或使用完整的参考记录目录。")
        values.append(json.loads(path.read_text(encoding="utf-8")))
    return tuple(values)


def repeat_fraction(ids, size=4):
    """根据实际选出的 ID 统计重叠片段的重复比例，不推断故事语义质量。"""
    pieces = [tuple(ids[i:i + size]) for i in range(len(ids) - size + 1)]
    return 1 - len(set(pieces)) / len(pieces) if pieces else 0.0


def plot_results(directory, metrics, samples, analysis):
    """用原始记录绘制五类图；曲线、柱高和概率均来自本次实验，没有模拟成绩。"""
    chinese = setup_font()
    # 图表没有中文字体时切换固定英文标注；报告正文和图注仍为中文。
    def label(zh, en):
        """按本机字体能力选择已写好的标注，不调用翻译服务。"""
        return zh if chinese else en
    folder = directory / "figures"
    folder.mkdir(exist_ok=True)
    paths = {}

    def save(fig, key, filename):
        """只保存当前图并释放内存，返回的路径用于 Markdown 和 HTML 的同一张图。"""
        paths[key] = folder / filename
        fig.savefig(paths[key], dpi=150, facecolor="white")
        plt.close(fig)

    history = metrics["history"]
    fig, ax = plt.subplots(figsize=(11, 5.8), layout="constrained")
    for field, color, name in [("train", BLUE, label("固定训练故事", "Fixed training stories")),
                                ("validation", GREEN, label("全部验证故事", "All validation stories"))]:
        ax.plot([h["step"] for h in history], [h[field]["loss"] for h in history], "o-", color=color, label=name)
    ax.axvline(metrics["training"]["best_step"], color=GRAY, linestyle="--", label=label("验证集选中的更新次数", "Selected validation checkpoint"))
    ax.set(xlabel=label("已完成的参数更新次数", "Parameter updates"), ylabel=label("平均交叉熵（越低越好）", "Mean cross-entropy (lower is better)"),
           title=label("训练之后，对未参与更新的故事预测是否也有改善", "Prediction on training and unseen validation stories"))
    ax.legend(frameon=False)
    ax.grid(alpha=.15)
    save(fig, "training", "01-training-loss.png")

    keys = list(BASELINES)
    labels = list(BASELINES.values()) if chinese else ["Before training", "Unigram", "Bigram", "After training"]
    colors = [GRAY, "#b2c5d9", ORANGE, GREEN]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), layout="constrained")
    for ax, field, title in [(axes[0], "loss", label("平均交叉熵：越低越好", "Mean cross-entropy (lower is better)")),
                              (axes[1], "accuracy", label("下一 Token 预测准确率：越高越好", "Next-token accuracy (higher is better)"))]:
        values = [metrics["test"][key][field] for key in keys]
        bars = ax.bar(labels, values, color=colors, width=.65)
        text = [f"{v:.2%}" if field == "accuracy" else f"{v:.3f}" for v in values]
        ax.bar_label(bars, labels=text, padding=4)
        ax.set(title=title, ylim=(0, max(values) * 1.22 or 1))
        ax.tick_params(axis="x", labelsize=10)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    targets = metrics["test"]["trained"]["targets"]
    fig.suptitle(label(f"四种方法预测同一批 {targets:,} 个测试目标", f"Four methods on the same {targets:,} test targets"), fontsize=16)
    save(fig, "test", "02-test-comparison.png")

    first = analysis["first_step"]
    ids = first["top8_ids"]
    x = np.arange(len(ids))
    fig, ax = plt.subplots(figsize=(12, 5.8), layout="constrained")
    for offset, key, name, color in [(-1, "T0.7", label("随机采样 T=0.7", "Sampling T=0.7"), BLUE),
                                     (0, "T1.0", label("随机采样 T=1", "Sampling T=1"), GREEN),
                                     (1, "T0.8_topk20", label("随机采样 T=0.8，Top-k=20", "Sampling T=0.8, Top-k=20"), ORANGE)]:
        values = [first["distributions"][key][i] for i in ids]
        ax.bar(x + offset * .24, values, width=.23, label=name, color=color)
    ax.set(xticks=x, xticklabels=[first["vocabulary"][i] for i in ids],
           xlabel=label("相同提示词之后的候选 Token（只展示最高分的八项）", "Next-token candidates (top eight scores shown)"),
           ylabel=label("随机采样选中该 Token 的概率", "Sampling probability"),
           title=label("同一份模型分数，采用不同选词设置后的概率", "The same model scores with different sampling settings"))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.15)
    save(fig, "probability", "03-next-token-probabilities.png")

    methods = [name for name in METHODS if any(s["method"] == name for s in samples)]
    english_methods = {"greedy": "Greedy\ndecoding", "sample_T0.7": "Sampling\nT=0.7", "sample_T1.0": "Sampling\nT=1",
                       "sample_T0.8_topk20": "Sampling\nT=0.8, Top-k=20"}
    method_labels = [METHODS[m].replace(" ", "\n", 1) if chinese else english_methods[m] for m in methods]
    groups = [[s for s in samples if s["method"] == m] for m in methods]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.4), layout="constrained")
    bottom = np.zeros(len(methods))
    for reason, color in [("eos", GREEN), ("max_new_tokens", ORANGE), ("context_limit", GRAY)]:
        counts = np.array([sum(s["stop_reason"] == reason for s in group) for group in groups])
        english_stops = {"eos": "Selected EOS", "max_new_tokens": "New-token limit", "context_limit": "Input length limit"}
        axes[0].bar(method_labels, counts, bottom=bottom, color=color, label=label(STOPS[reason], english_stops[reason]))
        bottom += counts
    maximum = max(map(len, groups))
    axes[0].set(title=label("每种方法的续写为什么停止", "Why each continuation stopped"), ylabel=label("续写数量", "Continuations"),
                yticks=range(maximum + 1), ylim=(0, maximum + 2))
    axes[0].legend(frameon=False, fontsize=10)
    repeats = [sum(repeat_fraction(s["generated_ids"]) for s in group) / len(group) for group in groups]
    bars = axes[1].bar(method_labels, repeats, color=BLUE)
    axes[1].bar_label(bars, labels=[f"{value:.1%}" for value in repeats], padding=5)
    axes[1].set(title=label("重复四 Token 片段的平均比例", "Mean repeated four-token fragments"),
                ylabel=label("机械重复的辅助指标", "Repetition diagnostic"), ylim=(0, max(max(repeats) * 1.4, .05)))
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].grid(axis="y", alpha=.15)
    for ax in axes:
        ax.tick_params(axis="x", labelsize=10)
    save(fig, "generation", "04-generation-checks.png")

    traced = next((s for s in samples if s["method"] == "greedy" and s.get("trace")), None)
    if traced:
        trace = traced["trace"]
        fig, ax = plt.subplots(figsize=(12, 5.8), layout="constrained")
        labels = [label(f"第 {t['step']} 步\n输入 {t['input_length']} 个 Token\n选出 {t['selected_token']}",
                        f"Step {t['step']}\nInput: {t['input_length']} tokens\nSelected: {t['selected_token']}") for t in trace]
        values = [t["sampling_probability"] for t in trace]
        bars = ax.bar(labels, values, color=BLUE, width=.6)
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=5)
        ax.set(ylabel=label("选出的词在本轮候选分布中的概率", "Probability of the selected token"), ylim=(0, 1.05),
               title=label("前文逐步变长，每一步都重新预测下一个 Token", "Next-token prediction as the input grows"))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.15)
        save(fig, "trace", "05-generation-steps.png")
    return paths


STYLE = """
body{margin:0;background:#f5f7fa;color:#23364c;font:17px/1.8 system-ui,-apple-system,'Segoe UI',sans-serif;overflow-wrap:anywhere}
main{max-width:1080px;margin:36px auto;padding:36px 48px;background:white;border:1px solid #e2e8ef;border-radius:14px}
h1{font-size:32px;line-height:1.4}h2{margin-top:48px;border-top:1px solid #e2e8ef;padding-top:26px;font-size:25px}
h3{font-size:20px;margin-top:30px}p{margin:14px 0}a{color:#2261a1}nav{display:flex;flex-wrap:wrap;gap:8px 20px;font-size:15px}
figure{margin:28px 0}img{display:block;width:100%;height:auto}figcaption{font-size:15px;color:#566c80;margin-top:12px}
.table-scroll{overflow:auto}table{border-collapse:collapse;min-width:520px;width:100%;font-size:15px}
th,td{text-align:left;padding:10px 12px;border-bottom:1px solid #e2e8ef}th{background:#edf3f9;white-space:nowrap}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#edf3f9;border-radius:8px;padding:18px;font:16px/1.85 ui-monospace,monospace}
.story{padding:20px 24px;margin:20px 0;border:1px solid #d9e4ef;border-left:4px solid #326db0;border-radius:6px}
.story h3{margin:0}.story p{margin:8px 0}.continuation{color:#23364c}.meta{font-size:14px;color:#566c80}
.review{background:#fff8ea;border-radius:8px;padding:16px 20px;margin-top:16px}.review p{margin:8px 0}
@media(max-width:700px){main{margin:0;padding:20px 16px;border:0;border-radius:0}h1{font-size:26px}h2{font-size:22px}.story{padding:15px}}
@media print{body{background:white}main{border:0;margin:0;padding:0}nav{display:none}figure,.story{break-inside:avoid}}
"""


class Report:
    """同一份内容生成两种阅读形式，避免 Markdown 与 HTML 的数值和说明不一致。"""

    def __init__(self, directory):
        """directory 是结果目录；md/html 保存内容，导航只记录主要章节。"""
        self.directory, self.md, self.html, self.navigation = directory, [], [], []

    def heading(self, text, level=2):
        """写入标题，为 HTML 中的主章节建立可点击导航。"""
        anchor = f"section-{len(self.html)}"
        if level == 2:
            self.navigation.append((anchor, text))
        self.md.append(f"{'#' * level} {text}")
        self.html.append(f'<h{level} id="{anchor}">{escape(text)}</h{level}>')

    def paragraph(self, text):
        """写普通中文解释；HTML 转义文本，不把样例里的字符当作代码执行。"""
        self.md.append(text)
        self.html.append(f"<p>{escape(text)}</p>")

    def links(self, items):
        """仅提供可选的资料入口，报告显示本身不从这些网站加载任何资源。"""
        self.md.append(" · ".join(f"[{name}]({url})" for name, url in items))
        self.html.append("<p>" + " · ".join(f'<a href="{escape(url)}">{escape(name)}</a>' for name, url in items) + "</p>")

    def table(self, headers, rows):
        """相同表格同时用于两种报告，列过多时 HTML 允许横向滚动。"""
        safe = lambda value: str(value).replace("|", "\\|").replace("\n", " ")
        self.md.append("\n".join(["| " + " | ".join(map(safe, headers)) + " |",
                                  "|" + "---|" * len(headers)] +
                                 ["| " + " | ".join(map(safe, row)) + " |" for row in rows]))
        head = "".join(f"<th>{escape(str(h))}</th>" for h in headers)
        body = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>" for row in rows)
        self.html.append(f'<div class="table-scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')

    def figure(self, path, caption):
        """Markdown 引用相对 PNG 路径；HTML 嵌入图片字节，单个文件也能离线打开。"""
        relative = path.relative_to(self.directory).as_posix()
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        self.md.append(f"![{caption}]({relative})")
        self.html.append(f'<figure><img src="data:image/png;base64,{encoded}" alt="{escape(caption)}"><figcaption>{escape(caption)}</figcaption></figure>')

    def story(self, sample, review=None):
        """展示原始续写与中文停止原因；预先编写的阅读说明必须与这份输出严格匹配。"""
        title = METHODS.get(sample["method"], sample["method"])
        meta = f"新增 {sample['generated_tokens']} 个 Token；{STOPS[sample['stop_reason']]}。新增数量包含可能选出的 EOS，显示文字不包含 EOS。"
        self.md.extend([f"### {title}", meta, "提示词：\n\n```text\n" + sample["prompt"] + "\n```",
                        "模型续写（原始输出）：\n\n```text\n" + sample["continuation"] + "\n```"])
        article = [f'<article class="story"><h3>{escape(title)}</h3><p class="meta">{escape(meta)}</p>',
                   f'<p>提示词：</p><pre>{escape(sample["prompt"])}</pre>',
                   f'<p>模型续写（原始输出）：</p><pre class="continuation">{escape(sample["continuation"])}</pre>']
        if review:
            article.append('<div class="review"><strong>这份参考输出的阅读说明</strong>')
            self.md.append("这份参考输出的阅读说明：")
            for observation in review["observations"]:
                text = f"原文“{observation['quote']}”：{observation['comment']}"
                self.md.append("- " + text)
                article.append(f"<p>{escape(text)}</p>")
            article.append("</div>")
        article.append("</article>")
        self.html.append("".join(article))

    def save(self):
        """只写报告文件；HTML 不引用 CDN、外部脚本、字体服务或其他仓库。"""
        (self.directory / "REPORT.md").write_text("\n\n".join(self.md) + "\n", encoding="utf-8")
        navigation = "".join(f'<a href="#{anchor}">{escape(text)}</a>' for anchor, text in self.navigation)
        body = "".join(self.html)
        page = f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" href="data:,"><title>TinyStories 训练与生成报告</title><style>{STYLE}</style></head><body><main><nav>{navigation}</nav>{body}</main></body></html>'
        (self.directory / "REPORT.html").write_text(page, encoding="utf-8")


def load_reviews(directory, samples):
    """读取预先编写的参考样例说明；核对全文哈希和引用，防止套用到别次实验。"""
    path = directory / "review_notes.json"
    if not path.exists():
        return {}
    notes = json.loads(path.read_text(encoding="utf-8"))
    lookup = {(s["prompt"], s["method"]): s for s in samples}
    reviews = {}
    for note in notes:
        key = (note["prompt"], note["method"])
        sample = lookup.get(key)
        if sample is None or hashlib.sha256(sample["continuation"].encode()).hexdigest() != note["continuation_sha256"]:
            raise ValueError("参考样例阅读说明与当前续写不一致，请核对 review_notes.json。")
        if any(item["quote"] not in sample["continuation"] for item in note["observations"]):
            raise ValueError("参考样例阅读说明引用了当前续写中不存在的文字。")
        reviews[key] = note
    return reviews


def build_report(directory, metrics, samples, analysis):
    """按固定规则解释这次实验的实际结果；不以低损失、低重复或 EOS 停止代替语义判断。"""
    reviews = load_reviews(directory, samples)
    figures = plot_results(directory, metrics, samples, analysis)
    report = Report(directory)
    trained, initial, bigram = (metrics["test"][key] for key in ["trained", "initial", "bigram"])
    history, training = metrics["history"], metrics["training"]
    report.heading("TinyStories 小型模型训练与生成报告", 1)
    report.paragraph("这份报告依次回答三个问题：训练是否改善了预测、Transformer 是否比简单统计方法更好、实际续写还有哪些问题。图表来自已保存的实验记录，说明由固定程序生成，不调用大模型或外部 API。")
    report.heading("先看本次结果")
    report.table(["检查的问题", "本次记录", "怎样理解"], [
        ["训练是否改善预测", f"测试交叉熵：{initial['loss']:.4f} → {trained['loss']:.4f}", "有改善" if trained["loss"] < initial["loss"] else "尚未优于训练前"],
        ["是否超过只看前一个 Token", f"准确率：{bigram['accuracy']:.2%} 与 {trained['accuracy']:.2%}", "交叉熵更低" if trained["loss"] < bigram["loss"] else "交叉熵尚未更低"],
        ["使用哪一步的模型", f"第 {training['best_step']:,} 次更新", "由验证集损失选择，不按测试成绩选择"],
        ["续写怎样停止", f"{sum(s['stop_reason'] == 'eos' for s in samples)} / {len(samples)} 份选中 EOS", "只是停止原因，不能证明故事逻辑正确"],
    ])
    report.paragraph("先看下面的训练和测试图，再读实际续写。准确率统计的是单个 Token，不是整篇故事的正确率。")

    report.heading("训练是否改善了预测")
    report.paragraph(f"横轴是已完成的参数更新次数，纵轴是平均交叉熵，越低表示模型给正确答案的概率整体越高。绿色验证曲线从 {history[0]['validation']['loss']:.3f} 变为 {history[-1]['validation']['loss']:.3f}；验证故事没有参与参数更新。虚线标出最后采用的模型。")
    report.figure(figures["training"], "蓝线评估固定的训练故事，绿线评估全部验证故事。两组文本难度不同，应分别看各自变化，不能只凭两条线谁高谁低判断过拟合。")

    report.heading("与简单统计方法比较")
    report.paragraph("只看词频的方法不考虑前文；只看前一个 Token 的方法，例如看到 red，就根据训练中 red 后面出现过哪些词来预测。它们称为基线，用来检查复杂模型是否带来了实际改善。两种方法只统计训练文本，加 1 平滑避免未出现组合的预测概率为零，且不跨故事连接计数。")
    report.paragraph(f"四种方法预测同一批 {trained['targets']:,} 个测试目标，包含 EOS 和 UNK、不包含 PAD。左图损失越低越好，右图准确率越高越好。")
    report.figure(figures["test"], "所有柱使用同一套词表、同一组测试故事。训练后的测试成绩不能用于反过来挑选保存哪一步的模型。")
    report.table(["方法", "平均交叉熵 ↓", "词级困惑度 ↓", "下一 Token 准确率 ↑"],
                 [[label, f"{metrics['test'][key]['loss']:.4f}", f"{metrics['test'][key]['perplexity']:.2f}", f"{metrics['test'][key]['accuracy']:.2%}"] for key, label in BASELINES.items()])
    report.paragraph("困惑度是平均交叉熵的指数，同一词表与测试目标下越低越好。准确率是最高分候选与正确答案一致的比例。词级困惑度不能直接与字符级模型或不同分词器的数值比较。")

    report.heading("同一个开头怎样得到后续文字")
    first = analysis["first_step"]
    report.paragraph("下面的概率图固定模型和这段提示词，只改变选词设置：")
    report.paragraph(first["prompt"])
    report.figure(figures["probability"], "T 是温度。较低的温度让概率更集中；Top-k 只保留最高分的 k 个候选。这里只显示八项，未把八项重新归一化，因此柱高之和未必为 100%。")
    traced = next((s for s in samples if s["method"] == "greedy" and s.get("trace")), None)
    if traced:
        report.paragraph("再看贪心解码的前几步：每轮选择最高分 Token，追加到输入末尾，下一轮便能使用这个词继续预测。它没有重新训练模型。")
        report.figure(figures["trace"], "柱高是所选词在该轮候选分布中的概率。贪心解码始终选最高分，不是以这个概率随机决定是否选它。不同轮次的前文不同，柱高也不是训练进度。")
        report.table(["步骤", "本轮输入 Token 数", "选出的 Token", "该词的候选概率"],
                     [[t["step"], t["input_length"], t["selected_token"], f"{t['sampling_probability']:.2%}"] for t in traced["trace"]])

    report.heading("续写的停止与重复")
    report.paragraph("EOS 表示模型主动选择结束；数量上限表示程序停止继续选词；输入长度上限表示下一轮无法再容纳当前前文。三种原因需要分开看。重复比例只辅助发现机械重复，不是故事质量总分。")
    report.figure(figures["generation"], "左图统计每种方法因何停止；右图统计从每个位置开始取连续四个 Token 时的重复比例。低重复不保证通顺，选中 EOS 也不保证内容完整。")
    report.table(["方法", "样例数", "选中 EOS", "数量上限", "输入长度上限", "平均重复比例"], [
        [label, len(group), sum(s["stop_reason"] == "eos" for s in group), sum(s["stop_reason"] == "max_new_tokens" for s in group),
         sum(s["stop_reason"] == "context_limit" for s in group), f"{sum(repeat_fraction(s['generated_ids']) for s in group) / len(group):.2%}"]
        for method, label in METHODS.items() if (group := [s for s in samples if s["method"] == method])])

    report.heading("逐份阅读实际续写")
    report.paragraph("同一个开头的不同方法放在一起，提示词与新增文字分开显示。以下保留记录中的全部输出，没有润色英文或删去失败样例。阅读时检查：句子是否通顺、同一个角色是否前后一致、事件衔接是否合理、结尾是否完整。")
    if reviews:
        report.paragraph("黄色区域是针对这份参考输出预先编写的阅读说明，不是程序自动评出的语义分数。程序核对输出全文哈希与引用文字；换一份训练结果不会自动套用这些意见。")
    else:
        report.paragraph("本次没有附加样例阅读说明。程序不自动判断语法或情节是否合理，请结合上面的检查问题阅读原始文字。")
    for index, prompt in enumerate(dict.fromkeys(s["prompt"] for s in samples), 1):
        report.heading(f"故事开头 {index}", 3)
        for sample in [s for s in samples if s["prompt"] == prompt]:
            report.story(sample, reviews.get((prompt, sample["method"])))

    report.heading("实验条件与复现")
    config, data = metrics["config"], metrics["data"]
    report.table(["集合", "故事数", "正文 Token 数", "有效目标数", "UNK 比例"],
                 [[{"train": "训练集", "validation": "验证集", "test": "测试集"}[name], f"{v['stories']:,}", f"{v['body_tokens']:,}", f"{v['targets']:,}", f"{v['unk_fraction']:.3%}"] for name, v in data["splits"].items()])
    report.paragraph(f"本次只选正文 20–127 个 Token 的短故事，不截断所选正文。词表只从训练集建立。模型有 {metrics['parameter_count']:,} 个参数，{config['n_layers']} 个 Block，每块 {config['n_heads']} 个头，向量 {config['d_model']} 维，前馈中间维度 {config['d_ff']}，输入上限 {config['context']} 个 Token。")
    report.paragraph("模型连接采用 Pre-Norm、可学习的位置向量、最终 LayerNorm 和输入输出权重绑定，注意力调用 PyTorch MultiheadAttention。参考 GPT-2 的连接方式，但词语及标点切分、小模型规模和训练配置是本实验的选择，不宣称复现 GPT-2 或 TinyStories 论文的模型质量。")
    report.links([("GPT-2 官方模型实现", "https://github.com/openai/gpt-2/blob/master/src/model.py"),
                  ("TinyStories 数据", "https://huggingface.co/datasets/roneneldan/TinyStories"),
                  ("TinyStories 论文", "https://arxiv.org/abs/2305.07759")])
    report.paragraph(f"每批 {training['batch_size']} 篇故事，共更新 {training['steps']:,} 次，学习率 {training['learning_rate']}，训练种子 {training['seed']}。数据固定版本为 {data['source']['revision']}。训练与周期评估用时 {training['seconds']:.1f} 秒，不含下载、最终测试和生成；换电脑耗时和浮点结果可能不同。")
    report.paragraph("环境：" + "；".join(f"{key}={value}" for key, value in metrics["environment"].items()) + "。")
    report.paragraph("原始记录为 metrics.json、samples.json、generation_analysis.json。报告只读取它们，使用 Matplotlib 绘图并按固定规则写说明，不调用大模型、不需要模型权重或训练语料。安装项目依赖后，可在无网络的环境中重新生成。")
    report.paragraph("重新生成命令：uv run python days/day-083-transformer-training/reporting.py --results <结果目录>。也可以直接用浏览器打开 REPORT.html；图片已嵌入文件，不依赖外部服务。这里只测试少量固定提示词，不能据此推断模型在任意任务上的质量。")
    report.save()


def main():
    """只重建图表和报告，不下载数据、不载入模型、不改变已保存的实验数值。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    build_report(args.results, *read_records(args.results))
    print(f"图表与报告已生成：{args.results / 'REPORT.html'}")


if __name__ == "__main__":
    main()

"""从单进程与 DDP 的实际 JSON 记录重建 Markdown 报告和吞吐图。"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def group_runs(paths):
    """读取单次或合并后的记录，先检查可比较条件，再按进程数整理。"""
    runs = []
    for path in paths:
        records = json.loads(path.read_text(encoding="utf-8"))
        runs.extend(records if isinstance(records, list) else [records])
    first = runs[0]
    groups = defaultdict(list)
    for record in runs:
        if record.get("diagnostic"):
            raise ValueError("--trace 生成的是追踪记录，吞吐报告请使用独立计时的记录")
        for key in ("environment", "data", "config"):
            if record[key] != first[key]:
                raise ValueError(f"各次记录的 {key} 必须相同")
        for key in ("targets", "input_positions"):
            if record["run"][key] != first["run"][key]:
                raise ValueError(f"实际训练量 {key} 不同")
        run = record["run"]
        if first["environment"]["device"] == "cpu":
            baseline = first["run"]
            if run["threads_per_process"] * run["processes"] != (
                baseline["threads_per_process"] * baseline["processes"]
            ):
                raise ValueError("CPU 对照需要设置相同的 PyTorch 计算线程总数")
        groups[run["processes"]].append(record)
    if 1 not in groups or len(groups) < 2:
        raise ValueError("至少提供一份单进程记录和一份多进程记录")
    return runs, sorted(groups.items())


def plot_throughput(groups, path):
    """柱高是各配置的吞吐中位数，圆点逐个显示实际重复测量。"""
    figure = Figure(figsize=(7.6, 4.4), constrained_layout=True, facecolor="white")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    positions = list(range(len(groups)))
    values = [[record["run"]["tokens_per_second"] for record in records]
              for _, records in groups]
    ax.bar(positions, [median(group) for group in values], width=0.55,
           color="#31658b", alpha=0.82, label="Median", zorder=2)
    for x, group in zip(positions, values):
        offsets = [0.0] if len(group) == 1 else [
            (i / (len(group) - 1) - 0.5) * 0.32 for i in range(len(group))
        ]
        ax.scatter([x + offset for offset in offsets], group, color="#112c42",
                   edgecolor="white", s=38, zorder=3)
    ax.scatter([], [], color="#112c42", s=36, label="Individual runs")
    ax.set_xticks(positions, [str(count) for count, _ in groups])
    ax.set(xlabel="Training processes", ylabel="Valid targets per second",
           title="TinyStories training throughput")
    ax.set_ylim(0, max(max(group) for group in values) * 1.16)
    ax.grid(axis="y", alpha=0.22, zorder=0)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False)
    figure.savefig(path, dpi=150)


def build_report(groups):
    """按原始记录填表，计算实际速度比、负载和与单进程的误差。"""
    baseline = groups[0][1][0]
    env, config, work = baseline["environment"], baseline["config"], baseline["run"]
    reference_rate = median(r["run"]["tokens_per_second"] for r in groups[0][1])
    rates = {n: median(r["run"]["tokens_per_second"] for r in rows) for n, rows in groups}
    fastest = max(rates, key=rates.get)
    baseline_rates = [r["run"]["tokens_per_second"] for r in groups[0][1]]
    fastest_rates = [r["run"]["tokens_per_second"] for r in dict(groups)[fastest]]
    cpu = env["device"] == "cpu"
    threads = work["threads_per_process"]
    device = f"{env['hardware']} · {env['platform']} · CPU" if cpu else env["accelerator"]
    setups = "、".join(f"{n} 进程" for n, _ in groups)
    resource_scope = (f"各组设置的 PyTorch 计算线程总数为 {threads}。"
                      if cpu else "CUDA 组每个训练进程使用一张 GPU。")
    readers = [
        "# TinyStories 数据并行实测", "",
        f"在 {device} 上，以 PyTorch {env['torch']} 比较 {setups}。{resource_scope}"
        f"本次吞吐中位数最高的是 {fastest} 进程，为单进程的 "
        f"{rates[fastest] / reference_rate:.2f} 倍。", "",
        "## 固定哪些训练条件", "",
        f"- 使用同一份 TinyStories 数据和 Day 83 的模型，参数量 {config['parameters']:,}，"
        f"词表 {config['model']['vocab_size']:,}，数据版本 `{baseline['data']['revision']}`。",
        f"- 每次从相同的随机参数开始，每一步合计 {config['global_batch_size']} 条故事，"
        f"各组按相同顺序使用同一批故事。每步以该批最长输入为准补齐，"
        f"所有配置处理的有效目标和补齐后的位置总数相同。",
        f"- 每次先做 {config['warmup_steps']} 次更新，再计时 {config['measured_steps']} 次更新，"
        f"计时区间合计 {work['targets']:,} 个有效目标、{work['input_positions']:,} 个输入位置。"
        "计时包含取批、前向、损失、反向、通信及参数更新。按最晚结束的进程算耗时，"
        "最后用全部进程的有效目标总数除以耗时。",
        "- 初始化、数据准备、首步正确性检验、验证集评估和写报告都在计时区间之外。", "",
        "## 第一批实际分到哪些故事", "",
    ]
    n, rows = next((n, rows) for n, rows in groups if n > 1)
    record = rows[0]
    first = record["first_step"]
    readers.extend([
        f"以 {n} 进程配置的一次运行举例。编号按训练文件行号从 1 开始。",
        "", "| 进程 | 第一批读到的故事编号 | 有效目标数 | 本地平均损失 |",
        "|---:|---|---:|---:|",
    ])
    for rank, batch in enumerate(first["ranks"]):
        readers.append(f"| {rank} | {', '.join(map(str, batch['story_ids']))} | "
                       f"{batch['targets']:,} | {batch['loss_sum'] / batch['targets']:.6f} |")
    paragraphs = [
        "", f"各进程按有效目标数合在一起算出的首步平均损失为 {first['loss']:.6f}，"
        f"单进程用同一批故事得到 {first['baseline_loss']:.6f}。"
        "程序检查了计时前和计时期间实际读到的全部样本编号。",
        "", "| 进程数 | 首步最大梯度绝对误差 | 首步最大参数绝对误差 | 最后一步副本间最大参数绝对误差 |",
        "|---:|---:|---:|---:|",
    ]
    readers.extend(paragraphs)
    for n, rows in groups:
        gradient = max(r["first_step"]["max_gradient_error"] for r in rows)
        weight = max(r["first_step"]["max_parameter_error"] for r in rows)
        replica = f"{max(r['run']['max_replica_error'] for r in rows):.2g}" if n > 1 else "—"
        readers.append(f"| {n} | {gradient:.2g} | {weight:.2g} | {replica} |")
    gradient = first["gradient_tolerance"]
    parameter = first["parameter_tolerance"]
    readers.extend([
        "", "首步梯度在裁剪之前比较，参数在 AdamW 更新之后比较。"
        f"梯度比较的绝对容许误差为 {gradient['atol']:g}、相对容许误差为 {gradient['rtol']:g}。"
        f"更新后参数的最大绝对容许误差为 {parameter['atol']:g}。",
        "", "## 同样的训练量花了多久", "",
        "| 进程数 | 每进程计算线程设置 | 次数 | 耗时中位数（秒） | 有效目标/秒中位数 | 最低–最高有效目标/秒 | 相对单进程 | 验证损失中位数 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for n, rows in groups:
        rate = rates[n]
        all_rates = [r["run"]["tokens_per_second"] for r in rows]
        elapsed = median(r["run"]["seconds"] for r in rows)
        validation = median(r["validation"]["loss"] for r in rows)
        readers.append(f"| {n} | {rows[0]['run']['threads_per_process']} | {len(rows)} | "
                       f"{elapsed:.3f} | {rate:,.0f} | {min(all_rates):,.0f}–{max(all_rates):,.0f} | "
                       f"{rate / reference_rate:.2f}× | {validation:.6f} |")
    readers.extend([
        "", "![每种进程配置的吞吐中位数和单次测量](throughput.png)", "",
        "柱子是各配置的吞吐中位数，圆点是单次实测。",
    ])
    if fastest != 1 and min(fastest_rates) <= max(baseline_rates):
        readers.append(f"{fastest} 进程与单进程的实测范围有重叠，"
                       "这组测量还不足以确认每次都能获得相近的提速。")
    readers.extend([
        "", "验证损失来自相同的验证集，"
        "只用于检查这次短跑的训练行为。这里测的是指定设备和线程设置下的吞吐。"
        "要回答其他硬件上的加速效果，需要在目标设备上重新运行。",
        "", "原始记录见 [runs.json](runs.json)。", "",
    ])
    return "\n".join(readers)


def main():
    """将已保存的记录转换成可离线复现的报告和图表。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs, groups = group_runs(args.runs)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "runs.json").write_text(
        json.dumps(runs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    plot_throughput(groups, args.output / "throughput.png")
    (args.output / "REPORT.md").write_text(build_report(groups), encoding="utf-8")


if __name__ == "__main__":
    main()

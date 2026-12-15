"""用同一个 TinyStories 模型比较单进程与 PyTorch DDP 的一次更新和训练吞吐。

调用 data_parallel.py 的训练代码，核对同批更新、重复训练并计时。
--trace 另外记录首步的预测分数、梯度和权重，以及短跑中的逐步损失。
"""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import torch
import torch.distributed as dist
from torch.utils.data import DistributedSampler

from data_parallel import make_batch, make_dataloader, make_model, summed_loss, training_process, update
from model import StoryTransformer
from story_data import DATA_DIR, load_data
from train import evaluate


GRAD_TOLERANCE = {"rtol": 1e-4, "atol": 2e-6}
# AdamW 第一步会放大接近 0 的梯度之间的微小差异。参数和梯度分别设定容许误差。
PARAMETER_TOLERANCE = {"rtol": 0.0, "atol": 5e-5}


def all_values(value, world_size):
    """在计时区间外收集各进程的记录，返回按全局进程编号排列的列表。"""
    if world_size == 1:
        return [value]
    values = [None] * world_size
    dist.all_gather_object(values, value)
    return values


def trace_first_update(model, training_model, optimizer, batch, width, device, world_size,
                       gradients, token_id):
    """执行第一个批次并返回本地损失及首步记录。

    token_id 标记要观察的词表行。词向量表和输出层共用该参数，记录矩阵
    (词表大小, 模型维度) 中指定行的第一个分量。回调在 DDP 汇总前记录
    当前反向计算得到的本地梯度，update 负责记录汇总和裁剪后的同一项。
    """
    weight = model.embedding.weight
    coordinate = (token_id, 0)
    local = []

    def save_local(gradient):
        """记录反向传播算出的本地梯度，保持传给 DDP 的梯度值不变。"""
        local.append(gradient[coordinate].detach().clone())

    _, x, y, targets = batch
    trace = {"weight_token_id": token_id, "weight_before": weight[coordinate].item(),
             "collate_shape": list(x.shape), "input_ids": x[0, :6].tolist(),
             "target_ids": y[0, :6].tolist(), "padding": len(x) * width - targets}
    handle = weight.register_hook(save_local)
    try:
        loss = update(training_model, optimizer, batch, width, device, world_size, gradients, trace)
    finally:
        handle.remove()
    if len(local) != 1:
        raise RuntimeError("首步追踪应当对所选参数记录一次本地梯度")
    trace.update({"weight_after": weight[coordinate].item(), "local_gradient": local[0].item()})
    return loss, trace


def compare_first_step(model, reference, indexed_stories, width, device, lr, first_batches,
                       gradients):
    """用同批故事的单进程计算，核对损失、裁剪前梯度与第一步 AdamW 更新。

    reference 已复制首步更新前的参数，同步后的梯度由 update 在裁剪前保存。
    first_batches 包含所有进程的本地损失之和与有效目标数。
    """
    _, x, y, targets = make_batch(indexed_stories)
    optimizer = torch.optim.AdamW(reference.parameters(), lr=lr, weight_decay=0.01)
    loss = summed_loss(reference, x, y, width, device) / targets
    loss.backward()
    gradient_errors = []
    for actual, parameter in zip(gradients, reference.parameters()):
        torch.testing.assert_close(actual, parameter.grad, **GRAD_TOLERANCE)
        gradient_errors.append((actual - parameter.grad).abs().max().item())
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    # 各进程的 loss_sum 都是补齐后前向的结果，但只计非 PAD 目标。
    global_loss = sum(item["loss_sum"] for item in first_batches) / targets
    torch.testing.assert_close(global_loss, loss.item(), rtol=1e-5, atol=1e-6)
    differences = []
    for actual, expected in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(actual, expected, **PARAMETER_TOLERANCE)
        differences.append((actual.detach() - expected.detach()).abs().max().item())
    return {"loss": global_loss, "baseline_loss": loss.item(), "max_gradient_error": max(gradient_errors),
            "max_parameter_error": max(differences), "gradient_tolerance": GRAD_TOLERANCE,
            "parameter_tolerance": PARAMETER_TOLERANCE, "ranks": first_batches}


def synchronize(device, world_size):
    """让计时边界等到本机设备及其他参与进程准备好。"""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if world_size > 1:
        dist.barrier()


def run(args, rank, world_size, device, backend):
    """复用 Day 83 的数据、模型和评估，按进程数执行同一串完整批次。

    首批对照和其余热身先完成，再测后续更新。由进程 0 写一份汇总 JSON。
    """
    if args.batch_size % world_size:
        raise ValueError("全批故事数必须能被进程数整除")
    if not (args.data_dir / "manifest.json").is_file():
        raise FileNotFoundError("请先运行 days/day-083-transformer-training/story_data.py 准备数据")
    total_steps = args.warmup + args.steps
    data, vocabulary, metadata = load_data(args.data_dir)
    indexed = list(enumerate(data["train"], start=1))
    if total_steps * args.batch_size > len(indexed):
        raise ValueError("对照只取同一轮内的完整批次，请缩小步数或全批大小")

    # 训练用的采样器按 rank 分配本进程应读的故事。
    loader = make_dataloader(indexed, args.batch_size, rank, world_size, args.seed)
    # 实验用的采样器取得全批索引顺序，供首步核对，并统一各配置的补齐长度。
    # 这里 order 里的索引从 0 开始，记录中的故事编号从 1 开始。
    order = list(DistributedSampler(indexed, num_replicas=1, rank=0, seed=args.seed + 1,
                                    drop_last=True))
    order = order[:total_steps * args.batch_size]
    blocks = [order[start:start + args.batch_size] for start in range(0, len(order), args.batch_size)]
    widths = [max(len(indexed[index][1]) - 1 for index in block) for block in blocks]

    config, model, training_model, optimizer = make_model(
        len(vocabulary), device, world_size, args.seed, args.lr
    )

    batches = iter(loader)
    batch = next(batches)
    reference = None
    if rank == 0:
        if args.trace:
            initial_validation = evaluate(model, data["validation"], args.batch_size, device)
        reference = StoryTransformer(config).to(device)
        # 首步对照专用。复制 DDP 初始化后的参数，保证单进程从同一组数开始。
        reference.load_state_dict(model.state_dict())
    first_grads = [] if rank == 0 else None
    trace = None
    if args.trace:
        # 固定跟踪全批第一条故事的第一个目标对应的词表行。
        token_id = indexed[order[0]][1][1].item()
        first_loss, trace = trace_first_update(
            model, training_model, optimizer, batch, widths[0], device, world_size, first_grads, token_id
        )
        trace.update({"rank": rank, "local_rank": int(os.environ.get("LOCAL_RANK", "0")),
                      "device": str(device), "weight_token": vocabulary[token_id],
                      "target_token": vocabulary[trace["target_id"]],
                      "prediction_token": vocabulary[trace["prediction_id"]],
                      "input_tokens": [vocabulary[i] for i in trace["input_ids"]],
                      "target_tokens": [vocabulary[i] for i in trace["target_ids"]]})
    else:
        first_loss = update(training_model, optimizer, batch, widths[0], device, world_size, first_grads)
    first_batches = all_values({"story_ids": batch[0], "targets": batch[3],
                                "loss_sum": first_loss.item(), "trace": trace}, world_size)
    first_check = None
    if rank == 0:
        first_check = compare_first_step(
            model, reference, [indexed[i] for i in blocks[0]], widths[0], device, args.lr,
            first_batches, first_grads,
        )
        if args.trace:
            expected = sum(item["trace"]["local_gradient"] for item in first_batches) / world_size
            for item in first_batches:
                torch.testing.assert_close(item["trace"]["synced_gradient"], expected, rtol=1e-5, atol=1e-8)
        del reference, first_grads

    history = [(first_loss, batch[3])] if args.trace else None
    seen = list(batch[0])
    for step in range(1, args.warmup):
        batch = next(batches)
        loss = update(training_model, optimizer, batch, widths[step], device, world_size)
        if history is not None:
            history.append((loss, batch[3]))
        seen.extend(batch[0])

    targets, input_positions = 0, 0
    measured_loss = torch.zeros((), dtype=torch.float64, device=device)
    # 对齐开始计时的时点，结束时取各进程耗时的最大值。
    synchronize(device, world_size)
    started = perf_counter()
    for width in widths[args.warmup:]:
        batch = next(batches)
        ids, _, _, count = batch
        loss = update(training_model, optimizer, batch, width, device, world_size)
        measured_loss.add_(loss)
        if history is not None:
            history.append((loss, count))
        targets += count
        input_positions += len(ids) * width
        seen.extend(ids)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - started

    # 检查所有副本最终的参数，再在计时区间外汇总每个进程的实际处理量。
    parameters = torch.cat([p.detach().flatten() for p in model.parameters()])
    max_replica_error = 0.0
    if world_size > 1:
        rank_zero_parameters = parameters.clone()
        dist.broadcast(rank_zero_parameters, src=0)
        max_replica_error = (parameters - rank_zero_parameters).abs().max().item()
        torch.testing.assert_close(parameters, rank_zero_parameters)
    workers = all_values({
        "seconds": elapsed, "targets": targets, "input_positions": input_positions,
        "loss_sum": measured_loss.item(), "story_ids": seen, "replica_error": max_replica_error,
        "history": [(loss.item(), count) for loss, count in history] if history is not None else None,
    }, world_size)
    for worker_rank, worker in enumerate(workers):
        assert worker["story_ids"] == [i + 1 for i in order[worker_rank::world_size]], worker_rank
    if rank != 0:
        return
    elapsed = max(worker["seconds"] for worker in workers)
    targets = sum(worker["targets"] for worker in workers)
    positions = sum(worker["input_positions"] for worker in workers)
    assert targets == sum(len(indexed[i][1]) - 1 for i in order[args.warmup * args.batch_size:])
    assert positions == sum(widths[args.warmup:]) * args.batch_size
    validation = evaluate(model, data["validation"], args.batch_size, device)
    record = {
        "environment": {"hardware": args.hardware or platform.processor(),
                        "platform": f"{platform.system()} {platform.machine()}",
                        "torch": torch.__version__, "device": device.type,
                        "accelerator": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "data": {"revision": metadata["source"]["revision"],
                 "files": metadata["source"]["files"],
                 "story_order_sha256": hashlib.sha256(json.dumps(order).encode()).hexdigest()},
        "config": {"model": asdict(config), "parameters": parameters.numel(), "seed": args.seed,
                   "global_batch_size": args.batch_size, "warmup_steps": args.warmup,
                   "measured_steps": args.steps, "learning_rate": args.lr},
        "run": {"processes": world_size, "threads_per_process": args.threads, "backend": backend,
                "seconds": elapsed, "targets": targets, "input_positions": positions,
                "tokens_per_second": targets / elapsed,
                "training_loss": sum(worker["loss_sum"] for worker in workers) / targets,
                "max_replica_error": max(worker["replica_error"] for worker in workers)},
        "first_step": first_check, "validation": validation,
    }
    if args.trace:
        record["diagnostic"] = True
        record["initial_validation"] = initial_validation
        # 每步先加总各进程的损失和有效目标数，画图时再在窗口内除以目标总数。
        record["training_history"] = [
            {"step": step, "loss_sum": sum(loss for loss, _ in parts),
             "targets": sum(count for _, count in parts)}
            for step, parts in enumerate(zip(*(worker["history"] for worker in workers)), start=1)
        ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"{world_size} 进程 | {elapsed:.3f} 秒 | {targets / elapsed:,.0f} 有效目标/秒 | "
          f"验证损失 {validation['loss']:.6f}", flush=True)


def main():
    """从单进程或 torchrun 启动，输出一份可重建报告的 JSON。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4, help="每进程的 PyTorch CPU 线程数")
    parser.add_argument("--batch-size", type=int, default=16, help="所有进程的故事数合计")
    parser.add_argument("--warmup", type=int, default=6, help="计时前执行的更新步数，至少为 1")
    parser.add_argument("--steps", type=int, default=36, help="计时区间执行的更新步数")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=83)
    parser.add_argument("--hardware", help="记录在报告中的硬件名称")
    parser.add_argument("--trace", action="store_true", help="记录首步计算细节和每步损失")
    args = parser.parse_args()
    if min(args.threads, args.batch_size, args.warmup, args.steps, args.lr) <= 0:
        parser.error("线程数、批大小、训练步数和学习率都必须为正")
    if args.output.exists():
        parser.error("输出文件已存在，请指定新文件")
    with training_process(args.device, args.threads) as process:
        run(args, *process)


if __name__ == "__main__":
    main()

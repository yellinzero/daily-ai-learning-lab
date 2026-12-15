"""用 Day 98 的首批故事，对照整批更新、按目标累积和按微批等权累积。"""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys

import torch
import torch.distributed as dist
from torch.utils.data import DistributedSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "day-098-data-parallel"))
from data_parallel import make_batch, make_dataloader, make_model, summed_loss, training_process, update
from benchmark import GRAD_TOLERANCE, PARAMETER_TOLERANCE, all_values
from story_data import DATA_DIR, PAD, load_data

BATCH_SIZE, SEED, LR = 16, 83, 0.001


def accumulate(model, optimizer, parts, world_size, weight, token_id, equal_micro=False):
    """按顺序处理本进程的微批，返回每轮记录和裁剪前的参数梯度副本。

    parts 每项是 (故事编号, X, Y, 有效目标数)。X、Y 形状为 (本轮故事数, 127)，
    宽度由首批故事决定。equal_micro 仅用于演示各微批等权的结果。
    """
    total_targets = torch.tensor(sum(part[3] for part in parts))
    if world_size > 1:
        dist.all_reduce(total_targets, op=dist.ReduceOp.SUM)

    # 观察共享词表中 once 那一行的第一个分量。钩子只记录本轮新增的梯度。
    increments, rows = [], []

    def observe(gradient):
        """在梯度累加和 DDP 汇总之前读出当前微批贡献的一个数。"""
        increments.append(gradient[token_id, 0].item())

    handle = weight.register_hook(observe)
    optimizer.zero_grad(set_to_none=True)
    try:
        for i, (ids, x, y, count) in enumerate(parts):
            last = i == len(parts) - 1
            # 前几轮跳过梯度同步，最后一轮按默认方式运行。单进程无需通信。
            context = model.no_sync() if world_size > 1 and not last else nullcontext()
            with context:
                loss_sum = summed_loss(model, x, y, x.size(1), x.device)
                if equal_micro:
                    # 对照组：每份本地平均损失都占相同权重。
                    backward_loss = loss_sum / count / len(parts)
                else:
                    backward_loss = loss_sum * (world_size / total_targets)
                backward_loss.backward()
            rows.append(dict(ids=ids, targets=count, loss_sum=loss_sum.item(),
                             increment=increments[-1], grad=weight.grad[token_id, 0].item(),
                             weight=weight[token_id, 0].item()))
    finally:
        handle.remove()

    # 复制梯度只为了对照实验。训练只需在所有微批完成后裁剪并更新一次。
    gradients = [p.grad.detach().clone() for p in model.parameters()]
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return rows, gradients


def run(rank, world_size, device, micro_size):
    """三种算法都从同一组初始参数出发，比较同一批 16 条故事的一次更新。"""
    if BATCH_SIZE % world_size or not 1 <= micro_size <= BATCH_SIZE // world_size:
        raise ValueError("进程数须整除 16，每轮故事数须在 1 到每进程故事数之间")
    if not (DATA_DIR / "manifest.json").exists():
        raise FileNotFoundError("请先运行 days/day-083-transformer-training/story_data.py")
    data, vocabulary, _ = load_data()
    indexed = list(enumerate(data["train"], start=1))
    loader = make_dataloader(indexed, BATCH_SIZE, rank, world_size, SEED)
    ids, x, y, _ = next(iter(loader))
    # 从单进程采样顺序核对各进程分到的故事，并固定补齐长度。
    order = list(DistributedSampler(indexed, num_replicas=1, rank=0, seed=SEED + 1))[:BATCH_SIZE]
    stories = [indexed[i] for i in order]
    assert list(ids) == [index for index, _ in stories[rank::world_size]]
    batch = make_batch(stories)
    _, full_x, full_y, targets = batch
    width = full_x.size(1)
    x, y = [torch.nn.functional.pad(t, (0, width - t.size(1)), value=PAD) for t in (x, y)]
    parts = []
    for start in range(0, len(ids), micro_size):
        block = slice(start, start + micro_size)
        count = (y[block] != PAD).sum().item()
        parts.append((ids[block], x[block], y[block], count))

    # 为了验证结果，另用 Day 98 的单进程代码计算整批。这一组需要放得下 16 条故事。
    # 三次 make_model 都固定同一个种子，每次都新建模型和 AdamW。
    token_id = full_y[0, 0].item()
    if rank == 0:
        _, reference, _, ref_opt = make_model(len(vocabulary), device, 1, SEED, LR)
        before = reference.embedding.weight[token_id, 0].item()
        ref_grads = []
        ref_loss = update(reference, ref_opt, batch, width, device, 1, ref_grads).item() / targets
        result = dict(torch=str(torch.__version__), processes=world_size, micro_size=micro_size,
                      width=width, targets=targets, token=vocabulary[token_id], token_id=token_id,
                      before=before, baseline_loss=ref_loss)

    for equal_micro in (False, True):
        _, base, model, optimizer = make_model(len(vocabulary), device, world_size, SEED, LR)
        weight = base.embedding.weight
        rows, grads = accumulate(model, optimizer, parts, world_size, weight, token_id, equal_micro)
        ranks = all_values(dict(rounds=rows, after=weight[token_id, 0].item()), world_size)
        if rank != 0:
            continue

        # 两种方法使用同一份日志公式。按目标累积时，还要求所有梯度、参数通过对照。
        records = [row for r in ranks for row in r["rounds"]]
        assert sum(row["targets"] for row in records) == targets
        assert all(row["weight"] == before for row in records)
        expected = sum(row["increment"] for row in records) / world_size
        for r in ranks:
            torch.testing.assert_close(r["rounds"][-1]["grad"], expected, atol=1e-7, rtol=1e-5)
            assert r["after"] == ranks[0]["after"]
        logged = sum(row["loss_sum"] for row in records) / targets
        error = max((g - ref).abs().max().item() for g, ref in zip(grads, ref_grads))
        if equal_micro:
            assert logged == result["loss"]
            result.update(equal_micro_logged_loss=logged, equal_micro_max_gradient_error=error)
        else:
            torch.testing.assert_close(logged, ref_loss, rtol=1e-5, atol=1e-6)
            for g, ref in zip(grads, ref_grads):
                torch.testing.assert_close(g, ref, **GRAD_TOLERANCE)
            errors = []
            for p, ref in zip(base.parameters(), reference.parameters()):
                torch.testing.assert_close(p, ref, **PARAMETER_TOLERANCE)
                errors.append((p.detach() - ref.detach()).abs().max().item())
            result.update(loss=logged, max_gradient_error=error,
                          max_parameter_error=max(errors), ranks=ranks)
    if rank == 0:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--micro-size", type=int, default=4, help="每进程每轮最多几条故事")
    args = parser.parse_args()
    with training_process("cpu", 2) as (rank, world_size, device, _):
        run(rank, world_size, device, args.micro_size)

"""TinyStories 的数据并行训练：加入进程组、分配样本、建立模型并更新参数。"""

from contextlib import contextmanager
from datetime import timedelta
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

DAY83 = Path(__file__).resolve().parent.parent / "day-083-transformer-training"
sys.path.insert(0, str(DAY83))
from model import ModelConfig, StoryTransformer
from story_data import PAD, collate


@contextmanager
def training_process(device_type, threads):
    """产出全局进程编号、进程总数、本地计算设备和通信后端。

    torchrun 启动时提供环境变量。直接以 Python 运行时默认只有进程 0。
    WORLD_SIZE、RANK 决定跨进程分工，LOCAL_RANK 只在本机选择 GPU。
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.set_num_threads(threads)
    device = torch.device(device_type)
    if device_type == "cuda":
        if local_rank >= torch.cuda.device_count():
            raise ValueError("CUDA 模式需要每个本机进程各有一张 GPU")
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    # 多进程用通信库汇总有效目标数和梯度。CPU 选 Gloo，CUDA GPU 选 NCCL。
    backend = ("nccl" if device_type == "cuda" else "gloo") if world_size > 1 else None
    if backend:
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=5))
    try:
        yield rank, world_size, device, backend
    finally:
        if backend:
            dist.destroy_process_group()


def make_dataloader(indexed, batch_size, rank, world_size, seed):
    """为本进程建立 DataLoader，每个批次读取 batch_size / world_size 条完整故事。

    indexed 里每项是故事编号和 Token ID 序列。各进程按同一个采样种子打乱，
    再根据 rank 从共同的顺序中取样。drop_last 丢弃无法平分给各进程的末尾样本。
    """
    if batch_size % world_size:
        raise ValueError("全批故事数必须能被进程数整除")
    sampler = DistributedSampler(indexed, num_replicas=world_size, rank=rank,
                                 seed=seed + 1, drop_last=True)
    return DataLoader(indexed, batch_size=batch_size // world_size, sampler=sampler,
                      collate_fn=make_batch, generator=torch.Generator().manual_seed(seed))


def make_model(vocab_size, device, world_size, seed, lr):
    """创建同结构的本地模型和 AdamW，多进程时用 DDP 包装训练入口。"""
    torch.manual_seed(seed)
    config = ModelConfig(vocab_size)
    model = StoryTransformer(config).to(device)
    training_model = model
    if world_size > 1:
        # 例如 device 是 cuda:1，device.index 为 1，DDP 收到的 GPU 编号列表是 [1]。
        # CPU 模型传 None，由 DDP 通过已经建立的通信组同步梯度。
        device_ids = [device.index] if device.type == "cuda" else None
        training_model = DistributedDataParallel(model, device_ids=device_ids)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    return config, model, training_model, optimizer


def make_batch(indexed_stories):
    """把采样器选中的故事变成本地批次，返回编号、X、Y 和有效目标数。

    每项是 (故事编号, [BOS, 正文 ID…, EOS])。X 和 Y 形状都是
    (本进程故事数, 本地最长输入长度)。Y 比 X 向前错开一个位置，最后预测 EOS。
    """
    indices, stories = zip(*indexed_stories)
    x, y = collate(stories)
    # 原始故事含 BOS 和 EOS，除 BOS 外的每个位置都是一个有效预测目标。
    return indices, x, y, sum(len(story) - 1 for story in stories)


def summed_loss(model, x, y, width, device, trace=None):
    """把本地 X/Y 补到整批的共同宽度，返回忽略 PAD 的交叉熵标量总和。

    width 是这一步所有进程合计的最长输入。x/y 按 (故事, 位置) 排列。
    trace 只供首步观察学生能看到的张量和预测，损失仍使用原始 scores。
    """
    padding = width - x.shape[1]
    x, y = (F.pad(tensor, (0, padding), value=PAD).to(device) for tensor in (x, y))
    # scores 的形状是 (本进程故事数, 输入长度, 词表大小)。
    scores = model(x)
    if trace is not None:
        # 只读第一条故事在 BOS 位置的词表分数，诊断计算不参与反向传播。
        first_scores = scores[0, 0].detach()
        target = y[0, 0].item()
        log_probability = first_scores.log_softmax(dim=0)[target]
        trace.update({"input_shape": list(x.shape), "score_shape": list(scores.shape),
                      "target_id": target, "prediction_id": first_scores.argmax().item(),
                      "target_probability": log_probability.exp().item(),
                      "target_loss": -log_probability.item()})
    # 每一行放一个位置的 V 个词表分数，和 Y 展平后的正确 ID 逐行对齐。
    # cross_entropy 内部计算对数概率；这里保留损失总和，分母由 update 决定。
    return F.cross_entropy(
        scores.flatten(0, 1), y.flatten(), ignore_index=PAD, reduction="sum"
    )


def update(model, optimizer, batch, width, device, world_size, gradients=None, trace=None):
    """完成一次本地前向、同步梯度和参数更新，返回脱离计算图的本地损失总和。

    batch 来自 make_batch。model 在多进程时是 DDP 包装，optimizer 仍操作
    本进程的参数。gradients 和 trace 是用于对照和观察的记录容器。
    """
    _, x, y, local_targets = batch
    total_targets = torch.tensor(local_targets, device=device)
    if world_size > 1:
        # 这次通信只加总各进程的有效目标数。各进程收到相同的全批分母。
        dist.all_reduce(total_targets, op=dist.ReduceOp.SUM)
    optimizer.zero_grad(set_to_none=True)
    loss_sum = summed_loss(model, x, y, width, device, trace)
    # 每个有效目标都按全批目标数取平均。这里先乘进程数，抵消 DDP 平均梯度时的除法。
    backward_loss = loss_sum * (world_size / total_targets)
    backward_loss.backward()
    # DDP 在 backward 内部同步参数梯度。此处读取的是平均后的 .grad。
    if gradients is not None:
        gradients.extend(p.grad.detach().clone() for p in model.parameters())
    if trace is not None:
        module = model.module if isinstance(model, DistributedDataParallel) else model
        observed_gradient = module.embedding.weight.grad[trace["weight_token_id"], 0]
        trace["synced_gradient"] = observed_gradient.item()
    # 所有进程拿着同一份梯度做裁剪。如果先对各自的本地梯度裁剪，结果会不同。
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    if trace is not None:
        trace.update({"global_targets": total_targets.item(), "backward_loss": backward_loss.item(),
                      "gradient_norm": norm.item(), "clipped_gradient": observed_gradient.item()})
    optimizer.step()
    return loss_sum.detach()

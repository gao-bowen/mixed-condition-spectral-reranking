from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from typing import Any

import torch
import torch.distributed as distributed
from tqdm.auto import tqdm


def initialize(device_name: str) -> dict[str, Any]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if device_name not in ("cpu", "cuda"):
        raise ValueError("Device must be cpu or cuda")
    device = (
        torch.device("cuda", local_rank)
        if device_name == "cuda"
        else torch.device("cpu")
    )
    if device_name == "cuda":
        torch.cuda.set_device(device)
    if world_size > 1:
        backend = "nccl" if device_name == "cuda" else "gloo"
        distributed.init_process_group(backend=backend, init_method="env://")
    return {
        "rank": rank,
        "world_size": world_size,
        "device": device,
        "is_main": rank == 0,
    }


def reduce_sum(value: torch.Tensor) -> torch.Tensor:
    result = value.detach().clone()
    if distributed.is_initialized():
        distributed.all_reduce(result, op=distributed.ReduceOp.SUM)
    return result


def global_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    numeric_mask = mask.to(dtype=values.dtype)
    local_sum = (values * numeric_mask).sum()
    state = torch.stack([local_sum.detach(), numeric_mask.sum()])
    global_state = reduce_sum(value=state)
    denominator = global_state[1].clamp_min(1)
    world_size = distributed.get_world_size() if distributed.is_initialized() else 1
    gradient_value = local_sum * world_size / denominator
    reported_value = global_state[0] / denominator
    return gradient_value + (reported_value - gradient_value).detach()


def progress(
    values: Iterable[Any], total: int, description: str, is_main: bool
) -> Iterator[Any]:
    if is_main:
        yield from tqdm(values, total=total, desc=description)
    else:
        yield from values


def finish() -> None:
    if distributed.is_initialized():
        distributed.destroy_process_group()

import logging
import os
from functools import lru_cache
from typing import List, Union

import torch
import torch.distributed as dist

logger = logging.getLogger("distributed")

# Backend is configurable via DIST_BACKEND env var: "nccl", "mpi", or "gloo"
BACKEND = os.environ.get("DIST_BACKEND", "nccl")


def _get_local_rank() -> int:
    """Resolve local rank from torchrun or MPI environment variables."""
    if "LOCAL_RANK" in os.environ:
        return int(os.environ["LOCAL_RANK"])
    if "OMPI_COMM_WORLD_LOCAL_RANK" in os.environ:
        return int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"])
    if "MPI_LOCALRANKID" in os.environ:
        return int(os.environ["MPI_LOCALRANKID"])
    return 0


def _has_launcher_env() -> bool:
    """Check if a distributed launcher (torchrun or MPI) set up env vars."""
    return any(
        var in os.environ
        for var in [
            "LOCAL_RANK",
            "OMPI_COMM_WORLD_RANK",
            "MPI_LOCALRANKID",
        ]
    )


@lru_cache()
def get_rank() -> int:
    return dist.get_rank()


@lru_cache()
def get_world_size() -> int:
    return dist.get_world_size()


def visible_devices() -> List[int]:
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        return [int(d) for d in os.environ["CUDA_VISIBLE_DEVICES"].split(",")]
    return list(range(torch.cuda.device_count()))


def set_device():
    logger.info(f"torch.cuda.device_count: {torch.cuda.device_count()}")
    logger.info(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}")

    local_rank = _get_local_rank()
    logger.info(f"local rank: {local_rank}")

    assert torch.cuda.is_available()

    if torch.cuda.device_count() == 1:
        torch.cuda.set_device(0)
        return

    logger.info(f"Set cuda device to {local_rank}")
    assert 0 <= local_rank < torch.cuda.device_count(), (
        local_rank,
        torch.cuda.device_count(),
    )
    torch.cuda.set_device(local_rank)


def avg_aggregate(metric: Union[float, int]) -> Union[float, int]:
    buffer = torch.tensor([metric], dtype=torch.float32, device="cuda")
    dist.all_reduce(buffer, op=dist.ReduceOp.SUM)
    return buffer[0].item() / get_world_size()


def is_torchrun() -> bool:
    return "TORCHELASTIC_RESTART_COUNT" in os.environ


def is_mpi() -> bool:
    return BACKEND == "mpi" or "OMPI_COMM_WORLD_RANK" in os.environ

"""
Core utility functions for Microtron.

This module provides basic utilities for distributed training,
random seed management, and other common operations.
"""

import os
import random
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist


def set_random_seed(seed: int) -> None:
    """
    Set random seed for reproducibility across Python, NumPy, and PyTorch.
    
    Args:
        seed: Random seed value to set
        
    Example:
        >>> set_random_seed(42)
        >>> # All random operations will now be deterministic
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Make CuDNN deterministic
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_rank(group: Optional[dist.ProcessGroup] = None) -> int:
    """
    Get the rank of the current process in the distributed group.
    
    Args:
        group: Process group to query. If None, uses the default group.
        
    Returns:
        Rank of the current process. Returns 0 if not in distributed mode.
        
    Example:
        >>> rank = get_rank()
        >>> print(f"I am rank {rank}")
    """
    if not dist.is_available():
        return 0
    
    if not dist.is_initialized():
        return 0
    
    return dist.get_rank(group=group)


def get_world_size(group: Optional[dist.ProcessGroup] = None) -> int:
    """
    Get the total number of processes in the distributed group.
    
    Args:
        group: Process group to query. If None, uses the default group.
        
    Returns:
        Total number of processes. Returns 1 if not in distributed mode.
        
    Example:
        >>> world_size = get_world_size()
        >>> print(f"Training on {world_size} GPUs")
    """
    if not dist.is_available():
        return 1
    
    if not dist.is_initialized():
        return 1
    
    return dist.get_world_size(group=group)


def is_main_process(rank: Optional[int] = None) -> bool:
    """
    Check if the current process is the main process (rank 0).
    
    Args:
        rank: Rank to check. If None, uses the current process rank.
        
    Returns:
        True if this is the main process, False otherwise.
        
    Example:
        >>> if is_main_process():
        >>>     print("This only prints on rank 0")
    """
    if rank is None:
        rank = get_rank()
    return rank == 0


def get_local_rank() -> int:
    """
    Get the local rank of the current process (rank within the node).
    
    Returns:
        Local rank from environment variable or 0 if not set.
        
    Example:
        >>> local_rank = get_local_rank()
        >>> torch.cuda.set_device(local_rank)
    """
    return int(os.environ.get("LOCAL_RANK", 0))


def setup_device(local_rank: Optional[int] = None) -> torch.device:
    """
    Setup the device for training (CPU or CUDA).
    
    Args:
        local_rank: Local rank for device assignment. If None, auto-detects.
        
    Returns:
        torch.device object for the assigned device.
        
    Example:
        >>> device = setup_device()
        >>> model = model.to(device)
    """
    if local_rank is None:
        local_rank = get_local_rank()
    
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    
    return device

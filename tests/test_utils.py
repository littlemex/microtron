"""
Tests for microtron utility functions.
"""

import os
import torch
import pytest
from microtron.utils import (
    set_random_seed,
    get_rank,
    get_world_size,
    is_main_process,
    get_local_rank,
    setup_device,
)


def test_set_random_seed():
    """Test that setting random seed produces reproducible results."""
    seed = 42
    
    # Set seed and generate random numbers
    set_random_seed(seed)
    torch_random_1 = torch.rand(10)
    
    # Reset seed and generate again
    set_random_seed(seed)
    torch_random_2 = torch.rand(10)
    
    # Should be identical
    assert torch.allclose(torch_random_1, torch_random_2), "Random seed not working properly"


def test_get_rank_without_distributed():
    """Test get_rank returns 0 when not in distributed mode."""
    rank = get_rank()
    assert rank == 0, f"Expected rank 0 in non-distributed mode, got {rank}"


def test_get_world_size_without_distributed():
    """Test get_world_size returns 1 when not in distributed mode."""
    world_size = get_world_size()
    assert world_size == 1, f"Expected world_size 1 in non-distributed mode, got {world_size}"


def test_is_main_process():
    """Test is_main_process correctly identifies main process."""
    assert is_main_process(rank=0) is True
    assert is_main_process(rank=1) is False
    
    # Default should be True in non-distributed mode
    assert is_main_process() is True


def test_get_local_rank():
    """Test get_local_rank reads from environment or defaults to 0."""
    # Should default to 0
    local_rank = get_local_rank()
    assert local_rank == 0
    
    # Should read from environment if set
    os.environ["LOCAL_RANK"] = "3"
    local_rank = get_local_rank()
    assert local_rank == 3
    
    # Clean up
    del os.environ["LOCAL_RANK"]


def test_setup_device():
    """Test device setup."""
    device = setup_device()
    
    if torch.cuda.is_available():
        assert device.type == "cuda"
    else:
        assert device.type == "cpu"


def test_setup_device_with_local_rank():
    """Test device setup with specific local rank."""
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        device = setup_device(local_rank=1)
        assert device.type == "cuda"
        assert device.index == 1
    else:
        # Just check it doesn't crash
        device = setup_device(local_rank=0)
        assert device is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

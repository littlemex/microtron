"""
Microtron: A 3D parallelism training framework for LLMs

Microtron is designed for efficient large language model training with:
- Data Parallelism (DP)
- Tensor Parallelism (TP)  
- Pipeline Parallelism (PP)
"""

__version__ = "0.1.0"
__author__ = "Microtron Contributors"

from microtron.utils import set_random_seed, get_rank, get_world_size

__all__ = [
    "set_random_seed",
    "get_rank", 
    "get_world_size",
]

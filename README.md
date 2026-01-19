# Microtron

A minimalist 3D parallelism training framework for Large Language Models, designed for efficient training on 24GB GPUs.

## Features

- **3D Parallelism**: Data, Tensor, and Pipeline Parallelism
- **Memory Efficient**: Optimized for 1B parameter models on 24GB VRAM
- **Python-First**: Pure Python implementation, easy to understand and extend
- **Incremental Development**: Built step-by-step with clear milestones

## Installation

### Using uv (Recommended)

```bash
# Clone the repository
cd /work/microtron

# Install with uv
uv pip install -e .

# Install with development dependencies
uv pip install -e ".[dev]"

# Install all optional dependencies
uv pip install -e ".[all]"
```

### Using pip

```bash
pip install -e .
```

## Quick Start

```python
from microtron.utils import set_random_seed, get_rank, get_world_size

# Set random seed for reproducibility
set_random_seed(42)

# Check distributed setup
rank = get_rank()
world_size = get_world_size()
print(f"Rank {rank} of {world_size}")
```

## Project Structure

```
microtron/
├── src/microtron/          # Main package
│   ├── config/             # Configuration management
│   ├── data/               # Data loading and processing
│   ├── models/             # Model implementations
│   ├── nn/                 # Neural network components
│   ├── optim/              # Optimizers
│   ├── parallel/           # Parallelism implementations
│   │   ├── data_parallel/
│   │   ├── tensor_parallel/
│   │   └── pipeline_parallel/
│   ├── trainer/            # Training loop
│   └── utils.py            # Utility functions
├── tests/                  # Unit tests
├── examples/               # Example scripts
└── docs/                   # Documentation
```

## Development Roadmap

### Phase 0: Setup (Day 1-3) ✅
- [x] Project structure
- [x] Basic utilities
- [x] Configuration system
- [x] Logging system

### Phase 1: Single-GPU Transformer (Day 4-10)
- [ ] Attention mechanism
- [ ] MLP layers
- [ ] LayerNorm & RoPE
- [ ] Transformer block
- [ ] Basic Llama model

### Phase 2: Single-GPU Training (Day 11-17)
- [ ] Data loader
- [ ] Optimizer integration
- [ ] Training loop
- [ ] Checkpointing

### Phase 3: Data Parallelism (Day 18-24)
- [ ] DDP setup
- [ ] Distributed training
- [ ] Multi-GPU support

### Phase 4: Memory Optimizations (Day 25-31)
- [ ] Mixed precision training
- [ ] Gradient checkpointing
- [ ] Gradient accumulation

### Phase 5: Tensor Parallelism (Day 32-45)
- [ ] TP layers
- [ ] TP model implementation
- [ ] Communication optimization

### Phase 6: Pipeline Parallelism (Day 46-60)
- [ ] Layer partitioning
- [ ] 1F1B schedule
- [ ] Full 3D parallelism

See [IMPLEMENTATION_ROADMAP.md](IMPLEMENTATION_ROADMAP.md) for detailed daily tasks.

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=microtron tests/

# Run specific test
pytest tests/test_utils.py
```

## Contributing

Microtron is built incrementally. Each day focuses on implementing 1-2 functions:

1. Read the day's task in `IMPLEMENTATION_ROADMAP.md`
2. Implement the function(s)
3. Add simple tests
4. Verify it works
5. Move to next day

## License

Apache License 2.0

## Acknowledgments

Inspired by [nanotron](https://github.com/huggingface/nanotron) from Hugging Face.

## Current Status

**Day 1 Complete** ✅
- Project structure setup
- Basic utility functions (`set_random_seed`, `get_rank`, `get_world_size`)
- Installation configuration with uv support

**Next**: Day 2 - Configuration system

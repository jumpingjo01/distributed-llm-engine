# Distributed LLM Engine - Development Guidelines

## Project Structure

```
distributed-llm-engine/
├── src/distributed_llm_engine/
│   ├── __init__.py           # Package exports
│   ├── models.py             # Draft and Target model wrappers
│   ├── decoder.py            # Speculative decoding logic
│   ├── engine.py             # Main inference engine
│   ├── types.py              # Data types and schemas
│   └── utils.py              # Utility functions
├── tests/
│   ├── test_engine.py        # Unit tests
│   └── ...
├── examples/
│   ├── basic_example.py      # Basic usage example
│   └── ...
├── pyproject.toml            # Project metadata and dependencies
└── README.md                 # Project documentation
```

## Development Workflow

### Setup

```bash
# Activate conda environment
conda activate distributed-llm-env

# Install in development mode
pip install -e .

# Install development dependencies
pip install -e ".[dev]"
```

### Running Tests

```bash
pytest tests/ -v
pytest tests/test_engine.py -v --cov=src/distributed_llm_engine
```

### Code Quality

```bash
# Format code
black src/ tests/ examples/

# Lint
ruff check src/ tests/ examples/

# Type checking
mypy src/
```

### Running Examples

```bash
python examples/basic_example.py
```

## Key Concepts

### Draft-and-Verify Pipeline

1. **Draft Phase**: Small, fast model generates N candidate tokens
2. **Verification Phase**: Large model checks all candidates in parallel
3. **Acceptance Phase**: Accept tokens where models agree
4. **Rejection Phase**: If disagreement, sample from target and continue

### Performance Metrics

- **Token Acceptance Rate**: % of draft tokens accepted by target
- **Speedup Factor**: Time for 1 token / Time for multiple tokens
- **Throughput**: Tokens generated per second

## Future Enhancements

- [ ] Streaming output support
- [ ] Batch processing optimization
- [ ] Custom token acceptance strategies
- [ ] Caching mechanisms for KV pairs
- [ ] Quantization support for faster inference
- [ ] GPU memory optimization
- [ ] Distributed inference across multiple GPUs

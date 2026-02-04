# Distributed LLM Engine

A high-performance distributed language model interface engine implementing draft-and-verify (speculative decoding) architecture.

## Overview

This system accelerates LLM inference by combining:
- **Draft Model**: Small, fast model that generates candidate tokens
- **Target Model**: Large model that verifies multiple candidate tokens in parallel

The architecture achieves multi-token generation in the time it takes a standard model to generate a single token.

## Architecture

```
┌─────────────────────────────────────────────┐
│         Input Prompt                         │
└──────────────────┬──────────────────────────┘
                   │
                   ▼
        ┌──────────────────────┐
        │   Draft Model        │◄─── Fast candidate generation
        │   (Small, Fast)      │     (N candidate tokens)
        └──────────┬───────────┘
                   │
                   ▼
        ┌──────────────────────┐
        │  Candidate Tokens    │
        │  [t1, t2, ..., tN]   │
        └──────────┬───────────┘
                   │
                   ▼
        ┌──────────────────────┐
        │  Target Model        │◄─── Verify all candidates in one pass
        │  (Large, Accurate)   │     Via multi-token logit computation
        └──────────┬───────────┘
                   │
                   ▼
        ┌──────────────────────┐
        │ Accept/Reject Logic  │     Accept correct predictions
        │ & Token Selection    │     Reject & regenerate if wrong
        └──────────┬───────────┘
                   │
                   ▼
        ┌──────────────────────┐
        │   Output Tokens      │
        │   (Multiple Valid)   │
        └──────────────────────┘
```

## Key Components

1. **DraftModel**: Fast candidate token generation
2. **TargetModel**: Large model verification 
3. **SpeculativeDecoder**: Orchestrates draft-verify pipeline
4. **TokenAcceptor**: Verifies and accepts tokens
5. **Engine**: Main interface for inference

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/distributed-llm-engine.git
cd distributed-llm-engine

# Install in development mode
pip install -e .

# For development (includes testing and linting tools)
pip install -e ".[dev]"
```

## Usage

```python
from distributed_llm_engine import Engine

engine = Engine(
    draft_model="Qwen/Qwen2.5-0.5B",      # Small, fast draft model
    target_model="Qwen/Qwen2.5-7B",       # Large, accurate target model
    num_draft_tokens=5
)

output = engine.generate(
    prompt="The future of AI is",
    max_tokens=100
)

print(output)
```

## Performance

Expected speedups: 2-3x faster generation compared to standard sequential decoding.

## Development

- Python 3.10+
- PyTorch 2.0+
- Transformers library for model loading

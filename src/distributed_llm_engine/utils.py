"""
Utilities for the distributed LLM engine.
"""

from typing import List

import torch


def compute_entropy(logits: torch.Tensor) -> torch.Tensor:
    """
    Compute entropy of logits.

    Args:
        logits: Logits tensor of shape (batch_size, vocab_size)

    Returns:
        Entropy tensor of shape (batch_size,)
    """
    probs = torch.softmax(logits, dim=-1)
    entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=-1)
    return entropy


def sample_from_distribution(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """
    Sample tokens from logits with various strategies.

    Args:
        logits: Logits of shape (batch_size, vocab_size)
        temperature: Temperature for softmax (higher = more random)
        top_k: Keep only top k tokens (0 = keep all)
        top_p: Keep top p% of probability mass

    Returns:
        Sampled token IDs of shape (batch_size, 1)
    """
    scaled_logits = logits / max(temperature, 1e-5)

    if top_k > 0:
        top_k_values, _ = torch.topk(scaled_logits, k=top_k, dim=-1)
        min_value = top_k_values[..., -1, None]
        scaled_logits = torch.where(
            scaled_logits < min_value,
            torch.ones_like(scaled_logits) * float("-inf"),
            scaled_logits,
        )

    probs = torch.softmax(scaled_logits, dim=-1)

    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_indices_to_remove = cumsum_probs > top_p

        sorted_indices_to_remove[..., 0] = False
        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        probs[indices_to_remove] = 0
        probs = probs / probs.sum(dim=-1, keepdim=True)

    next_tokens = torch.multinomial(probs, num_samples=1)
    return next_tokens


def estimate_speedup(
    num_draft_tokens: int,
    acceptance_rate: float,
) -> float:
    """
    Estimate theoretical speedup from speculative decoding.

    Args:
        num_draft_tokens: Number of draft tokens generated per step
        acceptance_rate: Expected rate of token acceptance (0-1)

    Returns:
        Estimated speedup factor
    """
    # On average, we accept `num_draft_tokens * acceptance_rate` tokens
    # while only doing 1 target model forward pass
    avg_tokens_accepted = num_draft_tokens * acceptance_rate
    speedup = (1 + avg_tokens_accepted) / (1 + 1)  # 1 draft pass + 1 target pass
    return speedup

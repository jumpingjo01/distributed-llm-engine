"""
Data types and schemas for the distributed LLM engine.
"""

from dataclasses import dataclass
from typing import List, Optional

import torch


@dataclass
class TokenPrediction:
    """Represents a single token prediction from the draft model."""
    token_id: int
    logit: float
    probability: float


@dataclass
class DraftPrediction:
    """Represents a batch of draft predictions."""
    tokens: List[int]
    logits: torch.Tensor
    probabilities: torch.Tensor


@dataclass
class VerificationResult:
    """Result of target model verification of draft tokens."""
    accepted_tokens: List[int]
    rejected_at_position: Optional[int]  # Position where rejection occurred, None if all accepted
    target_logits: torch.Tensor
    target_probabilities: torch.Tensor
    num_accepted: int


@dataclass
class GenerationConfig:
    """Configuration for generation parameters."""
    max_tokens: int = 100
    num_draft_tokens: int = 5
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.0
    use_cache: bool = True
    seed: Optional[int] = None

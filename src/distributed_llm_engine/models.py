"""
Model wrappers for draft and target models.
"""

from abc import ABC, abstractmethod
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel


def sample_tokens(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """
    Sample tokens from logits with temperature and top-k/top-p sampling.

    Args:
        logits: Logits tensor of shape (batch_size, vocab_size)
        temperature: Temperature for sampling (higher = more random)
        top_k: Keep only top-k tokens (0 = keep all)
        top_p: Keep tokens until cumulative probability >= top_p (nucleus sampling)

    Returns:
        Sampled token IDs of shape (batch_size, 1)
    """
    # Apply temperature
    if temperature != 1.0:
        logits = logits / temperature

    # Apply top-k filtering
    if top_k > 0:
        top_k_values, _ = torch.topk(logits, k=min(top_k, logits.shape[-1]), dim=-1)
        min_value = top_k_values[..., -1, None]
        logits = torch.where(
            logits < min_value,
            torch.full_like(logits, float("-inf")),
            logits,
        )

    # Convert to probabilities
    probs = F.softmax(logits, dim=-1)

    # Apply top-p (nucleus) filtering
    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
        
        # Find where cumulative probability exceeds top_p
        sorted_indices_to_remove = cumsum_probs > top_p
        # Keep at least one token
        sorted_indices_to_remove[..., 0] = False
        
        # Create mask from sorted indices
        # Set probabilities to 0 for tokens to remove
        sorted_probs[sorted_indices_to_remove] = 0
        
        # Reconstruct probabilities in original order
        unsorted_mask = torch.zeros_like(probs)
        unsorted_mask.scatter_(-1, sorted_indices, sorted_probs)
        probs = unsorted_mask
        
        # Renormalize
        probs = probs / (probs.sum(dim=-1, keepdim=True) + 1e-10)

    # Sample from the distribution
    next_tokens = torch.multinomial(probs, num_samples=1)
    return next_tokens


class BaseModel(ABC):
    """Base class for draft and target models."""

    def __init__(self, model_name: str, device: str = "cpu"):
        """
        Initialize the model.

        Args:
            model_name: HuggingFace model identifier
            device: Device to load model on ("cuda" or "cpu")
        """
        self.model_name = model_name
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16 if device == "cuda" else torch.float32
        )
        # self.model.to(device)
        self.model.eval()

    @abstractmethod
    def generate_tokens(
        self,
        input_ids: torch.Tensor,
        num_tokens: int = 1,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate tokens and return token IDs and logits.

        Args:
            input_ids: Input token IDs
            num_tokens: Number of tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling parameter
            top_p: Top-p (nucleus) sampling parameter

        Returns:
            Tuple of (token_ids, logits)
        """
        pass

    def encode(self, text: str) -> torch.Tensor:
        """Encode text to token IDs."""
        return torch.tensor(
            self.tokenizer.encode(text, add_special_tokens=True), device=self.device
        ).unsqueeze(0)

    def decode(self, token_ids: torch.Tensor) -> str:
        """Decode token IDs to text."""
        return self.tokenizer.decode(token_ids[0], skip_special_tokens=True)


class DraftModel(BaseModel):
    """Fast, small model for generating candidate tokens."""

    def generate_tokens(
        self,
        input_ids: torch.Tensor,
        num_tokens: int = 5,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate candidate tokens quickly.

        Args:
            input_ids: Input token IDs of shape (batch_size, seq_len)
            num_tokens: Number of candidate tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling parameter
            top_p: Top-p (nucleus) sampling parameter

        Returns:
            Tuple of (token_ids, logits) where:
            - token_ids: shape (batch_size, num_tokens)
            - logits: shape (batch_size, num_tokens, vocab_size)
        """
        batch_size = input_ids.shape[0]
        device = input_ids.device

        all_tokens = []
        all_logits = []
        current_input = input_ids.clone()

        with torch.no_grad():
            for _ in range(num_tokens):
                outputs = self.model(current_input)
                logits = outputs.logits[:, -1, :]  # (batch_size, vocab_size)

                # Sample with temperature and top-k/top-p
                next_tokens = sample_tokens(logits, temperature, top_k, top_p)

                all_tokens.append(next_tokens)
                all_logits.append(logits.unsqueeze(1))

                # Append to input for next iteration
                current_input = torch.cat([current_input, next_tokens], dim=1)

        # Concatenate all predictions
        token_ids = torch.cat(all_tokens, dim=1)  # (batch_size, num_tokens)
        logits = torch.cat(all_logits, dim=1)  # (batch_size, num_tokens, vocab_size)

        return token_ids, logits


class TargetModel(BaseModel):
    """Large, accurate model for verifying candidate tokens."""

    def generate_tokens(
        self,
        input_ids: torch.Tensor,
        num_tokens: int = 5,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate tokens sequentially (slower but more accurate than draft model).

        Args:
            input_ids: Input token IDs of shape (batch_size, seq_len)
            num_tokens: Number of tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling parameter
            top_p: Top-p (nucleus) sampling parameter

        Returns:
            Tuple of (token_ids, logits) where:
            - token_ids: shape (batch_size, num_tokens)
            - logits: shape (batch_size, num_tokens, vocab_size)
        """
        batch_size = input_ids.shape[0]
        device = input_ids.device

        all_tokens = []
        all_logits = []
        current_input = input_ids.clone()

        with torch.no_grad():
            for _ in range(num_tokens):
                outputs = self.model(current_input)
                logits = outputs.logits[:, -1, :]  # (batch_size, vocab_size)

                # Sample with temperature and top-k/top-p
                next_tokens = sample_tokens(logits, temperature, top_k, top_p)

                all_tokens.append(next_tokens)
                all_logits.append(logits.unsqueeze(1))

                # Append to input for next iteration
                current_input = torch.cat([current_input, next_tokens], dim=1)

        # Concatenate all predictions
        token_ids = torch.cat(all_tokens, dim=1)  # (batch_size, num_tokens)
        logits = torch.cat(all_logits, dim=1)  # (batch_size, num_tokens, vocab_size)

        return token_ids, logits

    def verify_tokens(
        self, input_ids: torch.Tensor, candidate_tokens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Verify candidate tokens by computing logits for each position.

        Args:
            input_ids: Original input token IDs of shape (batch_size, seq_len)
            candidate_tokens: Candidate tokens to verify of shape (batch_size, num_candidates)

        Returns:
            Tuple of (accepted_tokens, logits) where:
            - accepted_tokens: shape (batch_size, num_accepted)
            - logits: Full logits for all positions
        """
        batch_size, num_candidates = candidate_tokens.shape
        device = input_ids.device

        # Build augmented input with all candidate tokens
        # Shape: (batch_size, seq_len + num_candidates)
        augmented_input = torch.cat([input_ids, candidate_tokens], dim=1)

        with torch.no_grad():
            outputs = self.model(augmented_input)
            logits = outputs.logits  # (batch_size, seq_len + num_candidates, vocab_size)

        # Extract logits at draft positions (after original input)
        seq_len = input_ids.shape[1]
        draft_position_logits = logits[:, seq_len : seq_len + num_candidates, :]

        return augmented_input, draft_position_logits

    def generate_single_token(
        self,
        input_ids: torch.Tensor,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate a single token from the target model.

        Args:
            input_ids: Input token IDs
            temperature: Sampling temperature
            top_k: Top-k sampling parameter
            top_p: Top-p (nucleus) sampling parameter

        Returns:
            Tuple of (token_id, logits)
        """
        with torch.no_grad():
            outputs = self.model(input_ids)
            logits = outputs.logits[:, -1, :]  # Get last position

        # Sample with temperature and top-k/top-p
        next_token = sample_tokens(logits, temperature, top_k, top_p)

        return next_token, logits

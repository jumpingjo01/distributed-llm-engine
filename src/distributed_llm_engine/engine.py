"""
Main engine interface for distributed LLM inference.
"""

from typing import Optional

import torch

from .decoder import SpeculativeDecoder
from .models import DraftModel, TargetModel
from .types import GenerationConfig


class Engine:
    """
    Main interface for the distributed LLM engine.

    Provides high-level API for generating text using draft-and-verify
    speculative decoding.
    """

    def __init__(
        self,
        draft_model: str,
        target_model: str,
        device: str = "cpu",
        num_draft_tokens: int = 5,
    ):
        """
        Initialize the distributed LLM engine.

        Args:
            draft_model: HuggingFace model ID for fast draft model
            target_model: HuggingFace model ID for large target model
            device: Device to load models on ("cuda" or "cpu")
            num_draft_tokens: Number of candidate tokens to generate per step
        """
        self.device = device if torch.cuda.is_available() else "cpu"
        
        print(f"Loading draft model: {draft_model}")
        self.draft_model = DraftModel(draft_model, device=self.device)
        
        print(f"Loading target model: {target_model}")
        self.target_model = TargetModel(target_model, device=self.device)
        
        self.decoder = SpeculativeDecoder(
            self.draft_model,
            self.target_model,
            vocab_size=self.draft_model.tokenizer.vocab_size,
        )
        self.num_draft_tokens = num_draft_tokens

    def generate(
        self,
        prompt: str,
        max_tokens: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        seed: Optional[int] = None,
    ) -> str:
        """
        Generate text from a prompt using speculative decoding.

        Args:
            prompt: Input text prompt
            max_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            seed: Random seed for reproducibility

        Returns:
            Generated text
        """
        if seed is not None:
            torch.manual_seed(seed)

        config = GenerationConfig(
            max_tokens=max_tokens,
            num_draft_tokens=self.num_draft_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
        )

        generated_text = self.decoder.decode(prompt, config)
        return generated_text

    def __repr__(self) -> str:
        return (
            f"Engine(draft_model={self.draft_model.model_name}, "
            f"target_model={self.target_model.model_name}, "
            f"device={self.device})"
        )

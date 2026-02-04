"""
Speculative decoding engine - orchestrates draft-and-verify pipeline.
"""

from typing import List, Tuple

import torch
import torch.nn.functional as F

from .models import DraftModel, TargetModel
from .types import GenerationConfig, VerificationResult

class SpeculativeDecoder:
    """
    Implements the draft-and-verify speculative decoding algorithm.

    Algorithm:
    1. Draft model generates N candidate tokens quickly
    2. Target model verifies all N tokens in a single forward pass
    3. Accept tokens where target model agrees with draft
    4. If any token rejected, re-sample from target and continue
    """

    def __init__(
        self,
        draft_model: DraftModel,
        target_model: TargetModel,
        vocab_size: int = 50257,
    ):
        """
        Initialize the decoder.

        Args:
            draft_model: Fast model for candidate generation
            target_model: Large model for verification
            vocab_size: Size of the vocabulary
        """
        self.draft_model = draft_model
        self.target_model = target_model
        self.vocab_size = vocab_size
        self.device = draft_model.device

    def verify_and_accept_tokens(
        self,
        input_ids: torch.Tensor,
        candidate_tokens: torch.Tensor,
        draft_logits: torch.Tensor,
        target_logits: torch.Tensor,
    ) -> VerificationResult:
        """
        Verify candidate tokens from draft model using target model.

        The verification process:
        - For each candidate token at position i
        - Check if target's probability of that token is >= threshold
        - If yes: accept, move to next position
        - If no: reject this and all subsequent candidates, break

        Args:
            input_ids: Original input token IDs
            candidate_tokens: Tokens from draft model
            draft_logits: Logits from draft model
            target_logits: Logits from target model for candidate positions

        Returns:
            VerificationResult with accepted tokens and metadata
        """
        batch_size, num_candidates = candidate_tokens.shape
        accepted_tokens = []
        rejected_at_position = None

        # Convert logits to probabilities
        draft_probs = F.softmax(draft_logits, dim=-1)
        target_probs = F.softmax(target_logits, dim=-1)

        for pos in range(num_candidates):
            draft_token = int(candidate_tokens[0, pos].item())

            # Get target probability for the draft token
            target_prob = target_probs[0, pos, draft_token].item()
            draft_prob = draft_probs[0, pos, draft_token].item()

            # Simple acceptance criterion: accept if target agrees strongly
            # More sophisticated: use rejection sampling threshold
            acceptance_threshold = 0.8

            if target_prob >= acceptance_threshold:
                accepted_tokens.append(draft_token)
            else:
                # Token rejected, sample from target instead
                rejected_at_position = pos
                # Sample from target distribution at rejection point
                target_dist = target_probs[0, pos]
                new_token = torch.multinomial(target_dist, num_samples=1).item()
                accepted_tokens.append(new_token)
                break

        return VerificationResult(
            accepted_tokens=accepted_tokens,
            rejected_at_position=rejected_at_position,
            target_logits=target_logits,
            target_probabilities=target_probs,
            num_accepted=len(accepted_tokens),
        )

    def decode_step(
        self,
        input_ids: torch.Tensor,
        config: GenerationConfig,
    ) -> Tuple[List[int], VerificationResult]:
        """
        Execute one speculative decoding step.

        Steps:
        1. Generate candidate tokens with draft model
        2. Verify with target model
        3. Accept and return generated tokens

        Args:
            input_ids: Current sequence token IDs
            config: Generation configuration

        Returns:
            Tuple of (generated_tokens, verification_result)
        """
        # Step 1: Generate candidate tokens from draft model
        candidate_tokens, draft_logits = self.draft_model.generate_tokens(
            input_ids,
            num_tokens=config.num_draft_tokens,
            temperature=config.temperature,
            top_k=config.top_k,
            top_p=config.top_p,
        )

        # Step 2: Verify candidates with target model
        augmented_input, target_logits = self.target_model.verify_tokens(
            input_ids, candidate_tokens
        )

        # Step 3: Accept tokens based on verification
        result = self.verify_and_accept_tokens(
            input_ids, candidate_tokens, draft_logits, target_logits
        )

        return result.accepted_tokens, result

    def decode(
        self,
        prompt: str,
        config: GenerationConfig,
    ) -> str:
        """
        Generate text using speculative decoding.

        Args:
            prompt: Input prompt text
            config: Generation configuration

        Returns:
            Generated text
        """
        # Encode prompt
        input_ids = self.draft_model.encode(prompt)
        generated_tokens = []

        for _ in range(0, config.max_tokens, config.num_draft_tokens):
            if input_ids.shape[1] >= config.max_tokens:
                break

            # Perform one speculative decoding step
            tokens, result = self.decode_step(input_ids, config)

            if not tokens:
                # No tokens generated, use target model to generate one
                next_token, _ = self.target_model.generate_single_token(
                    input_ids,
                    temperature=config.temperature,
                    top_k=config.top_k,
                    top_p=config.top_p,
                )
                tokens = [next_token.item()]

            generated_tokens.extend(tokens)

            # Append generated tokens to input for next iteration
            token_tensor = torch.tensor([tokens], device=self.device)
            input_ids = torch.cat([input_ids, token_tensor], dim=1)

        # Decode and return
        generated_text = self.draft_model.tokenizer.decode(
            generated_tokens, skip_special_tokens=True
        )

        return generated_text

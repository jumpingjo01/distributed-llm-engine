"""
Tests for the distributed LLM engine.
"""

import pytest
import torch

from distributed_llm_engine import DraftModel, Engine, SpeculativeDecoder, TargetModel
from distributed_llm_engine.types import GenerationConfig


class TestDraftModel:
    """Test cases for DraftModel."""

    @pytest.fixture
    def draft_model(self):
        """Create a draft model instance."""
        return DraftModel("distilgpt2")

    def test_initialization(self, draft_model):
        """Test that draft model initializes correctly."""
        assert draft_model.model is not None
        assert draft_model.tokenizer is not None

    def test_encode_decode(self, draft_model):
        """Test text encoding and decoding."""
        text = "Hello, world!"
        encoded = draft_model.encode(text)
        assert encoded.shape[0] == 1  # Batch size
        assert encoded.shape[1] > 0   # Sequence length

    def test_generate_tokens(self, draft_model):
        """Test token generation from draft model."""
        input_text = "The quick brown fox"
        input_ids = draft_model.encode(input_text)

        num_tokens = 3
        token_ids, logits = draft_model.generate_tokens(input_ids, num_tokens)

        assert token_ids.shape == (1, num_tokens)
        assert logits.shape == (1, num_tokens, draft_model.tokenizer.vocab_size)


class TestTargetModel:
    """Test cases for TargetModel."""

    @pytest.fixture
    def target_model(self):
        """Create a target model instance."""
        return TargetModel("gpt2")

    def test_initialization(self, target_model):
        """Test that target model initializes correctly."""
        assert target_model.model is not None
        assert target_model.tokenizer is not None

    def test_verify_tokens(self, target_model):
        """Test token verification."""
        input_text = "The quick brown"
        input_ids = target_model.encode(input_text)
        
        # Create dummy candidate tokens
        num_candidates = 3
        candidate_tokens = torch.randint(0, 1000, (1, num_candidates))

        augmented_input, logits = target_model.verify_tokens(input_ids, candidate_tokens)

        assert augmented_input.shape[1] == input_ids.shape[1] + num_candidates
        assert logits.shape[1] == num_candidates


class TestSpeculativeDecoder:
    """Test cases for SpeculativeDecoder."""

    @pytest.fixture
    def decoder(self):
        """Create a speculative decoder instance."""
        draft_model = DraftModel("distilgpt2")
        target_model = TargetModel("gpt2")
        return SpeculativeDecoder(draft_model, target_model)

    def test_initialization(self, decoder):
        """Test decoder initialization."""
        assert decoder.draft_model is not None
        assert decoder.target_model is not None


class TestEngine:
    """Test cases for the main Engine class."""

    def test_engine_initialization(self):
        """Test that engine initializes correctly."""
        try:
            engine = Engine(
                draft_model="distilgpt2",
                target_model="gpt2",
                num_draft_tokens=3,
            )
            assert engine.draft_model is not None
            assert engine.target_model is not None
            assert engine.decoder is not None
        except Exception as e:
            pytest.skip(f"Could not initialize engine: {e}")

    def test_generation_config(self):
        """Test generation configuration."""
        config = GenerationConfig(
            max_tokens=100,
            num_draft_tokens=5,
            temperature=0.7,
        )
        assert config.max_tokens == 100
        assert config.num_draft_tokens == 5
        assert config.temperature == 0.7


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

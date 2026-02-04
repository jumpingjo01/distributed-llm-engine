"""
Basic usage example of the distributed LLM engine.
"""

import sys
from distributed_llm_engine import Engine


def main():
    """Run a basic example of text generation with speculative decoding."""
    
    print("Initializing engine with Qwen models...")
    print("(This may take a few minutes on first run for downloading models)")
    sys.stdout.flush()
    
    # Initialize the engine with Qwen draft and target models
    engine = Engine(
        draft_model="Qwen/Qwen2.5-0.5B",    # Fast draft model
        target_model="Qwen/Qwen2.5-1.5B",     # Larger target model
        device="cpu",
        num_draft_tokens=5,
    )

    print(f"✓ Engine initialized: {engine}")
    print()

    # Example prompts
    prompts = [
        "The future of artificial intelligence is",
        "Once upon a time, there was",
        "Machine learning is a subset of",
    ]

    # Generate text for each prompt
    for i, prompt in enumerate(prompts, 1):
        print(f"[{i}/{len(prompts)}] Prompt: {prompt}")
        print("-" * 60)
        sys.stdout.flush()

        try:
            print("Generating...", end="", flush=True)
            output = engine.generate(
                prompt=prompt,
                max_tokens=50,
                temperature=0.7,
                top_p=0.9,
            )
            print(" ✓ Done!")
            print(f"Generated: {output}")
        except Exception as e:
            print(f" ✗ Error during generation: {e}")
            import traceback
            traceback.print_exc()

        print()

if __name__ == "__main__":
    main()

"""Inference script for testing finetuned Phi-2 Python code generator.

This script loads the Phi-2 base model with trained LoRA adapters and provides
an interactive interface for generating Python code from natural language instructions.

The model was trained on Python coding instructions and expects prompts in the
Alpaca format (Instruction/Input/Output sections).

Usage:
    python inference.py

Example:
    Enter instruction: Create a function to calculate factorial
    Enter input (optional):

    Generated Code:
    def factorial(n):
        if n == 0 or n == 1:
            return 1
        return n * factorial(n - 1)
"""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import PeftModel
from typing import Tuple


# Generation parameters
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.3
TOP_P = 0.95
REPETITION_PENALTY = 1.1


def load_model_and_tokenizer(
    adapter_path: str = "./output",
    base_model_path: str = "./models/microsoft_phi-2"
) -> Tuple[PeftModel, AutoTokenizer]:
    """Load the Phi-2 base model with LoRA adapters and tokenizer.

    This function loads the Phi-2 model with 4-bit quantization (same configuration
    as training) and applies the trained LoRA adapters for inference.

    Args:
        adapter_path: Path to directory containing LoRA adapters and tokenizer.
                     Default is "./output" where training saves the adapters.
        base_model_path: Path to local Phi-2 model directory.
                        Default is "./models/microsoft_phi-2" (downloaded model).
                        Use "microsoft/phi-2" to download from HuggingFace.

    Returns:
        Tuple of (model, tokenizer) ready for inference.

    Raises:
        FileNotFoundError: If paths don't exist or are missing required files.
        RuntimeError: If CUDA is not available or model loading fails.
    """
    print("\n" + "=" * 60)
    print("Loading model and adapters...")
    print("=" * 60 + "\n")

    try:
        # Configure 4-bit quantization (same as training)
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",  # NormalFloat 4-bit quantization
            bnb_4bit_compute_dtype=torch.float16,  # Compute in FP16
            bnb_4bit_use_double_quant=True,  # Double quantization for extra memory savings
        )

        print(f"📥 Loading Phi-2 base model from {base_model_path}...")
        print("   (Using local model - no download needed!)")
        # Load base Phi-2 model from local path
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            quantization_config=quantization_config,
            device_map="auto",  # Automatically use GPU
            trust_remote_code=True,  # Required for Phi-2's custom architecture
        )
        print("✓ Base model loaded\n")

        print(f"📥 Loading LoRA adapters from {adapter_path}...")
        # Load LoRA adapters from training output
        model = PeftModel.from_pretrained(base_model, adapter_path)
        print("✓ LoRA adapters loaded\n")

        print("📥 Loading tokenizer...")
        # Load tokenizer (saved with adapters during training)
        tokenizer = AutoTokenizer.from_pretrained(adapter_path)
        print("✓ Tokenizer loaded\n")

        # Set model to evaluation mode (disables dropout, etc.)
        model.eval()

        print("=" * 60)
        print("✓ Model ready for inference!")
        print(f"  Model: Phi-2 with finetuned LoRA adapters")
        print(f"  Device: {next(model.parameters()).device}")
        print("=" * 60 + "\n")

        return model, tokenizer

    except FileNotFoundError as e:
        print(f"\n❌ Error: Could not find adapter files at '{adapter_path}'")
        print("   Make sure you've run train.py successfully and adapters are saved.")
        raise
    except Exception as e:
        print(f"\n❌ Error loading model: {e}")
        print("   Troubleshooting:")
        print("   - Ensure CUDA is available: check nvidia-smi")
        print("   - Ensure you have enough VRAM (~2-3GB needed)")
        print("   - Check that adapter files exist in ./output/")
        raise


def format_prompt(instruction: str, input_text: str = "") -> str:
    """Format user input into the Alpaca prompt template.

    The model was trained on prompts in this exact format, so it's important
    to match it during inference.

    Args:
        instruction: The main task or instruction (e.g., "Create a function to...")
        input_text: Optional additional context or input data. Can be empty string.

    Returns:
        Formatted prompt string ready for tokenization.

    Example:
        >>> format_prompt("Create a factorial function", "")
        'Below is an instruction that describes a task. Write a response that appropriately completes the request.\\n\\n### Instruction:\\nCreate a factorial function\\n\\n### Input:\\n\\n\\n### Output:\\n'
    """
    # This matches the exact format used in training data
    prompt = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input_text}

### Output:
"""
    return prompt


def generate_code(
    model: PeftModel,
    tokenizer: AutoTokenizer,
    instruction: str,
    input_text: str = ""
) -> str:
    """Generate Python code from a natural language instruction.

    Args:
        model: The loaded model with LoRA adapters
        tokenizer: The tokenizer
        instruction: Natural language description of what code to generate
        input_text: Optional additional input/context

    Returns:
        Generated Python code as a string

    Example:
        >>> code = generate_code(model, tokenizer, "Create a factorial function")
        >>> print(code)
        def factorial(n):
            if n == 0 or n == 1:
                return 1
            return n * factorial(n - 1)
    """
    try:
        # Format the prompt using training template
        prompt = format_prompt(instruction, input_text)

        # Tokenize the prompt
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        # Generate with the model
        with torch.inference_mode():  # Faster inference, no gradients needed
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                repetition_penalty=REPETITION_PENALTY,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        # Decode the generated tokens
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract just the generated code (after "### Output:")
        if "### Output:" in generated_text:
            code = generated_text.split("### Output:")[-1].strip()
        else:
            # Fallback: take everything after the prompt
            code = generated_text[len(prompt):].strip()

        return code

    except RuntimeError as e:
        if "out of memory" in str(e):
            print("\n❌ CUDA out of memory!")
            print("   Try reducing MAX_NEW_TOKENS or closing other GPU applications.")
        raise


def main() -> None:
    """Main interactive loop for testing the model.

    Loads the model once, then allows user to test multiple prompts
    in an interactive REPL-style interface.
    """
    print("\n" + "=" * 60)
    print("Python Code Generator")
    print("Powered by Phi-2 with finetuned LoRA adapters")
    print("=" * 60)

    try:
        # Load model and tokenizer once
        model, tokenizer = load_model_and_tokenizer()

        print("Ready! Enter coding instructions to generate Python code.")
        print("Type 'quit' or 'exit' to stop, or press Ctrl+C.\n")

        # Interactive loop
        while True:
            print("-" * 60)

            # Get instruction from user
            instruction = input("Enter instruction (or 'quit' to exit): ").strip()

            # Check for exit commands
            if instruction.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break

            # Skip empty instructions
            if not instruction:
                print("Please enter an instruction.\n")
                continue

            # Get optional input
            input_text = input("Enter input (optional, press Enter to skip): ").strip()

            # Generate code
            print("\n⏳ Generating...\n")
            code = generate_code(model, tokenizer, instruction, input_text)

            # Display generated code
            print("=" * 60)
            print("Generated Code:")
            print("=" * 60)
            print(code)
            print("=" * 60 + "\n")

    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Goodbye!")
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")
        raise


if __name__ == "__main__":
    main()

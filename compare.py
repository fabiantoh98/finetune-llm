"""Comparison script to test base model vs finetuned model.

This script loads both the base Phi-2 model and the finetuned version,
then generates code from the same prompts to compare performance.

Usage:
    python compare.py
"""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import PeftModel
from typing import Tuple


# Generation parameters (same for both models for fair comparison)
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.3
TOP_P = 0.95
REPETITION_PENALTY = 1.1


def load_base_model(base_model_path: str = "./models/microsoft_phi-2") -> Tuple:
    """Load the base Phi-2 model without LoRA adapters.

    Args:
        base_model_path: Path to local Phi-2 model directory

    Returns:
        Tuple of (model, tokenizer) for base model
    """
    print("📥 Loading BASE Phi-2 model (before finetuning)...")

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(base_model_path)

    print("✓ Base model loaded\n")
    return model, tokenizer


def load_finetuned_model(
    base_model_path: str = "./models/microsoft_phi-2",
    adapter_path: str = "./output"
) -> Tuple:
    """Load the Phi-2 model with finetuned LoRA adapters.

    Args:
        base_model_path: Path to local Phi-2 model directory
        adapter_path: Path to directory containing LoRA adapters

    Returns:
        Tuple of (model, tokenizer) for finetuned model
    """
    print("📥 Loading FINETUNED Phi-2 model (with LoRA adapters)...")

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
    )

    # Load LoRA adapters
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(adapter_path)

    print("✓ Finetuned model loaded\n")
    return model, tokenizer


def format_prompt(instruction: str, input_text: str = "") -> str:
    """Format prompt in Alpaca template (same as training).

    Args:
        instruction: The coding task
        input_text: Optional additional context

    Returns:
        Formatted prompt string
    """
    prompt = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input_text}

### Output:
"""
    return prompt


def generate_code(model, tokenizer, instruction: str, input_text: str = "") -> str:
    """Generate Python code from instruction.

    Args:
        model: The model to use for generation
        tokenizer: The tokenizer
        instruction: Coding task description
        input_text: Optional additional context

    Returns:
        Generated code as string
    """
    prompt = format_prompt(instruction, input_text)

    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            repetition_penalty=REPETITION_PENALTY,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Extract code after "### Output:"
    if "### Output:" in generated_text:
        code = generated_text.split("### Output:")[-1].strip()
    else:
        code = generated_text[len(prompt):].strip()

    return code


def compare_models(
    base_model,
    base_tokenizer,
    finetuned_model,
    finetuned_tokenizer,
    instruction: str,
    input_text: str = ""
) -> None:
    """Generate code from both models and display side-by-side comparison.

    Args:
        base_model: Base Phi-2 model without adapters
        base_tokenizer: Base model tokenizer
        finetuned_model: Finetuned model with LoRA adapters
        finetuned_tokenizer: Finetuned model tokenizer
        instruction: The coding instruction
        input_text: Optional input context
    """
    print("\n" + "=" * 80)
    print(f"INSTRUCTION: {instruction}")
    if input_text:
        print(f"INPUT: {input_text}")
    print("=" * 80)

    # Generate from base model
    print("\n⏳ Generating from BASE model...")
    base_code = generate_code(base_model, base_tokenizer, instruction, input_text)

    # Generate from finetuned model
    print("⏳ Generating from FINETUNED model...")
    finetuned_code = generate_code(finetuned_model, finetuned_tokenizer, instruction, input_text)

    # Display comparison
    print("\n" + "=" * 80)
    print("COMPARISON RESULTS")
    print("=" * 80)

    print("\n" + "-" * 80)
    print("BASE MODEL OUTPUT (before finetuning):")
    print("-" * 80)
    print(base_code)

    print("\n" + "-" * 80)
    print("FINETUNED MODEL OUTPUT (after finetuning):")
    print("-" * 80)
    print(finetuned_code)

    print("\n" + "=" * 80 + "\n")


def main() -> None:
    """Main function for interactive comparison."""
    print("\n" + "=" * 80)
    print("MODEL COMPARISON: Base vs Finetuned")
    print("Compare Phi-2 before and after finetuning on Python code instructions")
    print("=" * 80 + "\n")

    print("💡 SUGGESTED TEST PROMPTS:")
    print("-" * 80)
    print("1. Create a function to calculate factorial")
    print("2. Write a function to reverse a string")
    print("3. Create a function to find the maximum value in a list")
    print("4. Write a function to check if a number is prime")
    print("5. Create a function to remove duplicates from a list")
    print("-" * 80 + "\n")

    try:
        # Load both models
        print("Loading both models (this may take ~1 minute)...\n")
        base_model, base_tokenizer = load_base_model()
        finetuned_model, finetuned_tokenizer = load_finetuned_model()

        print("✓ Both models loaded and ready!")
        print(f"✓ VRAM usage: Check with nvidia-smi (should be ~5GB)\n")
        print("Enter coding instructions to compare outputs.")
        print("Type 'quit' or 'exit' to stop.\n")

        # Interactive loop
        while True:
            print("-" * 80)
            instruction = input("Enter instruction (or 'quit' to exit): ").strip()

            if instruction.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break

            if not instruction:
                print("Please enter an instruction.\n")
                continue

            input_text = input("Enter input (optional, press Enter to skip): ").strip()

            # Compare both models
            compare_models(
                base_model,
                base_tokenizer,
                finetuned_model,
                finetuned_tokenizer,
                instruction,
                input_text
            )

    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Goodbye!")
    except RuntimeError as e:
        if "out of memory" in str(e):
            print("\n❌ CUDA out of memory!")
            print("   Your GPU doesn't have enough VRAM to load both models.")
            print("   Try using inference.py to test one model at a time instead.")
        else:
            raise
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")
        raise


if __name__ == "__main__":
    main()

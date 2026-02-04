"""Script to download models for offline training.

Run this script while you have internet access to download models locally.
Once downloaded, you can train offline by pointing to the local path.
"""

from pathlib import Path
from typing import Optional

from transformers import AutoModelForCausalLM, AutoTokenizer


def download_model(
    model_name: str,
    save_path: str = "./models",
    use_auth_token: Optional[str] = None
) -> str:
    """Download a model and tokenizer from HuggingFace.

    Args:
        model_name: HuggingFace model identifier (e.g., "microsoft/phi-2")
        save_path: Local directory to save the model
        use_auth_token: HuggingFace token for gated models (like Llama)

    Returns:
        Path where the model was saved
    """
    print(f"\n{'=' * 60}")
    print(f"Downloading: {model_name}")
    print(f"{'=' * 60}\n")

    # Create save directory with sanitized model name
    # Replace "/" with "_" for filesystem compatibility
    model_folder = model_name.replace("/", "_")
    save_dir = Path(save_path) / model_folder
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"📁 Save location: {save_dir.absolute()}\n")

    # Download tokenizer
    print("📥 Downloading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        token=use_auth_token
    )
    tokenizer.save_pretrained(str(save_dir))
    print("✓ Tokenizer downloaded\n")

    # Download model (without loading to GPU to save memory)
    print("📥 Downloading model weights (this may take a while)...")
    print("   Tip: Model size varies - Phi-2 ~5GB, Mistral-7B ~14GB\n")

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        token=use_auth_token,
        device_map=None,  # Don't load to GPU yet
        low_cpu_mem_usage=True  # Use less RAM during download
    )
    model.save_pretrained(str(save_dir))
    print("✓ Model weights downloaded\n")

    print(f"{'=' * 60}")
    print(f"✓ Successfully downloaded to: {save_dir.absolute()}")
    print(f"{'=' * 60}\n")

    return str(save_dir)


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("MODEL DOWNLOAD FOR OFFLINE TRAINING")
    print("=" * 60)
    print("\nThis script downloads models to your local disk.")
    print("After downloading, you can train offline.\n")

    # Recommended models for 7GB VRAM
    models_to_download = []

    print("RECOMMENDED MODELS FOR 7GB VRAM:\n")
    print("1. Phi-2 (2.7B params) - Recommended")
    print("   - Size: ~5GB")
    print("   - Speed: Fast training")
    print("   - Quality: Good for most tasks")
    print("   - VRAM with 4-bit: ~3GB\n")

    print("2. TinyLlama (1.1B params) - Good for learning")
    print("   - Size: ~2GB")
    print("   - Speed: Very fast")
    print("   - Quality: Decent for simple tasks")
    print("   - VRAM with 4-bit: ~1.5GB\n")

    print("3. Mistral-7B (7B params) - Advanced")
    print("   - Size: ~14GB")
    print("   - Speed: Slower training")
    print("   - Quality: Excellent")
    print("   - VRAM with 4-bit: ~4.5GB\n")

    # Download Phi-2 by default (best balance for learning)
    print("=" * 60)
    print("DOWNLOADING PHI-2 (Recommended for your setup)")
    print("=" * 60)

    try:
        phi2_path = download_model("microsoft/phi-2")

        print("\n📝 NEXT STEPS:")
        print(f"1. Update config.py to use the local path:")
        print(f'   model_config.model_name = "{phi2_path}"')
        print("\n2. Now you can train offline!")

    except Exception as e:
        print(f"\n❌ Error downloading model: {e}")
        print("\nTroubleshooting:")
        print("- Check your internet connection")
        print("- Ensure you have enough disk space (~5GB)")
        print("- For gated models (Llama), you need HuggingFace token")

    # Uncomment below to download other models
    print("\n" + "=" * 60)
    print("OPTIONAL: Download more models")
    print("=" * 60)
    print("\nTo download TinyLlama, uncomment in the script:")
    print('# download_model("TinyLlama/TinyLlama-1.1B-Chat-v1.0")')
    print("\nTo download Mistral-7B, uncomment in the script:")
    print('# download_model("mistralai/Mistral-7B-v0.1")')

    # Uncomment to download additional models:
    # download_model("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    # download_model("mistralai/Mistral-7B-v0.1")

    # For Llama 2 (requires HuggingFace token):
    # token = "hf_YOUR_TOKEN_HERE"
    # download_model("meta-llama/Llama-2-7b-hf", use_auth_token=token)

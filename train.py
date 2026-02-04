"""Main training script for fine-tuning LLMs with LoRA/QLoRA.

This script handles the complete training pipeline:
1. Load model with quantization
2. Add LoRA adapters
3. Load and tokenize dataset
4. Train the model
5. Save the fine-tuned adapters
"""

import torch
from datasets import load_dataset, load_from_disk
from pathlib import Path
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)

from config import (
    ModelConfig,
    LoRAConfig,
    TrainingConfig,
    DataConfig,
    model_config,
    lora_config,
    training_config,
    data_config,
)


def load_model_and_tokenizer(config: ModelConfig) -> tuple:
    """Load model and tokenizer with optional quantization.

    This function:
    1. Configures 4-bit or 8-bit quantization if requested
    2. Loads the tokenizer
    3. Loads the model with quantization applied
    4. Prepares model for training with quantization

    Args:
        config: Model configuration from config.py

    Returns:
        Tuple of (model, tokenizer)
    """
    print(f"\n{'=' * 60}")
    print(f"Loading model: {config.model_name}")
    print(f"{'=' * 60}\n")

    # Configure quantization (if enabled)
    quantization_config = None
    if config.use_4bit:
        print("⚙️  Using 4-bit quantization (QLoRA)")
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",  # NormalFloat 4-bit
            bnb_4bit_compute_dtype=torch.float16,  # Compute in FP16
            bnb_4bit_use_double_quant=True,  # Double quantization for extra savings
        )
    elif config.use_8bit:
        print("⚙️  Using 8-bit quantization")
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=True,
        )
    else:
        print("⚙️  Loading model without quantization (FP16)")

    # Load tokenizer
    print("📥 Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name,
        trust_remote_code=config.trust_remote_code,
    )

    # Set pad token if not exists (needed for batching)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print("   Set pad_token = eos_token")

    # Load model
    print("📥 Loading model weights...")
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        quantization_config=quantization_config,
        device_map="auto",  # Automatically distribute to GPU
        trust_remote_code=config.trust_remote_code,
    )

    # Prepare model for k-bit training
    # This enables gradient checkpointing and other optimizations
    if config.use_4bit or config.use_8bit:
        print("🔧 Preparing model for k-bit training...")
        model = prepare_model_for_kbit_training(model)

    print("✓ Model and tokenizer loaded successfully\n")
    return model, tokenizer


def setup_lora(model, config: LoRAConfig):
    """Add LoRA adapters to the model.

    This function:
    1. Creates LoRA configuration
    2. Applies LoRA adapters to specified layers
    3. Shows trainable parameter count

    Args:
        model: Base model (potentially quantized)
        config: LoRA configuration from config.py

    Returns:
        Model with LoRA adapters attached
    """
    print(f"{'=' * 60}")
    print("Setting up LoRA adapters")
    print(f"{'=' * 60}\n")

    # Create LoRA configuration
    peft_config = LoraConfig(
        r=config.r,
        lora_alpha=config.lora_alpha,
        target_modules=config.target_modules,
        lora_dropout=config.lora_dropout,
        bias=config.bias,
        task_type=config.task_type,
    )

    print(f"⚙️  LoRA Configuration:")
    print(f"   Rank (r): {config.r}")
    print(f"   Alpha: {config.lora_alpha}")
    print(f"   Target modules: {config.target_modules}")
    print(f"   Dropout: {config.lora_dropout}\n")

    # Add LoRA adapters to model
    model = get_peft_model(model, peft_config)

    # Print trainable parameters
    print("📊 Trainable Parameters:")
    model.print_trainable_parameters()
    print()

    return model


def load_and_prepare_data(
    tokenizer,
    config: DataConfig,
    max_seq_length: int = 512
):
    """Load and tokenize dataset.

    This function:
    1. Loads dataset from disk or HuggingFace
    2. Tokenizes text into input IDs
    3. Creates labels for training
    4. Returns ready-to-train dataset

    Args:
        tokenizer: Tokenizer instance
        config: Data configuration from config.py
        max_seq_length: Maximum sequence length in tokens

    Returns:
        Tokenized dataset ready for training
    """
    print(f"{'=' * 60}")
    print("Loading and preparing dataset")
    print(f"{'=' * 60}\n")

    print(f"📂 Dataset path: {config.dataset_path}")

    # Load dataset
    dataset_path = Path(config.dataset_path)
    if dataset_path.exists() and dataset_path.is_dir():
        # Load from local disk (for offline training)
        print("📥 Loading from local disk...")
        dataset = load_from_disk(str(dataset_path))
    else:
        # Load from HuggingFace (requires internet)
        print("📥 Loading from HuggingFace Hub...")
        dataset = load_dataset(
            config.dataset_path,
            config.dataset_name,
            split=config.train_split
        )

    # If dataset is a DatasetDict, get the train split
    if hasattr(dataset, 'keys'):
        split_name = config.train_split if config.train_split in dataset else 'train'
        dataset = dataset[split_name]
        print(f"   Using split: {split_name}")

    print(f"   Total examples: {len(dataset)}")
    print(f"   Columns: {dataset.column_names}")

    # Create train/test split (90/10)
    print(f"\n📊 Creating train/test split (90/10)...")
    split_dataset = dataset.train_test_split(test_size=0.1, seed=42)
    train_data = split_dataset['train']
    test_data = split_dataset['test']

    print(f"   Training examples: {len(train_data)}")
    print(f"   Test examples: {len(test_data)}\n")

    def tokenize_function(examples):
        """Tokenize text examples.

        This converts text into token IDs that the model understands.
        For causal language modeling, labels are the same as input_ids
        (the model learns to predict the next token).
        """
        # Get text from the appropriate column
        texts = examples[config.text_column]

        # Tokenize
        tokenized = tokenizer(
            texts,
            truncation=True,  # Cut off if too long
            max_length=max_seq_length,
            padding="max_length",  # Pad to max_length
            return_tensors=None,
        )

        # For causal LM, labels are the same as input_ids
        # The model learns to predict token[i+1] given tokens[0:i]
        tokenized["labels"] = tokenized["input_ids"].copy()

        return tokenized

    # Tokenize dataset
    print("🔄 Tokenizing train dataset...")
    tokenized_train = train_data.map(
        tokenize_function,
        batched=True,
        remove_columns=train_data.column_names,
        desc="Tokenizing train",
    )

    print("🔄 Tokenizing test dataset...")
    tokenized_test = test_data.map(
        tokenize_function,
        batched=True,
        remove_columns=test_data.column_names,
        desc="Tokenizing test",
    )

    print(f"✓ Datasets tokenized successfully")
    print(f"   Train: {len(tokenized_train)} examples")
    print(f"   Test: {len(tokenized_test)} examples\n")

    return tokenized_train, tokenized_test


def train(
    model_cfg: ModelConfig = model_config,
    lora_cfg: LoRAConfig = lora_config,
    train_cfg: TrainingConfig = training_config,
    data_cfg: DataConfig = data_config,
) -> None:
    """Main training function.

    This orchestrates the entire training process:
    1. Load model and tokenizer
    2. Setup LoRA
    3. Load and prepare data
    4. Configure training arguments
    5. Train the model
    6. Save results

    Args:
        model_cfg: Model configuration
        lora_cfg: LoRA configuration
        train_cfg: Training configuration
        data_cfg: Data configuration
    """
    print("\n" + "=" * 60)
    print("LLM FINE-TUNING WITH LORA/QLORA")
    print("=" * 60)

    # Step 1: Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(model_cfg)

    # Step 2: Setup LoRA adapters
    model = setup_lora(model, lora_cfg)

    # Step 3: Load and prepare data
    train_dataset, test_dataset = load_and_prepare_data(
      tokenizer,
      data_cfg,
      max_seq_length=train_cfg.max_seq_length
  )

    # Step 4: Setup training arguments
    print(f"{'=' * 60}")
    print("Configuring training")
    print(f"{'=' * 60}\n")

    training_args = TrainingArguments(
        output_dir=train_cfg.output_dir,
        num_train_epochs=train_cfg.num_train_epochs,
        per_device_train_batch_size=train_cfg.per_device_train_batch_size,
        gradient_accumulation_steps=train_cfg.gradient_accumulation_steps,
        learning_rate=train_cfg.learning_rate,
        max_grad_norm=train_cfg.max_grad_norm,
        warmup_steps=train_cfg.warmup_steps,
        logging_steps=train_cfg.logging_steps,
        eval_strategy="steps",
        eval_steps=train_cfg.logging_steps,
        save_steps=train_cfg.save_steps,
        save_total_limit=train_cfg.save_total_limit,
        fp16=train_cfg.fp16,
        optim=train_cfg.optim,
        logging_dir=f"{train_cfg.output_dir}/logs",
        report_to=["tensorboard"],  # Log to TensorBoard
        remove_unused_columns=False,
    )

    print(f"⚙️  Training Configuration:")
    print(f"   Epochs: {train_cfg.num_train_epochs}")
    print(f"   Batch size: {train_cfg.per_device_train_batch_size}")
    print(f"   Gradient accumulation: {train_cfg.gradient_accumulation_steps}")
    print(f"   Effective batch size: {train_cfg.per_device_train_batch_size * train_cfg.gradient_accumulation_steps}")
    print(f"   Learning rate: {train_cfg.learning_rate}")
    print(f"   Max sequence length: {train_cfg.max_seq_length}")
    print(f"   FP16: {train_cfg.fp16}")
    print(f"   Output dir: {train_cfg.output_dir}\n")

    # Step 5: Initialize trainer
    trainer = Trainer(
      model=model,
      args=training_args,
      train_dataset=train_dataset,
      eval_dataset=test_dataset,
  )

    # Step 6: Train!
    print(f"{'=' * 60}")
    print("Starting training...")
    print(f"{'=' * 60}\n")

    # Calculate total steps
    total_steps = (len(train_dataset) // train_cfg.per_device_train_batch_size // train_cfg.gradient_accumulation_steps) * train_cfg.num_train_epochs
    print(f"📊 Training will run for {total_steps} steps\n")

    trainer.train()

    # Step 7: Save final model
    print(f"\n{'=' * 60}")
    print("Saving model")
    print(f"{'=' * 60}\n")

    final_output = train_cfg.output_dir
    trainer.save_model(final_output)
    tokenizer.save_pretrained(final_output)

    print(f"✓ Model saved to: {final_output}")
    print(f"\n{'=' * 60}")
    print("Training complete!")
    print(f"{'=' * 60}\n")

    print("📝 Next steps:")
    print("   1. Check TensorBoard: tensorboard --logdir ./output/logs")
    print("   2. Test your model: python inference.py")
    print(f"   3. LoRA adapters saved in: {final_output}")


if __name__ == "__main__":
    # Check CUDA availability
    print("\n" + "=" * 60)
    print("SYSTEM CHECK")
    print("=" * 60 + "\n")

    if torch.cuda.is_available():
        print(f"✓ GPU detected: {torch.cuda.get_device_name(0)}")
        print(f"✓ CUDA version: {torch.version.cuda}")
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"✓ Total VRAM: {total_memory:.2f} GB")

        # Check available memory
        torch.cuda.empty_cache()
        allocated = torch.cuda.memory_allocated(0) / 1e9
        reserved = torch.cuda.memory_reserved(0) / 1e9
        print(f"✓ Available VRAM: ~{total_memory - reserved:.2f} GB\n")
    else:
        print("⚠️  WARNING: No GPU detected!")
        print("   Training on CPU will be VERY slow.")
        print("   Make sure CUDA is installed and working.\n")

    # Run training with default configs
    train()

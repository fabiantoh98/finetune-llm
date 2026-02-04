"""Configuration settings for LLM fine-tuning.

This module defines all hyperparameters and settings for finetuning.
Modify these values to experiment with different configurations.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    """Model configuration parameters.

    Attributes:
        model_name: HuggingFace model identifier or local path to downloaded model
        use_4bit: Whether to use 4-bit quantization (QLoRA) - recommended for 7GB VRAM
        use_8bit: Whether to use 8-bit quantization (alternative, uses more VRAM)
        trust_remote_code: Allow custom model code (needed for some models like Phi)
    """
    model_name: str = "microsoft/phi-2"
    use_4bit: bool = True
    use_8bit: bool = False
    trust_remote_code: bool = True


@dataclass
class LoRAConfig:
    """LoRA (Low-Rank Adaptation) configuration.

    Attributes:
        r: LoRA rank - size of the low-rank matrices (higher = more parameters)
           Typical values: 8 (fast/small), 16 (balanced), 32 (expressive/large)
        lora_alpha: LoRA scaling parameter - typically set to 2x the rank
                    Controls how much the LoRA adapters influence the output
        target_modules: Which model layers to apply LoRA to
                       Common: attention projections (q, k, v, o)
        lora_dropout: Dropout probability for LoRA layers (prevents overfitting)
        bias: Bias training strategy - "none" means don't train bias parameters
        task_type: Type of task - "CAUSAL_LM" for text generation/completion
    """
    r: int = 16
    lora_alpha: int = 32
    target_modules: list[str] = field(default_factory=lambda: [
        "q_proj",   # Query projection in attention
        "k_proj",   # Key projection in attention
        "v_proj",   # Value projection in attention
        "o_proj",   # Output projection in attention
    ])
    lora_dropout: float = 0.05
    bias: str = "none"
    task_type: str = "CAUSAL_LM"


@dataclass
class TrainingConfig:
    """Training hyperparameters.

    Attributes:
        output_dir: Directory where model checkpoints will be saved
        num_train_epochs: Number of complete passes through the training data
        per_device_train_batch_size: Batch size per GPU (set to 1 for 7GB VRAM)
        gradient_accumulation_steps: Accumulate gradients over N steps before updating
                                    Effective batch size = batch_size × accumulation_steps
        learning_rate: Initial learning rate for optimizer
        max_grad_norm: Maximum gradient norm for clipping (prevents exploding gradients)
        warmup_steps: Number of steps to warm up learning rate from 0 to learning_rate
        logging_steps: Log training metrics every N steps
        save_steps: Save checkpoint every N steps
        save_total_limit: Maximum number of checkpoints to keep (saves disk space)
        fp16: Use mixed precision training (faster, less memory)
        optim: Optimizer type - "paged_adamw_8bit" is memory-efficient
        max_seq_length: Maximum sequence length in tokens (shorter = less VRAM)
    """
    output_dir: str = "./output"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    max_grad_norm: float = 0.3
    warmup_steps: int = 100
    logging_steps: int = 1000
    save_steps: int = 500
    save_total_limit: int = 3
    fp16: bool = True
    optim: str = "paged_adamw_8bit"
    max_seq_length: int = 512


@dataclass
class DataConfig:
    """Data configuration.

    Attributes:
        dataset_path: Path to dataset (local directory or HuggingFace dataset name)
        dataset_name: Specific dataset configuration if using HuggingFace
        train_split: Name of the training split in the dataset
        test_split: Name of the test/validation split
        text_column: Column name containing the text data to train on
        instruction_column: Column containing instructions (for instruction-following)
        output_column: Column containing expected outputs (for instruction-following)
    """
    dataset_path: str = "./data/iamtarun_python_code_instructions_18k_alpaca/"
    dataset_name: Optional[str] = None
    train_split: str = "train"
    test_split: str = "test"
    text_column: str = "prompt"
    instruction_column: Optional[str] = None
    output_column: Optional[str] = None


# Create default configuration instances
model_config = ModelConfig()
lora_config = LoRAConfig()
training_config = TrainingConfig()
data_config = DataConfig()

# LLM Fine-tuning with QLoRA

A hands-on project for learning how to fine-tune large language models on consumer hardware with limited VRAM (7GB).

## What This Project Covers

| Concept | Description |
|---------|-------------|
| QLoRA | 4-bit quantization + Low-Rank Adaptation for memory-efficient training |
| LoRA Configuration | Understanding rank, alpha, target modules, and their effects |
| Dataset Preparation | Downloading, formatting, and tokenizing instruction datasets |
| Training Pipeline | Using HuggingFace Transformers + PEFT for fine-tuning |
| Evaluation | BLEU score, syntax validation, exact match metrics |
| Error Analysis | Investigating model failures and improvement areas |

## Project Structure

```
finetune-llm/
├── config.py           # All hyperparameters and settings
├── download_model.py   # Download base model for offline use
├── prepare_data.py     # Download and prepare datasets
├── train.py            # Main fine-tuning script
├── inference.py        # Interactive code generation
├── evaluate.py         # Compare base vs fine-tuned model
├── compare.py          # Side-by-side model comparison
├── error_analysis.ipynb # Jupyter notebook for analyzing results
├── pyproject.toml      # Dependencies (managed with uv)
└── uv.lock             # Locked dependencies
```

## Requirements

- Python 3.10+
- NVIDIA GPU with 7GB+ VRAM
- CUDA 12.1+

## Setup

1. **Clone the repository**
   ```bash
   git clone <repo-url>
   cd finetune-llm
   ```

2. **Create virtual environment with uv**
   ```bash
   uv venv
   source .venv/bin/activate  # Linux/Mac
   # or
   .venv\Scripts\activate     # Windows
   ```

3. **Install dependencies**
   ```bash
   uv sync
   ```

4. **Download the base model**
   ```bash
   python download_model.py
   ```

5. **Prepare the dataset**
   ```bash
   python prepare_data.py
   ```

## Usage

### Train the Model

```bash
python train.py
```

This will:
- Load Phi-2 with 4-bit quantization
- Apply LoRA adapters to attention layers
- Train on Python code instructions dataset
- Save adapters to `./output/`

Monitor training with TensorBoard:
```bash
tensorboard --logdir ./output/logs
```

### Test the Fine-tuned Model

```bash
python inference.py
```

Interactive prompt example:
```
Enter instruction: Create a function to check if a number is prime
Enter input (optional):

Generated Code:
def is_prime(n):
    if n < 2:
        return False
    for i in range(2, int(n**0.5) + 1):
        if n % i == 0:
            return False
    return True
```

### Evaluate Performance

```bash
python evaluate.py
```

Compares base model vs fine-tuned model on held-out test set using:
- BLEU score (n-gram similarity)
- Exact match rate
- Syntax correctness (valid Python)
- Token overlap

## Key Configurations

Edit `config.py` to experiment with different settings:

```python
# LoRA settings
r = 16              # LoRA rank (8, 16, 32)
lora_alpha = 32     # Scaling factor (typically 2x rank)
target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]

# Training settings
learning_rate = 2e-4
num_train_epochs = 3
max_seq_length = 512
per_device_train_batch_size = 1
gradient_accumulation_steps = 4  # Effective batch size = 4
```

## Results

Evaluated on **1,862 held-out test examples** (10% split, never seen during training):

**Alpaca Format** (same format as training data):

| Metric | Base Model | Fine-tuned | Improvement |
|--------|------------|------------|-------------|
| BLEU Score | 79.4 | 98.4 | +19.0 |
| Syntax Correct | 67.9% | 87.8% | +19.9% |
| Exact Match | 54.6% | 87.1% | +32.5% |

**Simple Prompts** (without Alpaca formatting):

| Metric | Base Model | Fine-tuned | Improvement |
|--------|------------|------------|-------------|
| BLEU Score | 5.3 | 10.1 | +4.8 |
| Syntax Correct | 31.7% | 69.2% | +37.5% |
| Exact Match | 0% | 0% | - |

## Key Learnings

1. **QLoRA makes fine-tuning accessible** - Training a 2.7B parameter model on a consumer GPU is possible with 4-bit quantization.

2. **LoRA is parameter-efficient** - Only ~0.5% of parameters are trained, yet significant improvements are achieved.

3. **Format matters more than expected** - The model improved dramatically on Alpaca-formatted prompts (BLEU +19) but much less on simple prompts (BLEU +4.8). This indicates the model learned the prompt format as much as the underlying task. Consider this when deploying - users must use the expected format.

4. **Syntax improvement generalizes better** - While BLEU scores varied by format, syntax correctness improved significantly in both cases (+19.9% Alpaca, +37.5% simple), suggesting real code quality gains.

5. **Evaluation is nuanced** - BLEU and exact match don't capture functional correctness. For code, running tests on generated code (pass@k) would be more meaningful.

## Future Learning

- [ ] Model merging (combining LoRA weights into base model)
- [ ] Deployment (FastAPI, GGUF export, ONNX)
- [ ] Hyperparameter search
- [ ] Alternative methods (DPO, ORPO, full fine-tuning)
- [ ] Functional code evaluation (pass@k with test cases)
- [ ] Experiment tracking (MLflow, Weights & Biases)

## Resources

- [QLoRA Paper](https://arxiv.org/abs/2305.14314)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [PEFT Documentation](https://huggingface.co/docs/peft)
- [Transformers Documentation](https://huggingface.co/docs/transformers)
- [bitsandbytes](https://github.com/TimDettmers/bitsandbytes)

## License

MIT

"""Script to download and prepare datasets for offline training.

Run this while you have internet access to download datasets locally.
Also creates sample datasets for learning and experimentation.
"""

import json
from pathlib import Path
from typing import Optional

from datasets import load_dataset, Dataset


def download_dataset(
    dataset_name: str,
    save_path: str = "./data",
    subset: Optional[str] = None,
    split: Optional[str] = None
) -> None:
    """Download a dataset from HuggingFace and save locally.

    Args:
        dataset_name: HuggingFace dataset identifier
        save_path: Local directory to save the dataset
        subset: Specific subset/configuration of the dataset
        split: Specific split to download (train, test, validation)
    """
    print(f"\n{'=' * 60}")
    print(f"Downloading dataset: {dataset_name}")
    print(f"{'=' * 60}\n")

    # Load dataset from HuggingFace
    print("📥 Downloading from HuggingFace Hub...")
    if subset:
        dataset = load_dataset(dataset_name, subset, split=split)
    else:
        dataset = load_dataset(dataset_name, split=split)

    # Create save directory
    save_dir = Path(save_path) / dataset_name.replace("/", "_")
    save_dir.mkdir(parents=True, exist_ok=True)

    # Save to disk
    print(f"💾 Saving to: {save_dir.absolute()}")
    dataset.save_to_disk(str(save_dir))

    print(f"✓ Dataset saved successfully")
    print(f"  Examples: {len(dataset)}")
    print(f"  Location: {save_dir}\n")


def create_custom_dataset(
    data: list[dict],
    save_path: str = "./data/custom_dataset",
    format: str = "jsonl"
) -> None:
    """Create a custom dataset from a list of examples.

    Args:
        data: List of dictionaries containing examples
        save_path: Path to save the dataset
        format: Save format - "jsonl" or "huggingface"
    """
    save_dir = Path(save_path)
    save_dir.mkdir(parents=True, exist_ok=True)

    if format == "jsonl":
        # Save as JSONL (JSON Lines) - one JSON object per line
        output_file = save_dir / "train.jsonl"
        with open(output_file, 'w', encoding='utf-8') as f:
            for example in data:
                f.write(json.dumps(example) + '\n')
        print(f"✓ Saved {len(data)} examples to: {output_file}")

    elif format == "huggingface":
        # Save as HuggingFace dataset format
        dataset = Dataset.from_list(data)
        dataset.save_to_disk(str(save_dir))
        print(f"✓ Saved {len(data)} examples to: {save_dir}")


def create_sample_instruction_dataset() -> None:
    """Create a sample instruction-following dataset.

    This creates a small dataset you can use to:
    1. Learn how finetuning works
    2. Test your setup quickly
    3. Understand the data format
    """
    print("\n" + "=" * 60)
    print("CREATING SAMPLE INSTRUCTION DATASET")
    print("=" * 60 + "\n")

    # Sample instruction-response pairs
    # These teach the model to follow instructions
    examples = [
        {
            "instruction": "Explain what machine learning is in simple terms.",
            "output": "Machine learning is a type of artificial intelligence where computers learn from data to make predictions or decisions without being explicitly programmed. Instead of following fixed rules, the computer finds patterns in examples and uses them to handle new situations."
        },
        {
            "instruction": "Write a Python function to calculate factorial.",
            "output": "Here's a Python function to calculate factorial:\n\n```python\ndef factorial(n):\n    if n == 0 or n == 1:\n        return 1\n    return n * factorial(n - 1)\n```\n\nThis uses recursion to multiply n by the factorial of (n-1)."
        },
        {
            "instruction": "What are the benefits of regular exercise?",
            "output": "Regular exercise provides numerous benefits including:\n\n1. Improved cardiovascular health and stronger heart\n2. Stronger muscles and bones\n3. Better mental health and mood\n4. Weight management and metabolism boost\n5. Increased energy levels\n6. Better sleep quality\n7. Reduced risk of chronic diseases like diabetes and heart disease\n8. Enhanced immune system function"
        },
        {
            "instruction": "Translate 'Hello, how are you?' to Spanish.",
            "output": "The translation is: 'Hola, ¿cómo estás?'\n\nBreakdown:\n- Hello = Hola\n- How are you? = ¿Cómo estás?"
        },
        {
            "instruction": "Explain the water cycle in simple steps.",
            "output": "The water cycle is the continuous movement of water on Earth:\n\n1. **Evaporation**: Water from oceans, lakes, and rivers turns into water vapor due to heat from the sun\n2. **Condensation**: Water vapor rises, cools, and forms clouds\n3. **Precipitation**: Water falls from clouds as rain, snow, or hail\n4. **Collection**: Water gathers in bodies of water like rivers, lakes, and oceans\n5. The cycle repeats continuously"
        },
        {
            "instruction": "What is the difference between RAM and ROM?",
            "output": "RAM (Random Access Memory) and ROM (Read-Only Memory) are both computer memory, but differ:\n\n**RAM:**\n- Volatile (data lost when power off)\n- Fast, temporary storage\n- Used for running programs and active tasks\n- Can be written to and read from\n\n**ROM:**\n- Non-volatile (keeps data without power)\n- Slower than RAM\n- Contains permanent instructions (like BIOS)\n- Typically read-only, not modified during normal use"
        },
        {
            "instruction": "Write a haiku about programming.",
            "output": "Code flows through my mind\nBugs hide in silent corners\nDebug brings the light"
        },
        {
            "instruction": "How do you make a simple HTTP request in Python?",
            "output": "Here's how to make a simple HTTP GET request in Python:\n\n```python\nimport requests\n\nresponse = requests.get('https://api.example.com/data')\n\n# Check if successful\nif response.status_code == 200:\n    data = response.json()\n    print(data)\nelse:\n    print(f'Error: {response.status_code}')\n```\n\nFor POST requests:\n```python\nresponse = requests.post('https://api.example.com/data', json={'key': 'value'})\n```"
        }
    ]

    # Format as instruction dataset
    # The "text" field combines instruction and output in a template
    formatted_data = []
    for ex in examples:
        # This is the format the model will learn
        text = f"""### Instruction:
{ex['instruction']}

### Response:
{ex['output']}"""

        formatted_data.append({
            "text": text,  # Combined format for training
            "instruction": ex["instruction"],  # Original instruction
            "output": ex["output"]  # Original output
        })

    # Save dataset
    save_path = "./data/sample_instructions"
    create_custom_dataset(formatted_data, save_path, format="huggingface")

    print(f"\n📊 Dataset Statistics:")
    print(f"   Examples: {len(formatted_data)}")
    print(f"   Average length: {sum(len(ex['text']) for ex in formatted_data) // len(formatted_data)} characters")
    print(f"\n💡 This is a small dataset for learning. For real finetuning,")
    print(f"   you'll want hundreds to thousands of examples.")


def create_sample_completion_dataset() -> None:
    """Create a sample text completion dataset.

    This format is for learning to generate text in a specific style,
    rather than following instructions.
    """
    print("\n" + "=" * 60)
    print("CREATING SAMPLE COMPLETION DATASET")
    print("=" * 60 + "\n")

    # Sample texts in a specific style (e.g., poetry)
    examples = [
        {
            "text": "The sun sets beyond the hills, painting the sky in shades of orange and pink. Birds return to their nests as the day comes to a peaceful end."
        },
        {
            "text": "In the heart of the forest, ancient trees stand tall, their branches reaching toward the sky. Sunlight filters through the leaves, creating patterns on the forest floor."
        },
        {
            "text": "Waves crash against the shore, their rhythm eternal and soothing. The ocean stretches to the horizon, vast and mysterious."
        }
    ]

    save_path = "./data/sample_completion"
    create_custom_dataset(examples, save_path, format="huggingface")

    print(f"   Examples: {len(examples)}")
    print(f"   Type: Text completion")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("DATA PREPARATION FOR OFFLINE TRAINING")
    print("=" * 60)
    print("\nThis script prepares datasets for finetuning.")
    print("Run this while you have internet access.\n")

    # Create sample datasets for learning
    print("📝 Creating sample datasets for learning...")
    create_sample_instruction_dataset()
    create_sample_completion_dataset()

    print("\n" + "=" * 60)
    print("OPTIONAL: Download Real Datasets")
    print("=" * 60)
    print("\nUncomment the lines below to download real datasets:")
    print("These are larger and better for actual finetuning.\n")

    # Popular instruction-following datasets
    # Uncomment to download (requires internet)

    # 1. Alpaca - Stanford's instruction dataset
    # print("\n1. Downloading Alpaca dataset...")
    # download_dataset("tatsu-lab/alpaca", "./data")

    # 2. OpenAssistant - Conversational dataset
    # print("\n2. Downloading OpenAssistant conversations...")
    # download_dataset("OpenAssistant/oasst1", "./data")

    # 3. Code instructions - Python coding examples
    print("\n3. Downloading Python code instructions...")
    download_dataset("iamtarun/python_code_instructions_18k_alpaca", "./data")

    # 4. Dolly - Databricks instruction dataset
    # print("\n4. Downloading Dolly dataset...")
    # download_dataset("databricks/databricks-dolly-15k", "./data")

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print("\n✓ Sample datasets created in ./data/")
    print("\nTo use sample data for training:")
    print('  1. Update config.py:')
    print('     data_config.dataset_path = "./data/sample_instructions"')
    print('  2. Run train.py')
    print("\n💡 Sample datasets are small (for quick learning).")
    print("   For better results, download larger datasets above.")
    print("\n📝 Next step: Run the training script!")

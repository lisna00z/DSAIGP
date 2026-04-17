# -*- coding: utf-8 -*-
"""
Download CoNLL 2025 NER dataset from Hugging Face
"""

import os
import sys


def main():
    """Main download function"""
    print("=" * 60)
    print("Downloading CoNLL 2025 NER Dataset")
    print("=" * 60)
    print()

    # Create output directory
    output_dir = "data/raw"
    os.makedirs(output_dir, exist_ok=True)

    # Download dataset
    print("Loading dataset from Hugging Face...")
    from datasets import load_dataset

    try:
        dataset = load_dataset("boltuix/conll2025-ner", split="train")
        print(f"Dataset loaded successfully")

        # Get 10K samples
        dataset = dataset.select(range(10000))
        print(f"Selected 10,000 samples for training")

        # Convert to CoNLL format
        print("\nConverting to CoNLL format...")

        train_file = os.path.join(output_dir, "train.conll")
        dev_file = os.path.join(output_dir, "dev.conll")
        test_file = os.path.join(output_dir, "test.conll")

        # Write train set (8K samples)
        print(f"Writing train set to {train_file}...")
        with open(train_file, 'w', encoding='utf-8') as f:
            count = 0
            for item in dataset:
                if count >= 8000:
                    break
                tokens = item['tokens']
                ner_tags = item['ner_tags']
                for token, ner_tag in zip(tokens, ner_tags):
                    f.write(f"{token}\t{ner_tag}\n")
                count += 1
                if count % 1000 == 0:
                    print(f"  Processed {count}/8000 samples")

        # Write dev set (1K samples)
        print(f"Writing dev set to {dev_file}...")
        dataset_dev = dataset.select(range(8000, 9000))
        with open(dev_file, 'w', encoding='utf-8') as f:
            count = 0
            for item in dataset_dev:
                if count >= 1000:
                    break
                tokens = item['tokens']
                ner_tags = item['ner_tags']
                for token, ner_tag in zip(tokens, ner_tags):
                    f.write(f"{token}\t{ner_tag}\n")
                count += 1

        # Write test set (1K samples)
        print(f"Writing test set to {test_file}...")
        dataset_test = dataset.select(range(9000, 10000))
        with open(test_file, 'w', encoding='utf-8') as f:
            count = 0
            for item in dataset_test:
                if count >= 1000:
                    break
                tokens = item['tokens']
                ner_tags = item['ner_tags']
                for token, ner_tag in zip(tokens, ner_tags):
                    f.write(f"{token}\t{ner_tag}\n")
                count += 1

        print("\n" + "=" * 60)
        print("Download complete!")
        print("=" * 60)
        print(f"\nFiles created:")
        print(f"  - {train_file} (8000 samples)")
        print(f"  - {dev_file} (1000 samples)")
        print(f"  - {test_file} (1000 samples)")
        print("\nTotal: 10,000 samples")
        print("\nReady for training!")

    except Exception as e:
        print(f"\nError: {str(e)}")
        print("Please make sure you have internet connection.")
        sys.exit(1)


if __name__ == "__main__":
    main()

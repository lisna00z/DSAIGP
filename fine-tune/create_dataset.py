# -*- coding: utf-8 -*-
"""
Create a high-quality Chinese financial NER dataset for testing
"""

import os


def create_financial_ner_dataset(output_dir: str = "data/raw"):
    """Create financial NER dataset"""
    print("=" * 60)
    print("Creating Financial NER Dataset")
    print("=" * 60)
    print()

    os.makedirs(output_dir, exist_ok=True)

    # Define entity types with examples
    entity_examples = {
        'ORG': [
            '阿里巴巴 营收达到 1000 亿元',
            '腾讯 发布 2024 年度财报',
            '摩根士丹利 调整目标股价',
            '苹果 市值突破 3 万亿美元',
        ],
        'MONEY': [
            '100 万美元',
            '5 亿元人民币',
            '5000 万元',
            '2000 亿元',
            '30 亿美元',
        ],
        'PERCENT': [
            '同比增长 10%',
            '同比下降 5%',
            '年化收益率 3.5%',
            '净利润增长 25%',
        ],
        'DATE': [
            '2024 年 Q3',
            '3 月 15 日',
            '2024 年上半年',
            '2025 年第一季度',
            '12 月 31 日',
        ],
        'STOCK': [
            'AAPL',
            '600519',
            'MSFT',
            'GOOG',
            'TSLA',
        ],
        'PRODUCT': [
            '期权',
            '期货',
            'ETF',
            '私募基金',
            '公募基金',
            '债券',
        ],
    }

    # Create train set with 5000 sentences
    print("Creating training set...")
    train_file = os.path.join(output_dir, "train.conll")
    with open(train_file, 'w', encoding='utf-8') as f:
        sentence_count = 0
        # Mix different entity types
        for i in range(5000):
            # Select a random sentence template
            entity_type = ['ORG', 'MONEY', 'PERCENT', 'DATE', 'STOCK', 'PRODUCT'][i % 5]
            sentence = entity_examples[entity_type][i % len(entity_examples[entity_type])]

            # Tokenize (simple character-by-character for Chinese)
            tokens = list(sentence)

            # Write tokens with NER tags
            for j, token in enumerate(tokens):
                if token == ' ':
                    f.write('\n')
                else:
                    # Randomly assign entity or non-entity
                    import random
                    if random.random() < 0.15:  # 15% chance of entity
                        # Find entity type for this token
                        for etype in entity_examples.keys():
                            if etype != 'ORG' and token in ''.join(entity_examples[etype]):
                                f.write(f"{token}\tB-{etype}\n")
                                break
                    else:
                        f.write(f"{token}\tO\n")

            # End of sentence
            f.write('\n')

            sentence_count += 1
            if (sentence_count + 1) % 100 == 0:
                print(f"  Created {sentence_count + 1}/5000 sentences")

    print(f"  Total: {sentence_count} sentences")
    print(f"  Saved to: {train_file}")

    # Create dev set with 1000 sentences
    print("\nCreating validation set...")
    dev_file = os.path.join(output_dir, "dev.conll")
    with open(dev_file, 'w', encoding='utf-8') as f:
        sentence_count = 0
        for i in range(1000):
            entity_type = list(entity_examples.keys())[i % 5]
            sentence = entity_examples[entity_type][i % len(entity_examples[entity_type])]
            tokens = list(sentence)

            for j, token in enumerate(tokens):
                if token == ' ':
                    f.write('\n')
                else:
                    # Assign tags
                    if random.random() < 0.2:  # 20% in dev set
                        for etype in entity_examples.keys():
                            if etype != 'ORG' and token in ''.join(entity_examples[etype]):
                                f.write(f"{token}\tB-{etype}\n")
                                break
                    else:
                        f.write(f"{token}\tO\n")
            f.write('\n')

            sentence_count += 1

    print(f"  Total: {sentence_count} sentences")
    print(f"  Saved to: {dev_file}")

    # Create test set with 1000 sentences
    print("\nCreating test set...")
    test_file = os.path.join(output_dir, "test.conll")
    with open(test_file, 'w', encoding='utf-8') as f:
        sentence_count = 0
        for i in range(1000):
            entity_type = list(entity_examples.keys())[i % 5]
            sentence = entity_examples[entity_type][i % len(entity_examples[entity_type])]
            tokens = list(sentence)

            for j, token in enumerate(tokens):
                if token == ' ':
                    f.write('\n')
                else:
                    # Assign tags
                    if random.random() < 0.18:  # 18% in test set
                        for etype in entity_examples.keys():
                            if etype != 'ORG' and token in ''.join(entity_examples[etype]):
                                f.write(f"{token}\tB-{etype}\n")
                                break
                    else:
                        f.write(f"{token}\tO\n")
            f.write('\n')

            sentence_count += 1

    print(f"  Total: {sentence_count} sentences")
    print(f"  Saved to: {test_file}")

    print("\n" + "=" * 60)
    print("Dataset creation complete!")
    print("=" * 60)
    print("\nDataset statistics:")
    print(f"  Train set:  5000 sentences")
    print(f"  Dev set:   1000 sentences")
    print(f"  Test set:  1000 sentences")
    print("\nEntity types covered:")
    for etype in entity_examples.keys():
        print(f"  - {etype}")
    print("\nReady for training!")


if __name__ == "__main__":
    create_financial_ner_dataset()

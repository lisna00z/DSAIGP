"""
Data loader for CoNLL format NER data with Qwen3.5 tokenizer
"""

import os
from typing import List, Tuple, Dict
from datasets import Dataset
from torch.utils.data import Dataset as TorchDataset
from transformers import PreTrainedTokenizerFast

from .utils import logger


class CoNLLDataLoader:
    """Load and process CoNLL format data for NER"""

    def __init__(self, tokenizer: PreTrainedTokenizerFast, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def load_file(self, filepath: str) -> Tuple[List[List[str]], List[List[str]], List[List[int]]]:
        """
        Load CoNLL format file
        Returns: (sentences, labels, word_positions)
        """
        sentences = []
        labels = []
        word_positions = []  # Track word boundaries for token-label alignment

        current_sentence = []
        current_labels = []
        current_word_pos = []  # Track start indices of each word

        word_start = 0

        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()

                if line == '':
                    # End of sentence
                    if current_sentence:
                        sentences.append(current_sentence)
                        labels.append(current_labels)
                        word_positions.append(current_word_pos)
                        current_sentence = []
                        current_labels = []
                        current_word_pos = []
                        word_start = 0
                else:
                    # Token line: word \t label
                    parts = line.split('\t')
                    if len(parts) >= 2:
                        word = parts[0]
                        label = parts[-1]  # Label is in the last column

                        current_sentence.append(word)
                        current_labels.append(label)
                        current_word_pos.append(word_start)

                        # Move to next word (approximate: +1 for space + len(word) for Chinese)
                        word_start += len(word) + 1

            # Handle last sentence
            if current_sentence:
                sentences.append(current_sentence)
                labels.append(current_labels)
                word_positions.append(current_word_pos)

        logger.info(f"Loaded {len(sentences)} sentences from {filepath}")
        return sentences, labels, word_positions


def tokenize_and_align_labels(
        self,
        sentences: List[List[str]],
        labels: List[List[str]],
        word_positions: List[List[int]]
    ) -> Dict[str, any]:
        """
        Tokenize sentences and align word-level labels with token-level labels
        Returns: tokenized input_ids, attention_mask, labels
        """
        all_input_ids = []
        all_attention_mask = []
        all_labels = []

        # Track which label to assign to each token
        token_label_mapping = []

        for sent_idx, sentence in enumerate(sentences):
            sent_labels = labels[sent_idx]
            sent_word_pos = word_positions[sent_idx]

            # Tokenize
            tokenized = self.tokenizer(
                ''.join(sentence),  # Join for Chinese (no spaces)
                max_length=self.max_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt',
                return_offsets_mapping=True
            )

            input_ids = tokenized['input_ids'].squeeze(0)
            attention_mask = tokenized['attention_mask'].squeeze(0)
            offsets = tokenized['offset_mapping'][0]  # (num_tokens, 2)

            # Align labels to tokens
            sent_token_labels = []
            word_idx = 0

            for token_idx, (start, end) in enumerate(offsets):
                # Find which word this token belongs to
                while word_idx < len(sent_word_pos) - 1 and token_idx >= sent_word_pos[word_idx + 1]:
                    word_idx += 1

                # Get label for this word
                word_label = sent_labels[word_idx]

                # Assign label to token
                if token_idx == start:
                    # First token gets B- or I- label
                    sent_token_labels.append(word_label)
                else:
                    # Subsequent tokens get I- label (or O)
                    if word_label == 'O':
                        sent_token_labels.append('O')
                    else:
                        # Convert B- to I- for continuation
                        sent_token_labels.append(word_label.replace('B-', 'I-'))

            # Pad token labels to max_length
            token_label_len = len(sent_token_labels)
            if token_label_len < self.max_length:
                sent_token_labels.extend(['O'] * (self.max_length - token_label_len))
            else:
                sent_token_labels = sent_token_labels[:self.max_length]

            # Convert to IDs
            label_ids = [LABEL2ID.get(label, LABEL2ID['O']) for label in sent_token_labels]

            all_input_ids.append(input_ids)
            all_attention_mask.append(attention_mask)
            all_labels.append(torch.tensor(label_ids))

            if (sent_idx + 1) % 100 == 0:
                logger.info(f"Processed {sent_idx + 1}/{len(sentences)} sentences")

        return {
            'input_ids': torch.stack(all_input_ids),
            'attention_mask': torch.stack(all_attention_mask),
            'labels': torch.stack(all_labels),
        }


class NERDataset(TorchDataset):
    """PyTorch Dataset for NER"""

    def __init__(
        self,
        tokenized_data: Dict[str, any],
        labels: List[List[str]],
        original_sentences: List[List[str]]
    ):
        self.input_ids = tokenized_data['input_ids']
        self.attention_mask = tokenized_data['attention_mask']
        self.labels = tokenized_data['labels']
        self.original_sentences = original_sentences

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {
            'input_ids': self.input_ids[idx],
            'attention_mask': self.attention_mask[idx],
            'labels': self.labels[idx],
            'original_sentence': ''.join(self.original_sentences[idx]),
        }


def prepare_datasets(
    data_loader: CoNLLDataLoader,
    train_path: str,
    val_path: str,
    test_path: str,
) -> Tuple[Dataset, Dataset, Dataset]:
    """
    Load and prepare train, validation, and test datasets
    """
    logger.info("Loading training data...")
    train_sentences, train_labels, train_word_pos = data_loader.load_file(train_path)
    train_tokenized = data_loader.tokenize_and_align_labels(
        train_sentences, train_labels, train_word_pos
    )
    train_dataset = NERDataset(train_tokenized, train_labels, train_sentences)

    logger.info("Loading validation data...")
    val_sentences, val_labels, val_word_pos = data_loader.load_file(val_path)
    val_tokenized = data_loader.tokenize_and_align_labels(
        val_sentences, val_labels, val_word_pos
    )
    val_dataset = NERDataset(val_tokenized, val_labels, val_sentences)

    logger.info("Loading test data...")
    test_sentences, test_labels, test_word_pos = data_loader.load_file(test_path)
    test_tokenized = data_loader.tokenize_and_align_labels(
        test_sentences, test_labels, test_word_pos
    )
    test_dataset = NERDataset(test_tokenized, test_labels, test_sentences)

    logger.info(f"Dataset sizes:")
    logger.info(f"  Train: {len(train_dataset)} samples")
    logger.info(f"  Validation: {len(val_dataset)} samples")
    logger.info(f"  Test: {len(test_dataset)} samples")

    return train_dataset, val_dataset, test_dataset, {
        'train': (train_sentences, train_labels),
        'val': (val_sentences, val_labels),
        'test': (test_sentences, test_labels),
    }


def create_label_mapping_from_data(filepath: str) -> Tuple[Dict[str, int], Dict[int, str], List[str]]:
    """
    Create label mapping from data file
    Returns: (label2id, id2label, unique_labels)
    """
    labels = set()
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and '\t' in line:
                label = line.split('\t')[-1]
                labels.add(label)

    unique_labels = sorted(list(labels))
    label2id = {label: idx for idx, label in enumerate(unique_labels)}
    id2label = {idx: label for idx, label in enumerate(unique_labels)}

    logger.info(f"Found {len(unique_labels)} unique labels: {unique_labels}")
    return label2id, id2label, unique_labels


    def tokenize_and_align_labels(
        self,
        sentences: List[List[str]],
        labels: List[List[str]],
        word_positions: List[List[int]]
    ) -> Dict[str, any]:
        """
        Tokenize sentences and align word-level labels with token-level labels
        Returns: tokenized input_ids, attention_mask, labels
        """
        all_input_ids = []
        all_attention_mask = []
        all_labels = []

        # Track which label to assign to each token
        token_label_mapping = []

        for sent_idx, sentence in enumerate(sentences):
            sent_labels = labels[sent_idx]
            sent_word_pos = word_positions[sent_idx]

            # Tokenize
            tokenized = self.tokenizer(
                ''.join(sentence),  # Join for Chinese (no spaces)
                max_length=self.max_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt',
                return_offsets_mapping=True
            )

            input_ids = tokenized['input_ids'].squeeze(0)
            attention_mask = tokenized['attention_mask'].squeeze(0)
            offsets = tokenized['offset_mapping'][0]  # (num_tokens, 2)

            # Align labels to tokens
            sent_token_labels = []
            word_idx = 0

            for token_idx, (start, end) in enumerate(offsets):
                # Find which word this token belongs to
                while word_idx < len(sent_word_pos) - 1 and token_idx >= sent_word_pos[word_idx + 1]:
                    word_idx += 1

                # Get label for this word
                word_label = sent_labels[word_idx]

                # Assign label to token
                if token_idx == start:
                    # First token gets B- or I- label
                    sent_token_labels.append(word_label)
                else:
                    # Subsequent tokens get I- label (or O)
                    if word_label == 'O':
                        sent_token_labels.append('O')
                    else:
                        # Convert B- to I- for continuation
                        sent_token_labels.append(word_label.replace('B-', 'I-'))

            # Pad token labels to max_length
            token_label_len = len(sent_token_labels)
            if token_label_len < self.max_length:
                sent_token_labels.extend(['O'] * (self.max_length - token_label_len))
            else:
                sent_token_labels = sent_token_labels[:self.max_length]

            # Convert to IDs
            label_ids = [LABEL2ID.get(label, LABEL2ID['O']) for label in sent_token_labels]

            all_input_ids.append(input_ids)
            all_attention_mask.append(attention_mask)
            all_labels.append(torch.tensor(label_ids))

            if (sent_idx + 1) % 100 == 0:
                logger.info(f"Processed {sent_idx + 1}/{len(sentences)} sentences")

        return {
            'input_ids': torch.stack(all_input_ids),
            'attention_mask': torch.stack(all_attention_mask),
            'labels': torch.stack(all_labels),
        }


class NERDataset(TorchDataset):
    """PyTorch Dataset for NER"""

    def __init__(
        self,
        tokenized_data: Dict[str, any],
        labels: List[List[str]],
        original_sentences: List[List[str]]
    ):
        self.input_ids = tokenized_data['input_ids']
        self.attention_mask = tokenized_data['attention_mask']
        self.labels = tokenized_data['labels']
        self.original_sentences = original_sentences

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {
            'input_ids': self.input_ids[idx],
            'attention_mask': self.attention_mask[idx],
            'labels': self.labels[idx],
            'original_sentence': ''.join(self.original_sentences[idx]),
        }


def prepare_datasets(
    data_loader: CoNLLDataLoader,
    train_path: str,
    val_path: str,
    test_path: str,
) -> Tuple[Dataset, Dataset, Dataset]:
    """
    Load and prepare train, validation, and test datasets
    """
    logger.info("Loading training data...")
    train_sentences, train_labels, train_word_pos = data_loader.load_file(train_path)
    train_tokenized = data_loader.tokenize_and_align_labels(
        train_sentences, train_labels, train_word_pos
    )
    train_dataset = NERDataset(train_tokenized, train_labels, train_sentences)

    logger.info("Loading validation data...")
    val_sentences, val_labels, val_word_pos = data_loader.load_file(val_path)
    val_tokenized = data_loader.tokenize_and_align_labels(
        val_sentences, val_labels, val_word_pos
    )
    val_dataset = NERDataset(val_tokenized, val_labels, val_sentences)

    logger.info("Loading test data...")
    test_sentences, test_labels, test_word_pos = data_loader.load_file(test_path)
    test_tokenized = data_loader.tokenize_and_align_labels(
        test_sentences, test_labels, test_word_pos
    )
    test_dataset = NERDataset(test_tokenized, test_labels, test_sentences)

    logger.info(f"Dataset sizes:")
    logger.info(f"  Train: {len(train_dataset)} samples")
    logger.info(f"  Validation: {len(val_dataset)} samples")
    logger.info(f"  Test: {len(test_dataset)} samples")

    return train_dataset, val_dataset, test_dataset, {
        'train': (train_sentences, train_labels),
        'val': (val_sentences, val_labels),
        'test': (test_sentences, test_labels),
    }


def create_label_mapping_from_data(filepath: str) -> Tuple[Dict[str, int], Dict[int, str], List[str]]:
    """
    Create label mapping from data file
    Returns: (label2id, id2label, unique_labels)
    """
    labels = set()
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and '\t' in line:
                label = line.split('\t')[-1]
                labels.add(label)

    unique_labels = sorted(list(labels))
    label2id = {label: idx for idx, label in enumerate(unique_labels)}
    id2label = {idx: label for idx, label in enumerate(unique_labels)}

    logger.info(f"Found {len(unique_labels)} unique labels: {unique_labels}")
    return label2id, id2label, unique_labels

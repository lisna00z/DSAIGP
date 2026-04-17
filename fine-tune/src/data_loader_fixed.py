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

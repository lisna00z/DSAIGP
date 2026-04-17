"""
Entity-level F1 evaluation for Financial NER
"""

import torch
import numpy as np
from typing import List, Dict, Tuple
from tqdm import tqdm
from seqeval.metrics import classification_report
from seqeval.scheme import IOB2

from .config import ID2LABEL
from .utils import logger, compute_entity_level_metrics


class NEREvaluator:
    """Evaluate NER model with Entity-level metrics"""

    def __init__(self, model, tokenizer, id2label: Dict[int, str], device: torch.device):
        self.model = model
        self.model.eval()  # Set to evaluation mode
        self.tokenizer = tokenizer
        self.id2label = id2label
        self.device = device

    def evaluate(
        self,
        eval_dataset,
        batch_size: int = 8,
    ) -> Dict[str, float]:
        """
        Evaluate model on dataset
        Returns: metrics dict with entity-level precision, recall, F1
        """
        logger.info(f"Evaluating on {len(eval_dataset)} samples...")

        all_predictions = []
        all_true_labels = []
        all_input_ids = []
        all_attention_masks = []

        # Batch prediction
        with torch.no_grad():
            for i in tqdm(range(0, len(eval_dataset), batch_size)):
                batch = eval_dataset[i:min(i + batch_size, len(eval_dataset))]

                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)

                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )

                logits = outputs['logits']

                # Get predictions
                predictions = torch.argmax(logits, dim=-1)

                # Move to CPU
                predictions = predictions.cpu().numpy()
                labels = labels.cpu().numpy()

                # Filter out padding
                valid_mask = (labels != -100)

                for j in range(len(predictions)):
                    if valid_mask[j].any():
                        # Convert back to labels
                        pred_label = self.id2label[predictions[j]]
                        true_label = self.id2label[labels[j][0]] if len(labels[j]) > 0 else 'O'

                        all_predictions.append([pred_label] * len(labels[j]))  # Expand to match length
                        all_true_labels.append([true_label] * len(labels[j]))

        # Flatten for seqeval
        all_predictions_flat = [p for preds in all_predictions for p in preds if p != 'O']
        all_true_labels_flat = [t for trues in all_true_labels for t in trues if t != 'O']

        # Token-level evaluation (using seqeval)
        token_report = classification_report(
            all_true_labels_flat,
            all_predictions_flat,
            mode='strict',
            scheme=IOB2(),
            output_dict=True,
        )

        # Entity-level evaluation
        entity_metrics = compute_entity_level_metrics(
            all_predictions,
            all_true_labels,
            self.id2label,
        )

        # Combine metrics
        metrics = {
            **entity_metrics,
            'token_precision': token_report['precision'],
            'token_recall': token_report['recall'],
            'token_f1': token_report['f1'],
            'token_report': token_report,
        }

        logger.info("\n=== Evaluation Results ===")
        logger.info(f"Entity-level Precision: {entity_metrics['entity_precision']:.4f}")
        logger.info(f"Entity-level Recall: {entity_metrics['entity_recall']:.4f}")
        logger.info(f"Entity-level F1: {entity_metrics['entity_f1']:.4f}")
        logger.info(f"Token-level F1: {metrics['token_f1']:.4f}")
        logger.info(f"Correct entities: {entity_metrics['correct']}")
        logger.info(f"Total predicted: {entity_metrics['total_pred']}")
        logger.info(f"Total true: {entity_metrics['total_true']}")

        return metrics


def evaluate_single_sentence(
    model,
    tokenizer,
    sentence: str,
    id2label: Dict[int, str],
    device: torch.device,
) -> Tuple[List[str], List[Dict[str, any]]]:
    """
    Evaluate on a single sentence and return detailed entity predictions
    """
    model.eval()

    with torch.no_grad():
        # Tokenize
        tokenized = tokenizer(
            sentence,
            return_tensors='pt',
            padding='max_length',
            truncation=True,
            max_length=512,
        )

        input_ids = tokenized['input_ids'].to(device)
        attention_mask = tokenized['attention_mask'].to(device)

        # Forward pass
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        logits = outputs['logits']

        # Get predictions
        predictions = torch.argmax(logits, dim=-1)
        predictions = predictions[0].cpu().numpy()

        # Get tokens
        tokens = tokenizer.convert_ids_to_tokens(input_ids[0].cpu().numpy())

        # Filter padding
        valid_mask = attention_mask[0].cpu().numpy().astype(bool)

        # Build token list with predictions
        token_labels = []
        for i, (token, pred_id, is_valid) in enumerate(zip(tokens, predictions, valid_mask)):
            if is_valid:
                token_labels.append(id2label[pred_id])

        # Extract entities
        from .utils import split_entities_from_bio
        entities = split_entities_from_bio(token_labels, id2label)

        return token_labels, entities


def print_evaluation_summary(metrics: Dict[str, float]):
    """Print formatted evaluation summary"""
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    print("\nEntity-Level Metrics:")
    print(f"  Precision: {metrics['entity_precision']:.4f}")
    print(f"  Recall:    {metrics['entity_recall']:.4f}")
    print(f"  F1:        {metrics['entity_f1']:.4f}")
    print(f"  Correct:    {metrics['correct']}")
    print(f"  Total Pred: {metrics['total_pred']}")
    print(f"  Total True: {metrics['total_true']}")

    print("\nToken-Level Metrics:")
    print(f"  Precision: {metrics['token_precision']:.4f}")
    print(f"  Recall:    {metrics['token_recall']:.4f}")
    print(f"  F1:        {metrics['token_f1']:.4f}")

    print("\nPer-Entity Breakdown:")
    if 'token_report' in metrics and 'type_f1' in metrics['token_report']:
        for entity_type, type_f1 in metrics['token_report']['type_f1'].items():
            print(f"  {entity_type}: F1={type_f1:.4f}")

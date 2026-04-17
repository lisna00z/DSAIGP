"""
Inference module for Qwen3.5-27B Financial NER
"""

import torch
from typing import List, Dict
from transformers import PreTrainedTokenizer

from .model import load_model_for_inference
from .evaluator import evaluate_single_sentence
from .utils import logger, get_device


class NERPredictor:
    """NER inference predictor"""

    def __init__(self, model_path: str, use_lora: bool = True):
        """
        Initialize predictor
        """
        self.device = get_device()

        logger.info(f"Loading model from: {model_path}")

        self.model, self.tokenizer = load_model_for_inference(
            model_path, use_lora=use_lora
        )

        self.model.to(self.device)
        logger.info("Model loaded successfully")

    def predict(
        self,
        text: str,
        max_length: int = 512,
    ) -> List[Dict[str, any]]:
        """
        Predict entities in text

        Args:
            text: Input text

        Returns:
            List of entity dicts: [{"text": "...", "type": "...", "start": ..., "end": ...}]
        """
        self.model.eval()

        with torch.no_grad():
            # Tokenize
            tokenized = self.tokenizer(
                text,
                return_tensors='pt',
                padding='max_length',
                truncation=True,
                max_length=max_length,
            )

            input_ids = tokenized['input_ids'].to(self.device)
            attention_mask = tokenized['attention_mask'].to(self.device)

            # Forward pass
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)

            logits = outputs['logits']

            # Get predictions
            predictions = torch.argmax(logits, dim=-1)
            predictions = predictions[0].cpu().numpy()

            # Get tokens
            tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0].cpu().numpy())

            # Filter padding
            valid_mask = attention_mask[0].cpu().numpy().astype(bool)

            # Build token list with predictions
            token_labels = []
            token_positions = []
            current_text = ""
            current_pos = 0

            for i, (token, pred_id, is_valid) in enumerate(zip(tokens, predictions, valid_mask)):
                if is_valid:
                    label = self.model.id2label[pred_id] if hasattr(self.model, 'id2label') else pred_id
                    token_labels.append(label)
                    token_positions.append(current_pos)

                    # Build text
                    if token.startswith('##'):
                        current_text += token[2:]
                    else:
                        current_text += token
                    current_pos += len(token)

            # Extract entities from BIO tags
            entities = self._extract_entities_from_bio(
                token_labels, token_positions, text
            )

            return entities

    def _extract_entities_from_bio(
        self,
        labels: List[str],
        positions: List[int],
        text: str,
    ) -> List[Dict[str, any]]:
        """
        Extract entities from BIO labels
        """
        entities = []
        i = 0

        while i < len(labels):
            label = labels[i]

            if label.startswith("B-"):
                # Start of entity
                entity_type = label[2:]
                entity_text = ""
                start_pos = positions[i]

                # Get full entity text
                i += 1
                while i < len(labels) and labels[i].startswith(f"I-{entity_type}"):
                    i += 1

                end_pos = positions[i]

                # Extract entity text
                entity_text = text[start_pos:end_pos]

                entities.append({
                    "text": entity_text,
                    "type": entity_type,
                    "start": start_pos,
                    "end": end_pos,
                })
            elif label == 'O':
                i += 1
            else:
                i += 1

        return entities

    def predict_batch(
        self,
        texts: List[str],
        max_length: int = 512,
        batch_size: int = 8,
    ) -> List[List[Dict[str, any]]]:
        """
        Predict entities for multiple texts

        Args:
            texts: List of input texts

        Returns:
            List of entity lists
        """
        logger.info(f"Predicting on {len(texts)} texts...")
        results = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:min(i + batch_size, len(texts))]
            batch_results = [self.predict(text, max_length) for text in batch]
            results.extend(batch_results)

            if (i + 1) % 10 == 0:
                logger.info(f"Processed {i + 1}/{len(texts)} texts")

        return results

    def predict_from_file(
        self,
        input_file: str,
        output_file: str,
        max_length: int = 512,
    ):
        """
        Read texts from file, predict, and save results
        """
        import json

        logger.info(f"Reading from {input_file}")

        with open(input_file, 'r', encoding='utf-8') as f:
            texts = [line.strip() for line in f if line.strip()]

        # Predict
        results = self.predict_batch(texts, max_length)

        # Save results
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        logger.info(f"Results saved to {output_file}")
        logger.info(f"Total entities found: {sum(len(entities) for entities in results)}")


def main():
    """CLI for inference"""
    import argparse

    parser = argparse.ArgumentParser(description="Qwen3.5 Financial NER Inference")
    parser.add_argument("--model-path", type=str, required=True, help="Path to trained model")
    parser.add_argument("--input-file", type=str, help="Input file (one text per line)")
    parser.add_argument("--output-file", type=str, help="Output JSON file")
    parser.add_argument("--text", type=str, help="Single text to predict")
    parser.add_argument("--use-lora", action="store_true", default=True, help="Use LoRA model")
    parser.add_argument("--max-length", type=int, default=512, help="Max sequence length")

    args = parser.parse_args()

    # Initialize predictor
    predictor = NERPredictor(args.model_path, use_lora=args.use_lora)

    if args.text:
        # Single text prediction
        entities = predictor.predict(args.text, max_length=args.max_length)

        print(f"\nInput: {args.text}")
        print("Entities:")
        for entity in entities:
            print(f"  {entity['text']} -> {entity['type']}")

    elif args.input_file:
        # Batch prediction from file
        output_file = args.output_file or "predictions.json"
        predictor.predict_from_file(args.input_file, output_file, args.max_length)
        print(f"\nResults saved to {output_file}")
    else:
        print("Please provide --text or --input-file")
        parser.print_help()


if __name__ == "__main__":
    main()

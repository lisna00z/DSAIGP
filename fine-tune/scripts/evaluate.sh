#!/bin/bash
# Evaluation script for Qwen3.5-27B Financial NER

set -e  # Exit on error

# Configuration
MODEL_PATH="models/qwen3.5-27b-lora-ner/final_lora_model"
TEST_FILE="data/raw/test.conll"
BATCH_SIZE=8
MAX_LENGTH=512

# Print configuration
echo "=========================================="
echo "Qwen3.5-27B Financial NER Evaluation"
echo "=========================================="
echo ""
echo "Configuration:"
echo "  Model Path:   $MODEL_PATH"
echo "  Test File:    $TEST_FILE"
echo "  Batch Size:   $BATCH_SIZE"
echo "  Max Length:   $MAX_LENGTH"
echo ""

# Check if model exists
if [ ! -d "$MODEL_PATH" ]; then
    echo "ERROR: Model not found at: $MODEL_PATH"
    echo "Please run training first: bash scripts/train.sh"
    exit 1
fi

# Check if test file exists
if [ ! -f "$TEST_FILE" ]; then
    echo "ERROR: Test file not found: $TEST_FILE"
    echo "Please prepare CoNLL format data files in data/raw/"
    exit 1
fi

# Run evaluation
echo "Running evaluation..."
python -m src.evaluator \
    --model-path "$MODEL_PATH" \
    --test-file "$TEST_FILE" \
    --batch-size "$BATCH_SIZE" \
    --max-length "$MAX_LENGTH"

# Check exit status
if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "Evaluation completed successfully!"
    echo "=========================================="
    echo ""
    echo "Results saved in model directory"
else
    echo ""
    echo "ERROR: Evaluation failed!"
    echo "Check logs for details"
    exit 1
fi

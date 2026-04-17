#!/bin/bash
# Multi-GPU training script for Qwen3.5-27B Financial NER

set -e  # Exit on error

# Configuration
MODEL_NAME="Qwen/Qwen3.5-27B"
OUTPUT_DIR="models/qwen3.5-27b-lora-ner"
NUM_GPUS=3
BATCH_SIZE=4
EPOCHS=3
LEARNING_RATE=2e-4
GRADIENT_ACCUMULATION_STEPS=8
MAX_LENGTH=512

# Data files (modify these paths as needed)
TRAIN_FILE="data/raw/train.conll"
VAL_FILE="data/raw/dev.conll"
TEST_FILE="data/raw/test.conll"

# Print configuration
echo "=========================================="
echo "Qwen3.5-27B Financial NER Training"
echo "=========================================="
echo ""
echo "Configuration:"
echo "  Model:        $MODEL_NAME"
echo "  Output Dir:   $OUTPUT_DIR"
echo "  Num GPUs:     $NUM_GPUS"
echo "  Batch Size:   $BATCH_SIZE"
echo "  Epochs:      $EPOCHS"
echo "  Learning Rate: $LEARNING_RATE"
echo "  Grad Accum:   $GRADIENT_ACCUMULATION_STEPS"
echo "  Max Length:   $MAX_LENGTH"
echo ""

# Check if data files exist
if [ ! -f "$TRAIN_FILE" ]; then
    echo "ERROR: Training file not found: $TRAIN_FILE"
    echo "Please prepare CoNLL format data files in data/raw/"
    exit 1
fi

if [ ! -f "$VAL_FILE" ]; then
    echo "ERROR: Validation file not found: $VAL_FILE"
    echo "Please prepare CoNLL format data files in data/raw/"
    exit 1
fi

# Effective batch size
EFFECTIVE_BATCH_SIZE=$((BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS))
echo "Effective batch size: $EFFECTIVE_BATCH_SIZE"
echo ""

# Run training with accelerate (multi-GPU support)
# Using accelerate for distributed training
accelerate launch \
    --num_processes=$NUM_GPUS \
    --num_machines=1 \
    --mixed_precision=fp16 \
    --dynamo_backend=no \
    python -m src.trainer \
    --train-file "$TRAIN_FILE" \
    --val-file "$VAL_FILE" \
    --test-file "$TEST_FILE" \
    --output-dir "$OUTPUT_DIR" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --learning-rate "$LEARNING_RATE"

# Check exit status
if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "Training completed successfully!"
    echo "=========================================="
    echo ""
    echo "Model saved to: $OUTPUT_DIR"
    echo ""
    echo "Next steps:"
    echo "1. Check training logs in logs/training_logs/"
    echo "2. Evaluate on test set: bash scripts/evaluate.sh"
    echo "3. Run inference: python -m src.predict --model-path $OUTPUT_DIR/final_lora_model --text 'your text here'"
else
    echo ""
    echo "ERROR: Training failed!"
    echo "Check logs in logs/training_logs/ for details"
    exit 1
fi

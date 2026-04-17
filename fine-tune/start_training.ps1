# Start training for Qwen3.5-27B Financial NER
Write-Host "Starting Qwen3.5-27B LoRA NER Training..."
Write-Host ""

# Change to project directory
$ProjectPath = "D:\projects\DSAIGP\fine-tune"
Set-Location -Path $ProjectPath

Write-Host "Checking data files..."
if (-Join-Path $ProjectPath "data\raw\train.conll").Exists) {
    Write-Host "  [OK] Training data found"
} else {
    Write-Host "  [ERROR] Training data not found!"
    Write-Host "  Please ensure data/raw/train.conll exists"
    Write-Host ""
    Write-Host "Stopping..."
    exit 1
}

Write-Host "Checking model output directory..."
if (-Join-Path $ProjectPath "models").Exists) {
    Write-Host "  [OK] Models directory exists"
} else {
    Write-Host "  [ERROR] Models directory not found!"
    Write-Host "  Please ensure models directory exists"
    Write-Host ""
    Write-Host "Stopping..."
    exit 1
}

Write-Host "Starting training with 3 GPUs..."
Write-Host "  Configuration:"
Write-Host "  - Model: Qwen3.5-27B"
Write-Host "  - Method: LoRA Fine-tuning"
Write-Host "  - Epochs: 3"
Write-Host "  - Batch Size: 4 per GPU"
Write-Host "  - Effective Batch: 32"
Write-Host "  - Mixed Precision: FP16"
Write-Host ""
Write-Host "Training will take 1-3 hours..."
Write-Host ""

# Start training
try {
    # Set HF endpoint to avoid network issues (optional)
    $env:HF_ENDPOINT = "https://hf-mirror.com"

    accelerate launch --num_processes=3 --mixed_precision=fp16 python -m src.trainer --train-file "data\raw\train.conll" --val-file "data\raw\dev.conll" --test-file "data\raw\test.conll" --output-dir "models\qwen3.5-27b-lora-ner" --epochs 3 --batch-size 4 2>&1 | Tee-Object -VariablePath $ProjectPath\training_output.log

    if ($LASTEXITCODE -eq 0) {
        Write-Host ""
        Write-Host "=========================================="
        Write-Host "Training completed successfully!"
        Write-Host "=========================================="
        Write-Host ""
        Write-Host "Model saved to: models\qwen3.5-27b-lora-ner\final_lora_model"
        Write-Host ""
        Write-Host "Next steps:"
        Write-Host "1. Check training logs in logs\training_logs\"
        Write-Host "2. Evaluate on test set: python -m src.evaluator --model-path models\qwen3.5-27b-lora-ner\final_lora_model --test-file data\raw\test.conll"
        Write-Host "3. Run inference: python -m src.predict --model-path models\qwen3.5-27b-lora-ner\final_lora_model --text 'your text here'"
    } else {
        Write-Host ""
        Write-Host "=========================================="
        Write-Host "Training failed!"
        Write-Host "=========================================="
        Write-Host "Exit code: $LASTEXITCODE"
        Write-Host ""
        Write-Host "Check training_output.log for error details"
        exit $LASTEXITCODE
    }

} catch {
    Write-Host ""
    Write-Host "=========================================="
    Write-Host "ERROR: $($_.Exception.Message)"
    Write-Host "=========================================="
    Write-Host "Stopping..."
    exit 1
}

Write-Host ""
Write-Host "Training is running in background..."
Write-Host "You can monitor progress by checking training_output.log"
Write-Host ""
Write-Host "Note: This window will close when training completes."
Write-Host "      Press Ctrl+C to stop."

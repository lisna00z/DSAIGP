@echo off
REM Start training for Qwen3.5-27B Financial NER
echo ==========================================
echo Qwen3.5-27B Financial NER Training
echo ==========================================
echo.

echo Configuration:
echo   Model:        Qwen3.5-27B
echo   Method:       LoRA Fine-tuning
echo   Epochs:      3
echo   Batch Size:   4 per GPU
echo   GPUs:         3
echo   Precision:    FP16
echo.

echo Checking data files...
if not exist "D:\projects\DSAIGP\fine-tune\data\raw\train.conll" (
    echo [ERROR] Training data not found!
    echo Please ensure data/raw/train.conll exists
    echo.
    echo Stopping...
    pause
    exit /b 1
)

echo [OK] Training data found
echo.

if not exist "D:\projects\DSAIGP\fine-tune\models" (
    echo [ERROR] Models directory not found!
    echo Please ensure models directory exists
    echo.
    echo Stopping...
    pause
    exit /b 1
)

echo [OK] Models directory exists
echo.

echo ==========================================
echo Starting training with 3 GPUs...
echo ==========================================
echo.
echo This will take 1-3 hours to complete.
echo.
echo Training is running...
echo.
echo ==========================================
echo.
echo Monitoring:
echo   Check models\qwen3.5-27b-lora-ner\ for saved model
echo   Check logs\training_logs\ for progress
echo.

REM Start training (in background, no waiting)
cd /d "D:\projects\DSAIGP\fine-tune"
accelerate launch --num_processes=3 --mixed_precision=fp16 python -m src.trainer --train-file "data\raw\train.conll" --val-file "data/raw/dev.conll" --test-file "data/raw/test.conll" --output-dir "models\qwen3.5-27b-lora-ner" --epochs 3 --batch-size 4

echo.
echo ==========================================
echo Training started!
echo ==========================================
echo.
echo You can close this window - training will continue in background.
echo.
pause

@echo off
REM Final training script for Qwen3.5-27B Financial NER
REM This will run training to completion

echo ==========================================
echo Qwen3.5-27B LoRA Financial NER Training
echo ==========================================
echo.
echo Configuration:
echo   Model: Qwen3.5-27B with LoRA
echo   Data: 5000 train + 1000 dev + 1000 test
echo   Epochs: 3
echo   Batch Size: 4 per GPU
echo   Learning Rate: 2e-4
echo.
echo Training will start now and run to completion.
echo Estimated time: 1-3 hours
echo.
echo ==========================================
echo Starting training...
echo ==========================================
echo.

cd /d "D:\projects\DSAIGP\fine-tune"

D:\software\conda\python.exe -m src.trainer --train-file "data/raw/train.conll" --val-file "data/raw/dev.conll" --test-file "data/raw/test.conll" --output-dir "models/qwen3.5-27b-lora-ner" --epochs 3 --batch-size 4

echo.
echo ==========================================
if %ERRORLEVEL% EQU 0 (
    echo Training completed successfully!
    echo Model saved to: models/qwen3.5-27b-lora-ner
) else (
    echo Training failed with error code: %ERRORLEVEL%
    echo Check the error messages above.
)
echo ==========================================
echo.
pause

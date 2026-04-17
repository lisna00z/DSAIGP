@echo off
cd /d D:\projects\DSAIGP\fine-tune
echo Starting Qwen2.5-14B + 4-bit + LoRA training...
echo Training will run in background.
echo.
echo To monitor progress:
echo   - Check log: type D:\projects\DSAIGP\fine-tune\training_14b.log
echo   - Or run: Get-Content training_14b.log -Tail 20
echo.
set TIMESTAMP=%date% %time%
echo Training started at %TIMESTAMP%
echo.

D:\software\conda\python.exe train_14b_4bit.py >> training_14b.log 2>&1

echo Training process launched! Check training_14b.log for progress.

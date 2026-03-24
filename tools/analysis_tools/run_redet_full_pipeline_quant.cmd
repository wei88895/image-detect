@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_redet_full_pipeline.ps1" -PythonExe "C:\Users\26021\miniconda3\envs\quant\python.exe" -ConfigPath "configs/redet\redet_decouple_kdre_probe1.py" -OutputIndex 5 %*

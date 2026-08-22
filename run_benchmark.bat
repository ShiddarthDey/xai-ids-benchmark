@echo off
REM ===================================================================
REM  run_benchmark.bat  --  U-XAI-IDS FAST resumable benchmark launcher
REM
REM  Uses benchmark_fast.py: ONE pass, 95% CIs from per-sample spread,
REM  expensive metrics subsampled. ~10-100x faster than the 5-seed run,
REM  with tighter CIs (df=199 vs df=4).
REM
REM  * Keeps Windows awake (no sleep/hibernate).
REM  * Saves after every cell -> crash/shutdown safe.
REM  * Auto-resumes: if it dies, re-launch and it continues.
REM  * Regenerates figures + tables at the end.
REM
REM  Double-click to run. Edit EXTRA below to trade speed vs coverage.
REM ===================================================================

setlocal enabledelayedexpansion
cd /d "%~dp0"

powercfg /requestsoverride PROCESS python.exe SYSTEM DISPLAY AWAYMODE >nul 2>&1
powercfg /requestsoverride PROCESS py.exe SYSTEM DISPLAY AWAYMODE >nul 2>&1
where py >nul 2>&1 && (set PY=py) || (set PY=python)

REM ---- Tuning ----------------------------------------------------
REM  Fastest (~30-60 min): add  --skip-shap-deep
REM  Full incl. SHAP on LSTM/GCN (~2-4 h): leave EXTRA empty
set EXTRA=--skip-shap-deep
REM ----------------------------------------------------------------

echo ============================================================
echo  Running benchmark_fast.py  %EXTRA%
echo  (200 fidelity / 40 stability / 20 attack samples, single-pass CI)
echo ============================================================
set MAX=200
set /a n=0

:loop
set /a n+=1
echo [run_benchmark] attempt !n! of %MAX% ...
%PY% benchmark_fast.py --datasets nsl cic %EXTRA%
if !errorlevel! equ 0 goto figures
if !n! geq %MAX% goto giveup
echo [run_benchmark] ended early ^(exit !errorlevel!^). Resuming in 15s...
timeout /t 15 /nobreak >nul
goto loop

:giveup
echo [run_benchmark] Stopped after %MAX% attempts. Re-run to continue.
goto cleanup

:figures
echo.
echo ============================================================
echo  Regenerating figures and tables (with CI error bars)
echo ============================================================
%PY% make_figures_ci.py
echo.
echo [run_benchmark] ALL DONE.
echo   Results: checkpoints\evaluation_multiseed_*.json
echo   Figures: figures\  (fig2/3/4 _ci, tables_ci.txt)

:cleanup
powercfg /requestsoverride PROCESS python.exe >nul 2>&1
powercfg /requestsoverride PROCESS py.exe >nul 2>&1
echo.
pause
endlocal

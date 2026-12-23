@echo off
REM Forex rate/yield ingestion (FRED, BIS, ECB) -> forex_rates_daily
REM Run daily BEFORE predictions/retraining so rate-differential features are fresh.
REM Exit code 1 means a series failed or is stale; see logs\rates_ingestion.log.

cd /d "C:\Users\sreea\OneDrive\Desktop\sqlserver_copilot_forex"

REM Activate virtual environment
call .venv\Scripts\activate.bat
if not exist logs mkdir logs

echo Starting rate ingestion at %date% %time%
echo ==== %date% %time% ==== >> logs\rates_ingestion.log
REM Rewrite the last 30 days: BIS policy rates arrive up to ~2 weeks late
python scripts\seed_forex_rates.py --days-back 30 >> logs\rates_ingestion.log 2>&1
set EXITCODE=%errorlevel%
echo Rate ingestion completed at %date% %time% (exit code: %EXITCODE%)
exit /b %EXITCODE%

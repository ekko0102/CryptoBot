@echo off
echo Starting RL Multi-Model Paper Trader...
cd /d D:\CryptoBot
call venv\Scripts\activate.bat
start "RL Trader" /B python -u rl_live_multi.py >> logs\rl_multi_trader.log 2>&1
echo Trader started! Check logs\rl_multi_trader.log for status.
pause

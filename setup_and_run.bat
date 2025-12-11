@echo off
REM Automated setup and run script for Chess ML Engine (Windows)
REM Delegates to the Python entrypoint under scripts/

python scripts\setup_and_run.py %*

pause


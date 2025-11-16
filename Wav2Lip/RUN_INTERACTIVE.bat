@echo off
REM Quick launcher for interactive Text-to-LipSync
cd /d %~dp0
python text_to_lipsync.py --interactive
pause


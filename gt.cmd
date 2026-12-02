@echo off
rem General-Transistor launcher - keeps the working directory clean.
setlocal
set "GT_ROOT=%~dp0"
python "%GT_ROOT%gt.py" %*
exit /b %errorlevel%

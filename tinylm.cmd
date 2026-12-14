@echo off
rem Windows wrapper: run the tinylm CLI from the local .venv without activating it.
setlocal
set "ROOT=%~dp0"
set "CLI=%ROOT%.venv\Scripts\tinylm.exe"
if not exist "%CLI%" (
  echo tinylm is not set up yet.
  echo Run:  powershell -ExecutionPolicy Bypass -File .\setup.ps1
  exit /b 2
)
"%CLI%" %*

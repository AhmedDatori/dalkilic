@echo off
title Dalkilic Field Console
cd /d "%~dp0"
if not exist node_modules (
  echo Installing dependencies, first run only...
  call npm install
)
echo Starting the dashboard at http://127.0.0.1:5173 ...
start "" http://127.0.0.1:5173
call npm run dev

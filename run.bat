@echo off
cd /d "%~dp0"
if not exist node_modules\three call npm install || exit /b 1
node build.js || exit /b 1
start "" "%~dp0index.html"

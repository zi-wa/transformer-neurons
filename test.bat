@echo off
cd /d "%~dp0"
if not exist node_modules\three call npm install || goto :fail
node --test "tests/*.test.js" || goto :fail
node tests\browser_smoke.mjs || goto :fail
echo All tests passed.
exit /b 0
:fail
echo Tests failed.
exit /b 1

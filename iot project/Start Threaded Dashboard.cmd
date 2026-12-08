@echo off
setlocal
set "PI_USER=manar"
set "PI_HOST=192.168.137.226"

echo Copying the website to the Raspberry Pi...
scp "%~dp0iot_dashboard.py" %PI_USER%@%PI_HOST%:~/
if errorlevel 1 goto failed

echo Starting the website...
echo When the server says Running on, open:
echo http://%PI_HOST%:5000/visualization
echo Keep this window open while using the website. Press Ctrl+C to stop.
ssh -t %PI_USER%@%PI_HOST% "cd ~ && python3 iot_dashboard.py --led --light --light-led"
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
echo The command failed. Check the message above and confirm the Pi is on.
pause
exit /b 1

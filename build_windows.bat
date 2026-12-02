@echo off
setlocal
cd /d %~dp0

python -m PyInstaller ^
  --noconfirm ^
  --clean ^
  --windowed ^
  --name ELSRASSI ^
  --collect-all PySide6 ^
  --collect-all matplotlib ^
  desktop_app.py

echo.
echo Build complete.
echo Executable folder: dist\ELSRASSI\
pause

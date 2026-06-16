@echo off
cd /d "%~dp0mindguard"
if not exist "app.py" (
  echo Error: mindguard\app.py not found.
  exit /b 1
)
streamlit run app.py

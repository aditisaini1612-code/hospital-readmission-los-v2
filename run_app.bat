@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Creating the project's Python environment...
  py -m venv .venv
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py

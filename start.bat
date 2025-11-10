@echo off
echo Creating Python virtual environment...
python -m venv .venv

echo Activating virtual environment...
call .venv\Scripts\activate.bat

echo Installing required packages...
python -m pip install --upgrade pip
pip install flask pandas numpy joblib matplotlib openpyxl xgboost

echo Starting the Flask application...
python app.py

pause
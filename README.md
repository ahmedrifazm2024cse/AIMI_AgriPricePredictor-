# Agricultural Price Prediction Application

This is a Flask-based web application for predicting agricultural commodity prices.

## Requirements
- Python 3.x
- Windows OS

## Quick Start
1. Make sure you have Python installed on your system
2. Double-click `start.bat` to run the application
3. Open your web browser and go to http://127.0.0.1:5000
4. Select a crop and market to get price predictions

## Files Required
- `app.py`: Main application file
- `price_predictor.pkl`: Trained model file
- `agri_price_dataset.xlsx`: Dataset file
- `start.bat`: Setup and run script

## Manual Setup (if start.bat doesn't work)
```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
.venv\Scripts\activate

# Install required packages
pip install flask pandas numpy joblib matplotlib openpyxl xgboost

# Run the application
python app.py
```

## Accessing the Application
After running the application:
1. Open your web browser
2. Go to http://127.0.0.1:5000
3. Select a crop and market from the dropdowns
4. Click "Predict" to get price predictions

## Stopping the Application
Press Ctrl+C in the command window to stop the server.
# app.py
from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
from datetime import datetime

# ---------- Config ----------
DATA_PATH = r"agri_price_dataset.xlsx"  # Excel file should be in the same directory as app.py
MODEL_PATH = "price_predictor.pkl"
STATIC_IMG = "static/trend.png"
LAST_N = 30   # how many historical points to show

app = Flask(__name__)

# ---------- Load dataset ----------
df = pd.read_excel(DATA_PATH)
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values(['Commodity', 'Market', 'Date']).reset_index(drop=True)

# Create lag + rolling features
group = df.groupby(['Commodity', 'Market'])
for lag in [1, 2, 3, 7]:
    df[f'lag_{lag}'] = group['Modal_Price'].shift(lag)
for win in [3, 7]:
    df[f'rollmean_{win}'] = group['Modal_Price'].shift(1).rolling(win).mean()

# Numeric columns
original_numeric = [
    'Min_Price','Max_Price','Arrivals_Tonnes','Rainfall_mm','Temperature_C',
    'Humidity_%','Soil_Moisture_%','Fertilizer_Usage_kg','Pesticide_Usage_kg',
    'Transport_Cost_Rs','Demand_Index'
]

# ---------- Load model ----------
model = None
if os.path.exists(MODEL_PATH):
    try:
        model = joblib.load(MODEL_PATH)
        print("✅ Model loaded:", MODEL_PATH)
    except Exception as e:
        print("❌ Error loading model:", e)
else:
    print("⚠️ Model file not found at", MODEL_PATH)

# Dropdown values
crops = sorted(df['Commodity'].unique().tolist())
markets = sorted(df['Market'].unique().tolist())

# ---------- Helper ----------
def build_input_row(subset, model):
    """Build feature row for prediction"""
    if model is not None and hasattr(model, "feature_names_in_"):
        feature_order = list(model.feature_names_in_)
    else:
        feature_order = original_numeric + [f"lag_{i}" for i in [1,2,3,7]] + [f"rollmean_{w}" for w in [3,7]]

    last = subset.iloc[-1]  # latest row
    input_dict = {}

    for feat in feature_order:
        if feat in subset.columns:
            val = last[feat]
            if pd.isna(val):
                if feat.startswith("lag_"):
                    n = int(feat.split("_")[1])
                    if len(subset) > n:
                        val = subset['Modal_Price'].iloc[-1 - n]
                    else:
                        val = subset['Modal_Price'].mean()
                elif feat.startswith("rollmean_"):
                    w = int(feat.split("_")[1])
                    if len(subset) >= w:
                        val = subset['Modal_Price'].iloc[-w:].mean()
                    else:
                        val = subset['Modal_Price'].mean()
                else:
                    val = subset[feat].median() if feat in subset else subset['Modal_Price'].mean()
        else:
            val = subset['Modal_Price'].mean()

        if pd.isna(val):
            val = subset['Modal_Price'].mean()
        input_dict[feat] = val

    return pd.DataFrame([input_dict], columns=feature_order)

# ---------- Main route ----------
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    pred_date = None
    stats = {}
    chart_path = None
    info_message = None

    if request.method == "POST":
        crop = request.form.get("crop")
        market = request.form.get("market")

        subset = df[(df['Commodity'] == crop) & (df['Market'] == market)].copy()
        subset = subset.sort_values("Date").reset_index(drop=True)

        if subset.empty:
            info_message = "No historical data for this Commodity+Market."
        else:
            if model is None:
                prediction = "Model not loaded on server."
            else:
                try:
                    X_input = build_input_row(subset, model)
                    pred_val = model.predict(X_input)[0]
                    prediction = round(float(pred_val), 2)
                    pred_date = datetime.today()  # 👈 use today instead of dataset last date
                except Exception as e:
                    prediction = f"Prediction error: {e}"

            # stats
            last_n = subset.tail(LAST_N)
            stats = {
                "Average Price": round(float(last_n["Modal_Price"].mean()), 2),
                "Min Price": round(float(last_n["Modal_Price"].min()), 2),
                "Max Price": round(float(last_n["Modal_Price"].max()), 2),
                "Total Arrivals": round(float(last_n["Arrivals_Tonnes"].sum()), 2),
                "Avg Rainfall (mm)": round(float(last_n["Rainfall_mm"].mean()), 2),
                "Avg Temperature (°C)": round(float(last_n["Temperature_C"].mean()), 2),
                "Avg Humidity (%)": round(float(last_n["Humidity_%"].mean()), 2),
                "Avg Soil Moisture (%)": round(float(last_n["Soil_Moisture_%"].mean()), 2),
            }

            # chart
            plt.figure(figsize=(7,3.5))
            plt.plot(last_n['Date'], last_n['Modal_Price'], marker='o', label=f'Historical (last {len(last_n)})')
            if isinstance(prediction, (int, float, np.floating)):
                plt.scatter([pred_date], [prediction], color='red', marker='X', s=100,
                            label=f'Predicted ({pred_date.strftime("%d-%m-%Y")})')
                plt.axhline(prediction, color='red', linestyle='--', linewidth=0.8)
            plt.title(f"Price Trend for {crop} in {market}")
            plt.xlabel("Date")
            plt.ylabel("Modal_Price")
            plt.xticks(rotation=45)
            plt.legend()
            if not os.path.exists("static"):
                os.makedirs("static")
            plt.tight_layout()
            plt.savefig(STATIC_IMG, bbox_inches='tight')
            plt.close()
            chart_path = STATIC_IMG

    return render_template("index.html",
                           crops=crops,
                           markets=markets,
                           prediction=prediction,
                           pred_date=(pred_date.strftime("%d-%m-%Y") if pred_date else None),
                           stats=stats,
                           chart=chart_path,
                           info_message=info_message)

if __name__ == "__main__":
    app.run(debug=True)

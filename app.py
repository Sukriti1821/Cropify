from flask import Flask, render_template, request, flash, redirect, url_for
import pickle
import pandas as pd
import numpy as np
import os

app = Flask(__name__)
app.secret_key = "supersecretkey"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "crop_model.pkl")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ Model file not found at: {MODEL_PATH}. Please train and save the model first.")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

print("✅ Model loaded successfully!")
@app.route('/')
def splash():
    return render_template('splash.html')  # First splash screen

@app.route('/home')
def home():
    return render_template('index.html')  # Main page with form
@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        try:
            N = float(request.form["Nitrogen"])
            P = float(request.form["Phosphorus"])
            K = float(request.form["Potassium"])
            temp = float(request.form["Temperature"])
            humidity = float(request.form["Humidity"])
            ph = float(request.form["pH"])
            rainfall = float(request.form["Rainfall"])

            # Prepare features
            features = [[N, P, K, temp, humidity, ph, rainfall]]

            # Predict crop
            prediction = model.predict(features)[0]

            # If model supports probability
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(features)
                confidence = round(np.max(probabilities) * 100, 2)
            else:
                confidence = "N/A"

            return render_template('predict.html', prediction=prediction, confidence=confidence)

        except Exception as e:
            flash(f"⚠️ Error: {str(e)}", "danger")
            return redirect(url_for("home"))

    # If GET request → just show form
    return render_template('predict.html')
@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/about')
def about():
    return render_template('about.html')
@app.route('/analytics')
def analytics():
    try:
        data_path = os.path.join(BASE_DIR, "data", "Crop_recommendation.csv")
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        flash("⚠️ Dataset not found. Please make sure 'data/Crop_recommendation.csv' exists.", "warning")
        return redirect(url_for("home"))

    # Crop distribution
    crop_counts = df["label"].value_counts()
    crop_labels = list(crop_counts.index)
    crop_values = [int(v) for v in crop_counts.values]  # ✅ Convert to Python int

    # Top 6 crops by rainfall
    rainfall_avg = df.groupby("label")["rainfall"].mean().sort_values(ascending=False).head(6)
    rainfall_labels = list(rainfall_avg.index)
    rainfall_data = [float(v) for v in rainfall_avg.values]  # ✅ Convert to float

    # Average temperature and humidity
    temp_humidity_avg = (
        df.groupby("label")[["temperature", "humidity"]]
        .mean()
        .sort_values("temperature", ascending=False)
        .head(6)
    )
    temp_humidity_labels = list(temp_humidity_avg.index)
    avg_temp = [float(v) for v in temp_humidity_avg["temperature"].values]  # ✅ Convert to float
    avg_humidity = [float(v) for v in temp_humidity_avg["humidity"].values]  # ✅ Convert to float

    return render_template(
        "analytics.html",
        crop_labels=crop_labels,
        crop_counts=crop_values,          # ✅ Now safe
        rainfall_labels=rainfall_labels,
        rainfall_data=rainfall_data,
        temp_humidity_labels=temp_humidity_labels,
        avg_temp=avg_temp,
        avg_humidity=avg_humidity
    )


if __name__ == "__main__":
    app.run(debug=True)

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import pickle

# ===============================
# 🌾 1. File Paths Setup
# ===============================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "Crop_recommendation.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "crop_model.pkl")

# ===============================
# 📘 2. Load and Inspect Dataset
# ===============================
print(f"📂 Loading dataset from: {DATA_PATH}")
data = pd.read_csv(DATA_PATH)

if data.isnull().sum().any():
    print("⚠️ Warning: Missing values found. Filling with column means...")
    data.fillna(data.mean(), inplace=True)

print(f"✅ Dataset loaded successfully with {data.shape[0]} samples and {data.shape[1]} columns.")

# ===============================
# 🔍 3. Split Features and Target
# ===============================
X = data.drop('label', axis=1)
y = data['label']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ===============================
# 🌲 4. Train the Random Forest Model
# ===============================
print("🚀 Training RandomForestClassifier with balanced classes...")
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight='balanced',
    max_depth=15,
    min_samples_leaf=2,
    n_jobs=-1
)
model.fit(X_train, y_train)

# ===============================
# 📊 5. Evaluate Model
# ===============================
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"✅ Model Accuracy: {acc*100:.2f}%")
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred))

# ===============================
# 💾 6. Save Model
# ===============================
os.makedirs(MODEL_DIR, exist_ok=True)
with open(MODEL_PATH, "wb") as f:
    pickle.dump(model, f)

print(f"🎯 Model saved successfully at: {MODEL_PATH}")

# ===============================
# 🧠 7. Example Test (Optional)
# ===============================
sample = X.sample(1, random_state=42)
predicted_crop = model.predict(sample)[0]
print(f"\n🌿 Example Prediction -> Input: {sample.values.tolist()} | Crop: {predicted_crop}")

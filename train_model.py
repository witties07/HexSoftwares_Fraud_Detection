import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import joblib
import os

print("Generating synthetic financial transaction data...")
np.random.seed(42)

# 1. Generate Normal Transactions (98% of data)
n_normal = 5000
normal_data = pd.DataFrame({
    'amount': np.random.normal(50, 20, n_normal), # Average $50, std dev $20
    'time_since_last_txn': np.random.exponential(10, n_normal),
    'location_distance_km': np.random.exponential(5, n_normal)
})

# 2. Generate Fraudulent Transactions / Anomalies (2% of data)
n_fraud = 100
fraud_data = pd.DataFrame({
    'amount': np.random.normal(5000, 1000, n_fraud), # Huge amounts
    'time_since_last_txn': np.random.uniform(0, 1, n_fraud), # rapid succession
    'location_distance_km': np.random.normal(1000, 200, n_fraud) # far away
})

# Combine and shuffle
data = pd.concat([normal_data, fraud_data]).sample(frac=1).reset_index(drop=True)

# Ensure no negative values for amounts or distances
data = data.clip(lower=0)

print(f"Data ready. Total records: {len(data)}")

# 3. Train the Anomaly Detection Model
print("Training Isolation Forest model...")
# contamination is the expected proportion of outliers (fraud)
model = IsolationForest(n_estimators=100, contamination=0.02, random_state=42)
model.fit(data)

# 4. Save the model
model_filename = 'fraud_model.joblib'
joblib.dump(model, model_filename)
print(f"Model successfully trained and saved as '{model_filename}'")
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import os

app = FastAPI(
    title="Financial Fraud Detection API",
    description="Real-time anomaly detection for financial transactions using Machine Learning."
)

# Load the trained model at startup
MODEL_PATH = "fraud_model.joblib"
model = None

@app.on_event("startup")
def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print("Model loaded successfully.")
    else:
        print("Warning: Model not found. Please run train_model.py first.")

# Define the expected data structure from the client
class TransactionInfo(BaseModel):
    transaction_id: str
    amount: float
    time_since_last_txn: float
    location_distance_km: float

@app.post("/detect")
async def detect_fraud(transaction: TransactionInfo):
    if model is None:
        raise HTTPException(status_code=500, detail="Machine learning model is not initialized.")

    # Convert incoming JSON payload into a DataFrame for the model
    input_data = pd.DataFrame([{
        'amount': transaction.amount,
        'time_since_last_txn': transaction.time_since_last_txn,
        'location_distance_km': transaction.location_distance_km
    }])

    # Predict: 1 represents normal, -1 represents an anomaly (fraud)
    prediction = model.predict(input_data)[0]
    
    # Get the anomaly score (lower means more abnormal)
    score = model.decision_function(input_data)[0]

    is_fraud = bool(prediction == -1)

    return {
        "transaction_id": transaction.transaction_id,
        "is_fraud_anomaly": is_fraud,
        "anomaly_score": float(score),
        "status": "Blocked" if is_fraud else "Approved"
    }

@app.get("/")
async def root():
    return {"message": "Fraud Detection API is running. Send POST requests to /detect"}
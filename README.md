# Real-Time Financial Fraud Detection System

This repository contains a Machine Learning and API pipeline designed to identify unusual patterns and anomalies in financial transactions to prevent fraudulent activities. 

Unlike traditional rule-based systems, this project utilizes Scikit-Learn's `IsolationForest` to dynamically flag anomalies based on transaction amount, frequency, and location distances. The model is served in real-time using a blazing-fast `FastAPI` backend.

## Architecture
1. **Model Training (`train_model.py`):** Generates synthetic transaction data and trains an Isolation Forest model to detect outliers.
2. **Inference API (`app.py`):** A FastAPI server that loads the pre-trained model and evaluates new transactions in milliseconds.

## Setup Instructions

### 1. Create a Virtual Environment (Recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
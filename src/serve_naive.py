# src/serve_naive.py
"""
Serve fraud detection model as a REST API - NAIVE VERSION.

This is a simple API that:
1. Loads the trained model at startup
2. Accepts transaction data via POST request
3. Returns fraud prediction

We'll improve this with validation, monitoring, and better
model loading in later sections.
"""
import pickle
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Optional
print("Loading model...")
with open("models/fraud_model.pkl", "rb") as f:
    model,encoder = pickle.load(f)
print("Model loaded successfully!")

app=FastAPI(
    title="Fraud Detection API",
    description="""Predict whether a transaction is fraudulent.
    This API accepts transcation details and returns:
    -whether the transaction is fraud or not
    -the prob of fraude from 0 to 1
    
    *Note- this is a naive version without validation/monitoring.""",

    version="1.0.0"
)

class Transaction(BaseModel):
    amount: float = Field(..., description="Transaction amount in dollars", 
                          example=100.0)
    hour: int = Field(..., ge=0, le=23, description="Hour of the transaction(0-23)", example=14)
    day_of_week: int = Field(..., ge=0, le=6, description="Day of the week(0=Monday, 6=Sunday)", example=2)
    merchant_category: str = Field(..., description="Category of the merchant", example="online")

class PredictionResponse(BaseModel):
    is_fraud: bool = Field(..., description="Whether the transaction is predicted to be fraudulent")
    fraud_probability: float = Field(description="Probability of the transaction being fraudulent(0 to 1)")

@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: Transaction):
    """
    Predict whether a transaction is fraudulent.
    
    Takes transaction details as input and returns a fraud prediction and probability.
    """
    data=transaction.dict()
    try:
        data["merchant_encoded"]=encoder.transform([data["merchant_category"]])[0]
    except ValueError:
        data["merchant_encoded"]=0
         # Prepare features in the same order as training
    X = [[
        data["amount"],
        data["hour"],
        data["day_of_week"],
        data["merchant_encoded"]
    ]]
    
    # Get prediction and probability
    prediction = model.predict(X)[0]
    probability = model.predict_proba(X)[0][1]  # Probability of class 1 (fraud)
    
    return PredictionResponse(
        is_fraud=bool(prediction),
        fraud_probability=round(float(probability), 4)
    )

@app.get("/health")
def health_check():
    """
    Health check endpoint.
    
    Returns the status of the API. Useful for:
    - Load balancer health checks
    - Kubernetes liveness probes
    - Monitoring systems
    """
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }

@app.get("/")
def root():
    """Root endpoint with API information."""
    return {
        "message": "Fraud Detection API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }
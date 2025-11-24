"""
REST API for Fraud Detection Service
Exposes the fraud detection model via HTTP endpoints
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional
import pandas as pd
from ..prediction.predict import load_model, predict_fraud
from ..features.process_data import process_features
import joblib
import os
from datetime import datetime

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="API for detecting fraudulent credit card transactions",
    version="1.0.0"
)

   # Global model variable (loaded once at startup)
model = None
model_path = 'models/fraud_model.joblib'


@app.on_event("startup")
async def load_model_on_startup():
    """Load the model when the API starts"""
    global model
    try:
        if os.path.exists(model_path):
            model = load_model(model_path)
            print(f"Model loaded successfully from {model_path}")
        else:
            print(f"Warning: Model not found at {model_path}. Please train the model first using: python main.py")
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        model = None


# Pydantic models for request/response
class Transaction(BaseModel):
    """Single transaction data model"""
    trans_date_trans_time: str = Field(..., description="Transaction timestamp (YYYY-MM-DD HH:MM:SS)")
    cc_num: Optional[str] = Field(None, description="Credit card number")
    merchant: str = Field(..., description="Merchant name")
    category: str = Field(..., description="Transaction category")
    amt: float = Field(..., description="Transaction amount", gt=0)
    first: Optional[str] = Field(None, description="Customer first name")
    last: Optional[str] = Field(None, description="Customer last name")
    gender: Optional[str] = Field(None, description="Customer gender (M/F)")
    street: Optional[str] = Field(None, description="Street address")
    city: Optional[str] = Field(None, description="City")
    state: Optional[str] = Field(None, description="State")
    zip: Optional[str] = Field(None, description="ZIP code")
    lat: float = Field(..., description="Customer latitude")
    long: float = Field(..., description="Customer longitude")
    city_pop: Optional[int] = Field(None, description="City population")
    job: Optional[str] = Field(None, description="Customer job")
    dob: Optional[str] = Field(None, description="Date of birth")
    merch_lat: float = Field(..., description="Merchant latitude")
    merch_long: float = Field(..., description="Merchant longitude")
    
    class Config:
        schema_extra = {
            "example": {
                "trans_date_trans_time": "2020-06-21 12:14:25",
                "cc_num": "1234567890123456",
                "merchant": "fraud_Kirlin and Sons",
                "category": "gas_transport",
                "amt": 4.97,
                "first": "Robert",
                "last": "Smith",
                "gender": "M",
                "street": "123 Main St",
                "city": "Chicago",
                "state": "IL",
                "zip": "60601",
                "lat": 41.8781,
                "long": -87.6298,
                "city_pop": 2695598,
                "job": "Mechanical engineer",
                "dob": "1990-01-15",
                "merch_lat": 41.8781,
                "merch_long": -87.6298
            }
        }


class PredictionResponse(BaseModel):
    """Response model for fraud prediction"""
    is_fraud: bool = Field(..., description="Fraud prediction (True/False)")
    fraud_probability: float = Field(..., description="Probability of fraud (0-1)")
    transaction_id: Optional[str] = Field(None, description="Transaction identifier")


class BatchPredictionRequest(BaseModel):
    """Request model for batch predictions"""
    transactions: List[Transaction] = Field(..., description="List of transactions to predict")
    threshold: Optional[float] = Field(0.5, description="Fraud probability threshold", ge=0, le=1)


class BatchPredictionResponse(BaseModel):
    """Response model for batch predictions"""
    predictions: List[PredictionResponse] = Field(..., description="List of predictions")
    total_transactions: int = Field(..., description="Total number of transactions")
    fraud_count: int = Field(..., description="Number of predicted fraud cases")


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool


@app.get("/", tags=["General"])
async def root():
    """Root endpoint"""
    return {
        "message": "Credit Card Fraud Detection API",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
async def predict_single(transaction: Transaction):
    """
    Predict fraud for a single transaction
    
    Args:
        transaction: Transaction data
        
    Returns:
        PredictionResponse with fraud prediction and probability
    """
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train the model first using main.py"
        )
    
    try:
        # Convert transaction to DataFrame
        df = pd.DataFrame([transaction.dict()])
        
        # Make prediction
        result = predict_fraud_with_model(df, model)
        
        return PredictionResponse(
            is_fraud=bool(result['is_fraud_pred'].iloc[0]),
            fraud_probability=float(result['fraud_probability'].iloc[0])
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Predictions"])
async def predict_batch(request: BatchPredictionRequest):
    """
    Predict fraud for multiple transactions (batch)
    
    Args:
        request: BatchPredictionRequest with list of transactions and threshold
        
    Returns:
        BatchPredictionResponse with all predictions
    """
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train the model first using main.py"
        )
    
    try:
        # Convert transactions to DataFrame
        transactions_dict = [t.dict() for t in request.transactions]
        df = pd.DataFrame(transactions_dict)
        
        # Make predictions
        result = predict_fraud_with_model(df, model, threshold=request.threshold)
        
        # Format predictions
        predictions = [
            PredictionResponse(
                is_fraud=bool(row['is_fraud_pred']),
                fraud_probability=float(row['fraud_probability'])
            )
            for _, row in result.iterrows()
        ]
        
        fraud_count = int(result['is_fraud_pred'].sum())
        
        return BatchPredictionResponse(
            predictions=predictions,
            total_transactions=len(predictions),
            fraud_count=fraud_count
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")


def predict_fraud_with_model(df, model, threshold=0.5):
    """
    Helper function to make predictions using a loaded model
    
    Args:
        df: DataFrame with transaction data
        model: Loaded model
        threshold: Probability threshold for fraud classification
        
    Returns:
        DataFrame with predictions
    """
    # Get expected feature names from the model (sklearn stores these)
    if hasattr(model, 'feature_names_in_'):
        expected_feature_names = list(model.feature_names_in_)
    else:
        expected_feature_names = None
    
    # Process features
    df_processed, feature_cols, _ = process_features(df)
    
    # If we have expected feature names from the model, use those
    if expected_feature_names is not None:
        # Ensure all expected features exist (add missing ones with 0)
        for col in expected_feature_names:
            if col not in df_processed.columns:
                df_processed[col] = 0
        # Use expected feature names in the correct order
        feature_cols = expected_feature_names
    else:
        # Fallback: ensure all processed features exist
        for col in feature_cols:
            if col not in df_processed.columns:
                df_processed[col] = 0
    
    # Extract features in the correct order
    X = df_processed[feature_cols].fillna(0)
    
    # Make predictions
    fraud_probabilities = model.predict_proba(X)[:, 1]
    fraud_predictions = (fraud_probabilities >= threshold).astype(int)
    
    # Add predictions to original dataframe
    df_result = df.copy()
    df_result['fraud_probability'] = fraud_probabilities
    df_result['is_fraud_pred'] = fraud_predictions
    
    return df_result


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


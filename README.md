# Credit Card Fraud Detection

A Data Science project to detect fraudulent credit card transactions using machine learning.

## Project Structure

```
credit-card-fraud-dev/
├── .github/
│   └── workflows/          # CI/CD workflows
│       ├── test.yml        # Automated testing
│       └── train.yml       # Automated training
├── config/                 # Configuration files
│   ├── training_config.yaml
│   ├── model_config.yaml
│   └── load_config.py
├── data/                   # Data files
│   ├── fraudTrain.csv      # Training dataset
│   └── fraudTest.csv       # Test dataset
├── docs/                   # Documentation
│   └── (various guides)
├── logs/                   # Log files
├── mlops/                  # MLOps components
│   ├── mlflow_tracking.py
│   ├── model_registry.py
│   └── registry/
├── models/                 # Saved models
│   └── fraud_model_*.joblib
├── scripts/                # Pipeline scripts
│   ├── main.py            # Basic pipeline
│   └── main_mlops.py      # MLOps pipeline
├── src/                    # Source code
│   └── fraud_detection/
│       ├── data/          # Data loading
│       ├── features/      # Feature engineering
│       ├── models/        # Model training
│       ├── prediction/    # Predictions
│       └── api/           # REST API
├── tests/                  # Test files
│   ├── fixtures/
│   └── test_*.py
├── .gitignore
├── env.example            # Environment variables template
├── pyproject.toml        # Package configuration
├── requirements.txt      # Python dependencies
└── README.md             # This file
```

## Features

- **Data Ingestion**: Loads training and test data from CSV files
- **Feature Engineering**: 
  - Extracts datetime features (hour, day, month, cyclical encoding)
  - Calculates distance between customer and merchant locations
  - Handles categorical variables (merchant, category, gender, etc.)
  - Log transformation for transaction amounts
- **Model Training**: Random Forest classifier with balanced class weights
- **Model Evaluation**: Comprehensive metrics including ROC AUC, confusion matrix
- **Predictions**: Easy-to-use prediction interface for new transactions
- **REST API**: FastAPI-based HTTP service for real-time fraud detection

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Run Complete Pipeline

To run the entire pipeline (ingestion → processing → training → evaluation):

**Basic pipeline**:
```bash
python scripts/main.py
```

**MLOps pipeline** (with tracking and versioning):
```bash
python scripts/main_mlops.py
```

**Or install as package and use scripts**:
```bash
pip install -e .
fraud-train        # Basic pipeline
fraud-train-mlops  # MLOps pipeline
```

This will:
1. Load training and test data
2. Process and engineer features
3. Train a Random Forest model
4. Evaluate the model on test data
5. Display feature importances
6. Make sample predictions

### Individual Modules

#### Load Data
```python
from load_data import load_train_data, load_test_data

train_df = load_train_data('data/fraudTrain.csv')
test_df = load_test_data('data/fraudTest.csv')
```

#### Process Data
```python
from process_data import prepare_train_test

X_train, y_train, X_test, y_test, feature_cols, label_encoders = prepare_train_test(
    train_df, test_df
)
```

#### Train Model
```python
from train_model import train_fraud_model

model = train_fraud_model(X_train, y_train, 'models/fraud_model.joblib')
```

#### Make Predictions
```python
from predict import predict_fraud

# Load your transaction data
new_transactions = pd.read_csv('your_data.csv')

# Make predictions
predictions = predict_fraud(new_transactions, 'models/fraud_model.joblib')

# Results include:
# - fraud_probability: Probability of fraud (0-1)
# - is_fraud_pred: Binary prediction (0 or 1)
```

### REST API Service

The project includes a REST API to expose the fraud detection model as a web service.

#### Start the API Server

First, make sure you've trained the model:
```bash
python main.py
```

Then start the API server:
```bash
python api.py
```

Or using uvicorn directly:
```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

#### API Documentation

Once the server is running, visit:
- **Interactive API Docs**: http://localhost:8000/docs (Swagger UI)
- **Alternative Docs**: http://localhost:8000/redoc (ReDoc)

#### API Endpoints

**Health Check**
```bash
GET /health
```
Returns the API status and whether the model is loaded.

**Single Prediction**
```bash
POST /predict
Content-Type: application/json

{
  "trans_date_trans_time": "2020-06-21 12:14:25",
  "merchant": "fraud_Kirlin and Sons",
  "category": "gas_transport",
  "amt": 4.97,
  "lat": 41.8781,
  "long": -87.6298,
  "merch_lat": 41.8781,
  "merch_long": -87.6298,
  "gender": "M",
  "state": "IL",
  "city_pop": 2695598
}
```

Response:
```json
{
  "is_fraud": false,
  "fraud_probability": 0.0234
}
```

**Batch Predictions**
```bash
POST /predict/batch
Content-Type: application/json

{
  "transactions": [
    {
      "trans_date_trans_time": "2020-06-21 12:14:25",
      "merchant": "fraud_Kirlin and Sons",
      "category": "gas_transport",
      "amt": 4.97,
      "lat": 41.8781,
      "long": -87.6298,
      "merch_lat": 41.8781,
      "merch_long": -87.6298
    }
  ],
  "threshold": 0.5
}
```

#### Example API Usage (Python)

```python
import requests

# Single prediction
response = requests.post(
    "http://localhost:8000/predict",
    json={
        "trans_date_trans_time": "2020-06-21 12:14:25",
        "merchant": "fraud_Kirlin and Sons",
        "category": "gas_transport",
        "amt": 4.97,
        "lat": 41.8781,
        "long": -87.6298,
        "merch_lat": 41.8781,
        "merch_long": -87.6298,
        "gender": "M",
        "state": "IL",
        "city_pop": 2695598
    }
)
result = response.json()
print(f"Fraud: {result['is_fraud']}, Probability: {result['fraud_probability']}")
```

#### Example API Usage (cURL)

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "trans_date_trans_time": "2020-06-21 12:14:25",
    "merchant": "fraud_Kirlin and Sons",
    "category": "gas_transport",
    "amt": 4.97,
    "lat": 41.8781,
    "long": -87.6298,
    "merch_lat": 41.8781,
    "merch_long": -87.6298
  }'
```

## Model Details

- **Algorithm**: Random Forest Classifier
- **Parameters**:
  - n_estimators: 100
  - max_depth: 20
  - class_weight: 'balanced' (handles imbalanced data)
- **Features**: ~20+ engineered features including:
  - Transaction amount (original and log-transformed)
  - Time features (hour, day, month with cyclical encoding)
  - Distance between customer and merchant
  - Categorical encodings (merchant, category, gender, state, job)

## Data Format

The input CSV files should contain the following columns:
- `trans_date_trans_time`: Transaction timestamp
- `cc_num`: Credit card number
- `merchant`: Merchant name
- `category`: Transaction category
- `amt`: Transaction amount
- `first`, `last`: Customer name
- `gender`: Customer gender
- `street`, `city`, `state`, `zip`: Customer address
- `lat`, `long`: Customer location coordinates
- `merch_lat`, `merch_long`: Merchant location coordinates
- `city_pop`: City population
- `job`: Customer job
- `dob`: Date of birth
- `is_fraud`: Fraud label (0 or 1) - only required for training data

## Notes

- This project runs locally only (no cloud dependencies)
- The model is saved as a joblib file for easy reuse
- Feature engineering handles missing values and unseen categories
- The model uses balanced class weights to handle imbalanced fraud data

## Requirements

- Python 3.7+
- pandas
- numpy
- scikit-learn
- joblib
- fastapi
- uvicorn
- pydantic

## Docker Deployment

### Prerequisites
- Docker installed on your system
- Docker Compose (optional, for easier management)

### Quick Start with Docker

#### Option 1: Using Docker Compose (Recommended)

1. **Start the API service:**
```bash
docker-compose up -d api
```

2. **Access the API:**
- API: http://localhost:8000
- Interactive docs: http://localhost:8000/docs
- Health check: http://localhost:8000/health

3. **View logs:**
```bash
docker-compose logs -f api
```

4. **Stop the service:**
```bash
docker-compose down
```

#### Option 2: Using Docker directly

1. **Build the image:**
```bash
docker build -t fraud-detection-api -f Dockerfile.api .
```

2. **Run the container:**
```bash
docker run -d \
  --name fraud-api \
  -p 8000:8000 \
  -v $(pwd)/models:/app/models:ro \
  -v $(pwd)/data:/app/data:ro \
  fraud-detection-api
```

3. **Check if running:**
```bash
docker ps
curl http://localhost:8000/health
```

4. **View logs:**
```bash
docker logs fraud-api
```

5. **Stop the container:**
```bash
docker stop fraud-api
docker rm fraud-api
```

### Training with Docker

**Note**: Make sure you have trained the model first (see Usage section) or the API will not have a model to load.

To train the model using Docker:

```bash
# Using Docker Compose
docker-compose --profile training run --rm training

# Or using Docker directly
docker build -t fraud-detection-train -f Dockerfile.train .
docker run --rm \
  -v $(pwd)/data:/app/data:rw \
  -v $(pwd)/models:/app/models:rw \
  fraud-detection-train
```

### Important Notes

- **Model Required**: The API container requires `models/fraud_model.joblib` to exist. Train the model first or mount a pre-trained model.
- **Data Volumes**: Data and models are mounted as volumes, so they persist on your host machine.
- **Port**: The API runs on port 8000 by default. Change the port mapping if needed: `-p 8080:8000`

For more details, see `DOCKER_IMPLEMENTATION_GUIDE.md`.


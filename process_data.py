"""
Data Processing and Feature Engineering Module
Processes raw transaction data and creates features for fraud detection
"""

import pandas as pd
import numpy as np
from datetime import datetime


def extract_datetime_features(df):
    """
    Extract features from transaction datetime
    
    Args:
        df: DataFrame with 'trans_date_trans_time' column
        
    Returns:
        DataFrame: DataFrame with additional datetime features
    """
    df = df.copy()
    
    # Convert to datetime
    df['trans_date_trans_time'] = pd.to_datetime(df['trans_date_trans_time'])
    
    # Extract time features
    df['hour'] = df['trans_date_trans_time'].dt.hour
    df['day_of_week'] = df['trans_date_trans_time'].dt.dayofweek
    df['day_of_month'] = df['trans_date_trans_time'].dt.day
    df['month'] = df['trans_date_trans_time'].dt.month
    
    # Cyclical encoding for time features
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    return df


def calculate_distance(lat1, lon1, lat2, lon2):
    """
    Calculate distance between two coordinates using Haversine formula
    
    Args:
        lat1, lon1: First point coordinates
        lat2, lon2: Second point coordinates
        
    Returns:
        Series: Distance in kilometers
    """
    R = 6371  # Earth radius in kilometers
    
    lat1_rad = np.radians(lat1)
    lat2_rad = np.radians(lat2)
    delta_lat = np.radians(lat2 - lat1)
    delta_lon = np.radians(lon2 - lon1)
    
    a = np.sin(delta_lat/2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(delta_lon/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    
    return R * c


def process_features(df):
    """
    Process and engineer features from raw transaction data
    
    Args:
        df: Raw transaction DataFrame
        
    Returns:
        DataFrame: Processed DataFrame with engineered features
    """
    df = df.copy()
    
    print("Processing features...")
    
    # Extract datetime features
    df = extract_datetime_features(df)
    
    # Calculate distance between customer and merchant
    df['distance'] = calculate_distance(
        df['lat'], df['long'],
        df['merch_lat'], df['merch_long']
    )
    
    # Log transform amount (helps with skewed distributions)
    df['amt_log'] = np.log1p(df['amt'])
    
    # Encode categorical variables
    categorical_cols = ['merchant', 'category', 'gender', 'state', 'job']
    
    # One-hot encode categories (using top categories to avoid too many features)
    for col in ['category', 'gender']:
        if col in df.columns:
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
            df = pd.concat([df, dummies], axis=1)
    
    # Label encode other categoricals (simpler approach)
    from sklearn.preprocessing import LabelEncoder
    label_encoders = {}
    
    for col in ['merchant', 'state', 'job']:
        if col in df.columns:
            le = LabelEncoder()
            df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le
    
    # Select features for modeling
    feature_cols = [
        'amt', 'amt_log',
        'hour', 'day_of_week', 'day_of_month', 'month',
        'hour_sin', 'hour_cos', 'day_sin', 'day_cos',
        'distance',
        'city_pop',
        'gender_M',
    ]
    
    # Add category dummies
    category_cols = [col for col in df.columns if col.startswith('category_')]
    feature_cols.extend(category_cols)
    
    # Add encoded categoricals
    encoded_cols = [col for col in df.columns if col.endswith('_encoded')]
    feature_cols.extend(encoded_cols)
    
    # Keep only columns that exist
    feature_cols = [col for col in feature_cols if col in df.columns]
    
    print(f"Created {len(feature_cols)} features")
    
    return df, feature_cols, label_encoders


def prepare_train_test(train_df, test_df):
    """
    Prepare training and test datasets
    
    Args:
        train_df: Training DataFrame
        test_df: Test DataFrame
        
    Returns:
        tuple: (X_train, y_train, X_test, y_test, feature_names, label_encoders)
    """
    print("\nProcessing training data...")
    train_processed, feature_cols, label_encoders = process_features(train_df)
    
    print("\nProcessing test data...")
    test_processed, _, _ = process_features(test_df)
    
    # Apply same label encoders to test data
    for col, le in label_encoders.items():
        # Handle unseen categories in test set
        test_processed[f'{col}_encoded'] = test_processed[col].astype(str).apply(
            lambda x: le.transform([x])[0] if x in le.classes_ else -1
        )
    
    # Ensure test has same category columns as train
    for col in feature_cols:
        if col not in test_processed.columns:
            test_processed[col] = 0
    
    # Extract features and target
    X_train = train_processed[feature_cols].fillna(0)
    y_train = train_processed['is_fraud'] if 'is_fraud' in train_processed.columns else None
    
    X_test = test_processed[feature_cols].fillna(0)
    y_test = test_processed['is_fraud'] if 'is_fraud' in test_processed.columns else None
    
    print(f"\nTraining set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    
    return X_train, y_train, X_test, y_test, feature_cols, label_encoders


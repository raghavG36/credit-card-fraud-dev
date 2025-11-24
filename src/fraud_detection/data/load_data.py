"""
Data Ingestion Module
Loads training and test data from CSV files
"""

import pandas as pd
import os


def load_train_data(data_path='data/fraudTrain.csv'):
    """
    Load training data from CSV file
    
    Args:
        data_path: Path to training CSV file
        
    Returns:
        DataFrame: Training data
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Training data not found at {data_path}")
    
    print(f"Loading training data from {data_path}...")
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} training samples")
    return df


def load_test_data(data_path='data/fraudTest.csv'):
    """
    Load test data from CSV file
    
    Args:
        data_path: Path to test CSV file
        
    Returns:
        DataFrame: Test data
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Test data not found at {data_path}")
    
    print(f"Loading test data from {data_path}...")
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} test samples")
    return df


if __name__ == "__main__":
    # Test loading
    train_df = load_train_data()
    test_df = load_test_data()
    print(f"\nTraining data shape: {train_df.shape}")
    print(f"Test data shape: {test_df.shape}")
    print(f"\nTraining columns: {train_df.columns.tolist()}")


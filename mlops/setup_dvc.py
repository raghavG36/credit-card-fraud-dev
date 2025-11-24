"""
DVC Setup Script
Initializes DVC for data versioning
Run this script once to set up DVC
"""

import subprocess
import os
from pathlib import Path


def setup_dvc():
    """
    Set up DVC for data versioning
    """
    print("Setting up DVC for data versioning...")
    
    # Initialize DVC (if not already initialized)
    if not Path(".dvc").exists():
        print("Initializing DVC...")
        subprocess.run(["dvc", "init"], check=True)
        print("✅ DVC initialized")
    else:
        print("✅ DVC already initialized")
    
    # Add data files to DVC
    data_files = [
        "data/fraudTrain.csv",
        "data/fraudTest.csv"
    ]
    
    print("\nAdding data files to DVC...")
    for data_file in data_files:
        if Path(data_file).exists():
            try:
                subprocess.run(["dvc", "add", data_file], check=True)
                print(f"✅ Added {data_file} to DVC")
            except subprocess.CalledProcessError as e:
                print(f"⚠️  {data_file} may already be tracked: {e}")
        else:
            print(f"⚠️  File not found: {data_file}")
    
    print("\n" + "="*70)
    print("DVC SETUP COMPLETE")
    print("="*70)
    print("\nDVC commands:")
    print("  dvc status          - Check data status")
    print("  dvc diff            - Compare data versions")
    print("  dvc checkout        - Restore specific data version")
    print("  git add data/*.dvc  - Commit DVC metadata to Git")
    print("\nNote: Large data files are stored in .dvc/cache, not in Git")


if __name__ == "__main__":
    setup_dvc()


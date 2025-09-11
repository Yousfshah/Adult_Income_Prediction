"""
Configuration file for Adult Income Prediction Project
Keeps all constants, file paths, and settings in one place.
"""

# File Paths
DATA_RAW = "../data/raw/adult.csv"
DATA_PROCESSED = "../data/processed/adult_clean.csv"

MODEL_BASELINE = "../models/baseline_model.pkl"
MODEL_FINAL = "../models/final_model.pkl"

FIGURES_DIR = "../reports/figures/"
REPORT_FILE = "../reports/final_report.md"

# General Settings
RANDOM_SEED = 42
TEST_SIZE = 0.2  # 20% test data

# Feature Information
TARGET = "class"

CATEGORICAL_FEATURES = [
    "workclass", 
    "education", 
    "marital-status", 
    "occupation", 
    "relationship", 
    "race", 
    "sex", 
    "native-country"
]

NUMERICAL_FEATURES = [
    "age", 
    "fnlwgt", 
    "education-num", 
    "capital-gain", 
    "capital-loss", 
    "hours-per-week"
]
"""
PulseCare Health Systems - Remote Patient Monitoring Analysis
Lesson 6 Individual Assignment (CSE 315: Data Warehousing and Data Mining)
Author: Aashish Chand

This script reproduces the full processing pipeline used in the notebook:
    Task 1: load the data, inspect its size and look for missing values
    Task 2: filter high-risk patient groups (falls, low SpO2, abnormal heart rate)
    Task 3: group statistics by Predicted Disease and a Fever_Status column
"""

import numpy as np
import pandas as pd

# Column names used throughout the script (kept in one place to avoid typos)
FILE_PATH = "Synthetic_patient-HealthCare-Monitoring_dataset.csv"
COL_HR = "Heart Rate (bpm)"
COL_SPO2 = "SpO2 Level (%)"
COL_TEMP = "Body Temperature (°C)"
COL_FALL = "Fall Detection"
COL_DISEASE = "Predicted Disease"
COL_HR_ALERT = "Heart Rate Alert"

SPO2_THRESHOLD = 90      # SpO2 below this value is treated as low oxygen
FEVER_THRESHOLD = 37.5   # temperature above this value is treated as fever


# ---------------------------------------------------------------- Task 1
def load_data(path: str = FILE_PATH) -> pd.DataFrame:
    """Load the patient monitoring CSV file into a DataFrame."""
    return pd.read_csv(path)


def missing_value_report(df: pd.DataFrame) -> pd.Series:
    """Return the number of missing (NaN) values in every column."""
    return df.isnull().sum()


# ---------------------------------------------------------------- Task 2
def fall_cases(df: pd.DataFrame) -> pd.DataFrame:
    """Return all records where Fall Detection is 'Yes'."""
    return df[df[COL_FALL] == "Yes"]


def low_oxygen_cases(df: pd.DataFrame, threshold: int = SPO2_THRESHOLD) -> pd.DataFrame:
    """Return all records where SpO2 dropped below the threshold."""
    return df[df[COL_SPO2] < threshold]


def abnormal_heart_rate_cases(df: pd.DataFrame) -> pd.DataFrame:
    """Return all records with an 'ABNORMAL' heart rate alert."""
    return df[df[COL_HR_ALERT] == "ABNORMAL"]


# ---------------------------------------------------------------- Task 3
def disease_averages(df: pd.DataFrame) -> pd.DataFrame:
    """Average heart rate and body temperature for each Predicted Disease."""
    return df.groupby(COL_DISEASE)[[COL_HR, COL_TEMP]].mean().round(2)


def add_fever_status(df: pd.DataFrame, threshold: float = FEVER_THRESHOLD) -> pd.DataFrame:
    """Add a Fever_Status column ('Fever' if temperature > threshold, else 'Normal')."""
    out = df.copy()
    out["Fever_Status"] = np.where(out[COL_TEMP] > threshold, "Fever", "Normal")
    return out


def patients_per_disease(df: pd.DataFrame) -> pd.Series:
    """Number of patients in each Predicted Disease category."""
    return df[COL_DISEASE].value_counts()


# ---------------------------------------------------------------- Pipeline
def main() -> None:
    # Task 1
    df = load_data()
    print("=== TASK 1 ===")
    print("First 5 records:")
    print(df.head().to_string())
    print(f"\nTotal rows: {df.shape[0]}")
    print(f"Total columns: {df.shape[1]}")
    print("\nMissing values per column:")
    print(missing_value_report(df))
    print(f"Total missing values in dataset: {int(missing_value_report(df).sum())}")

    # Task 2
    print("\n=== TASK 2 ===")
    print(f"Total fall cases (Fall Detection = 'Yes'): {len(fall_cases(df))}")
    print(f"Patients with SpO2 below {SPO2_THRESHOLD}%: {len(low_oxygen_cases(df))}")
    print(f"Patients with ABNORMAL heart rate alert: {len(abnormal_heart_rate_cases(df))}")

    # Task 3
    print("\n=== TASK 3 ===")
    print("Average heart rate and body temperature by Predicted Disease:")
    print(disease_averages(df))

    df = add_fever_status(df)
    print("\nFirst 5 rows with the new Fever_Status column:")
    print(df[[COL_TEMP, "Fever_Status"]].head().to_string())
    print(f"\nTotal patients with 'Fever': {(df['Fever_Status'] == 'Fever').sum()}")
    print("\nFever_Status counts:")
    print(df["Fever_Status"].value_counts())
    print("\nPatients per Predicted Disease:")
    print(patients_per_disease(df))


if __name__ == "__main__":
    main()

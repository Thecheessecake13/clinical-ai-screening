import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RAW_PATH = "data/raw/diabetes.csv"
EDA_PATH = "data/clean/diabetes_eda.csv"
TRAIN_PATH = "data/clean/train.csv"
TEST_PATH = "data/clean/test.csv"
QUARANTINE_PATH = "data/quarantine/diabetes_quarantine.csv"

REQUIRED_COLUMNS = [
    "gender", "age", "hypertension", "heart_disease",
    "smoking_history", "bmi", "HbA1c_level",
    "blood_glucose_level", "diabetes"
]

NUMERIC_COLS = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]


def main():
    df = pd.read_csv(RAW_PATH)


    # Schema validation

    missing_cols = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")


    # Cleaning + quarantine

    invalid_mask = df[REQUIRED_COLUMNS].isna().any(axis=1)
    quarantine_df = df[invalid_mask]
    clean_df = df[~invalid_mask].copy()

    quarantine_df.to_csv(QUARANTINE_PATH, index=False)


    # Save EDA-safe dataset

    clean_df.to_csv(EDA_PATH, index=False)


    # Encoding (for modeling)

    model_df = clean_df.copy()
    model_df["gender"] = model_df["gender"].map({"Male": 1, "Female": 0})

    model_df = pd.get_dummies(
        model_df,
        columns=["smoking_history"],
        drop_first=True
    )


    #  Z-score scaling

    scaler = StandardScaler()
    model_df[NUMERIC_COLS] = scaler.fit_transform(model_df[NUMERIC_COLS])


    # Stratified split

    train_df, test_df = train_test_split(
        model_df,
        test_size=0.2,
        stratify=model_df["diabetes"],
        random_state=42
    )

    train_df.to_csv(TRAIN_PATH, index=False)
    test_df.to_csv(TEST_PATH, index=False)

    print("ETL completed successfully")
    print(f"Clean rows: {len(clean_df)}")
    print(f"Quarantined rows: {len(quarantine_df)}")


if __name__ == "__main__":
    main()

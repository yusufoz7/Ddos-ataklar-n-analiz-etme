import pandas as pd
import numpy as np


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load CICIDS2017 CSV file and return a cleaned DataFrame.
    Handles column name formatting, infinite values, negative values, and duplicates.
    """
    df = pd.read_csv(filepath)

    # Standardize column names
    df.columns = df.columns.str.strip().str.replace(' ', '_')

    # Replace infinite values with NaN
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Mask negative values in numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df[numeric_cols] = df[numeric_cols].mask(df[numeric_cols] < 0)

    # Remove duplicates
    before = df.shape[0]
    df.drop_duplicates(inplace=True)
    after = df.shape[0]
    print(f"Removed {before - after} duplicate rows. New shape: {df.shape}")

    return df


def split_features_target(df: pd.DataFrame, target_col: str = "Label"):
    """
    Split DataFrame into features (X) and target (y).
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        df = load_data(sys.argv[1])
        print(df.shape)
        print(df["Label"].value_counts())
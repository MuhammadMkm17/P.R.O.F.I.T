import pandas as pd
import os

def load_and_clean_data(input_path, output_path):
    """
    Loads raw data, performs feature engineering, and saves processed data.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    print(f"Loading raw data from {input_path}...")
    df = pd.read_csv(input_path)
    
    # 1. Convert Date
    df['date'] = pd.to_datetime(df['date'])

    # 2. Feature Engineering
    df['day_of_week'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    df['year'] = df['date'].dt.year
    df['day_of_year'] = df['date'].dt.dayofyear
    df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)

    # 3. Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Success! Processed data saved to {output_path}")

if __name__ == "__main__":
    # This allows you to run the script directly from the terminal
    load_and_clean_data(
        input_path='data/raw/train.csv', 
        output_path='data/processed/01_cleaned_data.csv'
    )
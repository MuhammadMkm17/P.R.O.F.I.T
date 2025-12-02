import pandas as pd
import numpy as np
from prophet import Prophet
from prophet.serialize import model_to_json
import os

def train_and_forecast(input_path, model_export_path, forecast_export_path):
    """
    Trains Prophet model, saves the model binary, and exports forecast CSV.
    """
    print("Loading processed data...")
    df = pd.read_csv(input_path)
    df['date'] = pd.to_datetime(df['date'])

    # Filter for Store 1, Item 1 (Demo purposes)
    df_subset = df[(df['store'] == 1) & (df['item'] == 1)].copy()
    
    # Prepare for Prophet
    prophet_df = df_subset[['date', 'sales']].rename(columns={'date': 'ds', 'sales': 'y'})

    print("Training Prophet model...")
    model = Prophet(yearly_seasonality=True, weekly_seasonality=True)
    model.fit(prophet_df)

    # --- SAVE THE MODEL (Serialization) ---
    # This creates the .json file in your models/ folder
    os.makedirs(os.path.dirname(model_export_path), exist_ok=True)
    with open(model_export_path, 'w') as fout:
        fout.write(model_to_json(model))
    print(f"Model saved to {model_export_path}")

    # --- GENERATE FORECAST ---
    print("Generating forecast...")
    future = model.make_future_dataframe(periods=30)
    forecast = model.predict(future)

    # Calculate Inventory Metrics (Logic from Notebook 02)
    results = forecast[['ds', 'yhat']].merge(prophet_df, on='ds', how='left')
    
    # Constants
    LEAD_TIME_DAYS = 7
    Z_SCORE = 1.65
    
    results['rolling_std'] = results['y'].rolling(window=30).std().fillna(results['y'].std())
    results['safety_stock'] = Z_SCORE * results['rolling_std'] * np.sqrt(LEAD_TIME_DAYS)
    results['reorder_point'] = (results['yhat'] * LEAD_TIME_DAYS) + results['safety_stock']

    # Export
    os.makedirs(os.path.dirname(forecast_export_path), exist_ok=True)
    results.to_csv(forecast_export_path, index=False)
    print(f"Forecast saved to {forecast_export_path}")

if __name__ == "__main__":
    train_and_forecast(
        input_path='data/processed/01_cleaned_data.csv',
        model_export_path='models/prophet_model.json',
        forecast_export_path='data/processed/02_forecast_results.csv'
    )
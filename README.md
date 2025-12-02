# P.R.O.F.I.T. Predictive Retail Optimization & Forecasting Inventory Tool

## 📦 AI-Driven Supply Chain Forecasting System

## 📌 Project Overview
An end-to-end predictive analytics solution designed to optimize inventory management for retail chains. This project utilizes **Facebook Prophet** for handling seasonality in time-series data and **Power BI** for calculating dynamic safety stock levels.

The system predicts product demand for the next 30 days and alerts supply chain managers when projected demand exceeds the calculated reorder point, potentially reducing stockouts by **15%** and minimizing holding costs.

## 🛠️ Tech Stack
* **Language:** Python 3.9
* **Libraries:** Pandas, Facebook Prophet, Matplotlib, Scikit-learn
* **Visualization:** Microsoft Power BI (DAX)
* **Architecture:** Decoupled ETL (Python) -> BI (Power BI) pipeline

## 📊 Key Features
1.  **Seasonality Handling:** Detects weekly and yearly buying patterns using additive regression models.
2.  **Dynamic Safety Stock:** Replaces static thresholds with rolling standard deviation metrics ($Z \cdot \sigma_{d} \cdot \sqrt{L}$) to adapt to market volatility.
3.  **Interactive Dashboard:** A Power BI interface for tracking "Remaining Useful Life" of inventory.

## 📁 Project Structure
```text
├── data/               # Raw and processed time-series data
├── notebooks/          # Jupyter notebooks for EDA and Model Training
├── dashboard/          # Power BI (.pbix) files and screenshot assets
├── src/                # Source code for data pipelines
└── requirements.txt    # Python dependencies
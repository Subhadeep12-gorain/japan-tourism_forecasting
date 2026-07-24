# Japan Tourism Intelligence System

A machine learning-powered dashboard that classifies tourism peaks and forecasts overnight visitor volume across all 47 prefectures in Japan.

## Features
- **Classification Engine**: Predicts whether a specific month/year will be a "PEAK" month using an XGBoost Classifier (AUC: 0.9885).
- **Regression Forecasting**: Forecasts the exact volume of overnight stays using an XGBoost Regressor (Pooled Model).
- **Interactive Data Explorer**: Browse historical trends from 2007 to 2025, complete with seasonality heatmaps and cross-prefecture comparisons.
- **Model Intelligence**: View SHAP feature contributions, ROC curves, and cross-model performance metrics.

## Setup Instructions

1. Ensure you have Python installed.
2. Clone this repository.
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the Streamlit dashboard:
   ```bash
   python -m streamlit run app.py
   ```

## Repository Structure
- `app.py`: Main Streamlit application and page router.
- `utils/`: Core utilities for ML inference, Plotly charts, feature engineering, and artifact loading.
- `assets/`: UI/UX styles and custom CSS.
- `data/`: Processed CSV dataset of Japanese tourism and weather patterns.
- `saved_models/`: Serialized XGBoost models, scalers, and threshold dictionaries.

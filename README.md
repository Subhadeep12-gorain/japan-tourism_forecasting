# Japan Tourism Intelligence System

🌍 **Live App:** [https://japan-tourism-forecasting-dashboard.streamlit.app/](https://japan-tourism-forecasting-dashboard.streamlit.app/)

A machine learning-powered dashboard that classifies tourism peaks and forecasts overnight visitor volume across all 47 prefectures in Japan.

## Features
- **Classification Engine**: Predicts whether a specific month/year will be a "PEAK" month based on a 70th-percentile historical threshold.
- **Regression Forecasting**: Forecasts the exact volume of overnight stays using an advanced CatBoost Regressor pipeline.
- **Interactive Data Explorer**: Browse historical trends from 2008 to 2026, complete with seasonality heatmaps and cross-prefecture comparisons.
- **Model Intelligence**: View SHAP feature contributions and model performance metrics.

## Setup Instructions

1. Ensure you have Python installed.
2. Clone this repository.
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the Streamlit dashboard:
   ```bash
   streamlit run app.py
   ```

## Repository Structure
- `app.py`: Main Streamlit application and page router.
- `utils/`: Core utilities for ML inference, Plotly charts, feature engineering, and artifact loading.
- `assets/`: UI/UX styles and custom CSS.
- `data/`: Processed CSV dataset of Japanese tourism and weather patterns.
- `saved_models/`: Serialized CatBoost models and threshold dictionaries.

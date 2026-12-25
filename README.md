⚡ Smart Energy Consumption Predictor

AI-Based Electricity Consumption Prediction and Energy Analysis System

1. Project Overview

The Smart Energy Consumption Predictor is a Machine Learning-based application designed to analyze historical household electricity consumption data and predict future energy usage.

The system provides an interactive dashboard to understand electricity consumption patterns, identify high-consumption days, and provide energy-saving recommendations.

It also allows users to generate and download PDF prediction reports.

2. Problem Statement

Electricity consumption monitoring is important for managing energy efficiently.

Without proper analysis, users may find it difficult to understand their electricity usage patterns and identify periods of high consumption.

This project uses Machine Learning to analyze historical electricity consumption data and estimate future energy usage.

3. Project Objectives

- Analyze historical household electricity consumption.
- Predict daily electricity consumption using Machine Learning.
- Identify high energy consumption days.
- Visualize electricity usage patterns.
- Provide energy-saving recommendations.
- Generate downloadable PDF reports.

4. Technologies Used

Technology| Purpose
Python| Programming Language
Pandas| Data Processing
NumPy| Numerical Operations
Scikit-learn| Machine Learning
Random Forest Regressor| Prediction Algorithm
Matplotlib| Data Visualization
Seaborn| Statistical Visualization
Streamlit| Interactive Dashboard
Joblib| Model Saving and Loading
ReportLab| PDF Report Generation

5. Dataset Description

Dataset: Household Electric Power Consumption

Source: UCI Machine Learning Repository

The dataset contains historical household electricity consumption information.

Important features include:

- Date
- Time
- Global Active Power
- Global Reactive Power
- Voltage
- Global Intensity
- Sub Metering 1
- Sub Metering 2
- Sub Metering 3

6. Machine Learning Algorithm

Algorithm: Random Forest Regressor

Random Forest Regressor is used to predict daily electricity consumption based on historical consumption patterns and date-related features.

The model uses:

- Day
- Month
- Day of Week
- Day of Year
- Previous Day Consumption
- Previous Week Consumption

7. Key Features

Dashboard Overview

- Total number of recorded days.
- Average daily electricity consumption.
- Next-day energy consumption prediction.
- Daily consumption visualization.

Energy Analysis

- High energy consumption detection.
- High consumption threshold.
- Recent high-consumption records.
- Energy-saving recommendations.

Interactive Prediction

- Select prediction date.
- Enter previous-day consumption.
- Enter previous-week consumption.
- Predict electricity consumption.

Model Performance

- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- R² Score.
- Actual vs Predicted comparison chart.

PDF Reports

- Generate electricity consumption reports.
- Download prediction reports in PDF format.

8. Project Structure

Smart_Energy_Consumption_Predictor/
│
├── dataset/
│   ├── household_power_consumption.txt
│   ├── cleaned_energy_data.csv
│   └── daily_energy_data.csv
│
├── models/
│   └── energy_model.pkl
│
├── notebooks/
│
├── src/
│   ├── load_dataset.py
│   ├── preprocess.py
│   ├── eda.py
│   ├── train_model.py
│   └── predict.py
│
├── app.py
├── requirements.txt
└── README.md

9. Installation and Execution

Step 1: Clone the Repository

git clone YOUR_GITHUB_REPOSITORY_URL

Step 2: Open Project Folder

cd Smart_Energy_Consumption_Predictor

Step 3: Create Virtual Environment

python -m venv venv

Step 4: Activate Virtual Environment

Windows PowerShell:

.\venv\Scripts\Activate.ps1

Step 5: Install Required Libraries

pip install -r requirements.txt

Step 6: Run Streamlit Application

streamlit run app.py

The application will open in your web browser.

10. Model Evaluation

The Random Forest Regressor is evaluated using:

- MAE – Mean Absolute Error
- RMSE – Root Mean Squared Error
- R² Score – Coefficient of Determination

The application displays these evaluation metrics in the Model Performance section.

11. Future Enhancements

- Real-time electricity consumption monitoring.
- Integration with smart energy meters.
- Advanced Machine Learning models.
- Improved prediction accuracy.
- Personalized energy optimization.

12. Conclusion

The Smart Energy Consumption Predictor demonstrates how Machine Learning can be applied to household electricity consumption analysis.

It combines data preprocessing, predictive modelling, visualization, energy analysis, and PDF reporting in an interactive Streamlit application.

This project provides a foundation for developing intelligent energy management solutions.

---

Project Domain: Artificial Intelligence and Data Science

Algorithm: Random Forest Regressor

Application: Streamlit Dashboard

Version: 1.0
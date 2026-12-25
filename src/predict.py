import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/energy_model.pkl")

# Load daily energy data
df = pd.read_csv("dataset/daily_energy_data.csv")

df["Date"] = pd.to_datetime(df["Date"])

# Get latest available data
latest = df.iloc[-1]

# Predict next day's consumption
next_date = latest["Date"] + pd.Timedelta(days=1)

input_data = pd.DataFrame([{
    "Day": next_date.day,
    "Month": next_date.month,
    "DayOfWeek": next_date.day_of_week,
    "DayOfYear": next_date.day_of_year,
    "Previous_Day": latest["Energy_kWh"],
    "Previous_Week": df.iloc[-8]["Energy_kWh"]
}])

prediction = model.predict(input_data)

print("\nElectricity Consumption Prediction")
print("----------------------------------")
print("Prediction Date:", next_date.date())
print("Predicted Energy Consumption:", round(prediction[0], 2), "kWh")